"""Real-world and simulated HCL scenario extraction and clinical analytics.

Extracts non-overlapping glycemic challenge episodes from AZT1D + HUPA-UCM:
  - 0: normal (matched baseline HCL/free-living windows)
  - 1: unannounced_exercise (HUPA-UCM elevated steps/HR without carb rescue;
       AZT1D unbolused rapid drops without DeviceMode=='exercise')
  - 2: delayed_bolus (carbs >= 15g with bolus delayed 20-90m or omitted + spike >180)
  - 3: overbolus (excess bolus relative to subject ICR/median followed by TBR <70 within 180m)

Also compares AZT1D announced `exercise` mode against `unannounced_exercise`,
and integrates real-episode analytics with `run_multicenter_stress_suite()` from
`aid_hcl.simulator`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aid_hcl.clinical_metrics import (
    compare_scenarios_stats,
    compute_cohort_summary,
    compute_glycemic_metrics,
)

SCENARIO_LABELS: dict[int, str] = {
    0: "normal",
    1: "unannounced_exercise",
    2: "delayed_bolus",
    3: "overbolus",
}
SCENARIO_TO_ID: dict[str, int] = {v: k for k, v in SCENARIO_LABELS.items()}


def _mark_occupied(occupied: np.ndarray, start: int, end: int, buffer_steps: int = 6) -> None:
    lo = max(0, start - buffer_steps)
    hi = min(len(occupied), end + buffer_steps)
    occupied[lo:hi] = True


def _summarize_episode(
    sub: pd.DataFrame,
    start: int,
    end: int,
    scenario: str,
    episode_id: str,
) -> dict[str, Any]:
    win = sub.iloc[start:end]
    m = compute_glycemic_metrics(win["glucose_mgdl"])
    g = pd.to_numeric(win["glucose_mgdl"], errors="coerce").dropna()
    return {
        "episode_id": episode_id,
        "cohort": str(win["cohort"].iloc[0]),
        "subject_id": str(win["subject_id"].iloc[0]),
        "scenario": scenario,
        "start_time": pd.to_datetime(win["timestamp"].iloc[0]),
        "end_time": pd.to_datetime(win["timestamp"].iloc[-1]),
        "duration_min": int(len(win) * 5),
        "n_readings": int(m["n_readings"]),
        "tir_70_180_pct": float(m["tir_70_180_pct"]),
        "tar_gt180_pct": float(m["tar_gt180_pct"]),
        "tbr_lt70_pct": float(m["tbr_lt70_pct"]),
        "mean_glucose": float(m["mean_glucose"]),
        "min_glucose": float(g.min()) if not g.empty else float("nan"),
        "max_glucose": float(g.max()) if not g.empty else float("nan"),
        "cv_pct": float(m["cv_pct"]),
        "gmi_pct": float(m["gmi_pct"]),
        "gri": float(m["gri"]),
        "total_bolus_u": float(pd.to_numeric(win["bolus_u"], errors="coerce").fillna(0.0).sum()),
        "total_carbs_g": float(pd.to_numeric(win["carbs_g"], errors="coerce").fillna(0.0).sum()),
        "mean_hr": float(pd.to_numeric(win["heart_rate"], errors="coerce").mean()),
        "total_steps": float(pd.to_numeric(win["steps"], errors="coerce").sum(min_count=1)),
    }


def extract_real_scenarios(
    df: pd.DataFrame,
    max_normal_per_subject: int = 8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Extract real-world scenario episodes and causal training window labels.

    Returns
    -------
    episodes_df : pd.DataFrame
        Per-episode clinical summary table (includes `announced_exercise` for comparison).
    tagged_df : pd.DataFrame
        Full sorted unified DataFrame with `episode_id`, `scenario`, and `scenario_id`
        populated on causal active-window timestamps of the 4 core classes (0..3), and
        NaN elsewhere so causal feature engineering remains continuous across timelines.
    exercise_comparison : dict
        Comparison of AZT1D announced `device_mode == 'exercise'` vs unannounced exercise.
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values(["subject_id", "timestamp"]).reset_index(drop=True)

    work["episode_id"] = pd.Series(pd.NA, index=work.index, dtype="object")
    work["scenario"] = pd.Series(pd.NA, index=work.index, dtype="object")
    work["scenario_id"] = np.nan

    rng = np.random.default_rng(random_state)
    episode_rows: list[dict[str, Any]] = []
    announced_ex_frames: list[pd.DataFrame] = []
    ep_counter = 0

    for subject_id, sub_view in work.groupby("subject_id", sort=False):
        idx = sub_view.index.to_numpy()
        sub = sub_view.reset_index(drop=True)
        n = len(sub)
        if n < 48:
            continue

        cohort = str(sub["cohort"].iloc[0])
        cgm = pd.to_numeric(sub["glucose_mgdl"], errors="coerce").to_numpy(dtype=np.float64)
        bolus = pd.to_numeric(sub["bolus_u"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        corr = pd.to_numeric(sub["correction_u"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        total_bolus = np.maximum(bolus, corr)
        carbs = pd.to_numeric(sub["carbs_g"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        hr = pd.to_numeric(sub["heart_rate"], errors="coerce").to_numpy(dtype=np.float64)
        steps = pd.to_numeric(sub["steps"], errors="coerce").to_numpy(dtype=np.float64)
        dev_mode = sub["device_mode"].astype(str).str.lower().to_numpy()

        # Subject-level baselines for trigger detection (episode extraction only; ML uses causal features)
        pos_boluses = total_bolus[total_bolus > 0.2]
        med_bolus = float(np.median(pos_boluses)) if pos_boluses.size > 0 else 2.0

        meal_icrs = []
        carb_indices = np.where(carbs >= 10.0)[0]
        for ci in carb_indices:
            lo, hi = max(0, ci - 3), min(n, ci + 4)
            b_win = float(np.sum(total_bolus[lo:hi]))
            if b_win > 0.2:
                meal_icrs.append(b_win / carbs[ci])
        med_icr = float(np.median(meal_icrs)) if meal_icrs else 0.1

        valid_hr = hr[np.isfinite(hr)]
        hr_baseline = float(np.median(valid_hr)) if valid_hr.size > 0 else 75.0

        occupied = np.zeros(n, dtype=bool)

        def _assign_episode(start: int, end: int, scen: str, win_lo_off: int = 3, win_hi_off: int = 20) -> None:
            nonlocal ep_counter
            ep_counter += 1
            ep_id = f"{subject_id}_{scen}_{ep_counter:04d}"
            episode_rows.append(_summarize_episode(sub, start, end, scen, ep_id))
            _mark_occupied(occupied, start, end, buffer_steps=6)
            if scen in SCENARIO_TO_ID:
                w_lo = min(end, start + win_lo_off)
                w_hi = min(end, start + win_hi_off)
                if w_hi > w_lo:
                    global_slice = idx[w_lo:w_hi]
                    work.loc[global_slice, "episode_id"] = ep_id
                    work.loc[global_slice, "scenario"] = scen
                    work.loc[global_slice, "scenario_id"] = float(SCENARIO_TO_ID[scen])

        # 0. Track AZT1D announced exercise mode separately for clinical comparison
        if cohort == "AZT1D":
            ex_mask = dev_mode == "exercise"
            i = 0
            while i < n:
                if ex_mask[i]:
                    j = i
                    while j < n and ex_mask[j]:
                        j += 1
                    end = min(n, j + 12)
                    if np.sum(np.isfinite(cgm[i:end])) >= 6:
                        ep_counter += 1
                        ep_id = f"{subject_id}_announced_exercise_{ep_counter:04d}"
                        episode_rows.append(_summarize_episode(sub, i, end, "announced_exercise", ep_id))
                        ann_slice = sub.iloc[i:end].copy()
                        ann_slice["episode_id"] = ep_id
                        ann_slice["scenario"] = "announced_exercise"
                        announced_ex_frames.append(ann_slice)
                        _mark_occupied(occupied, i, end, buffer_steps=6)
                    i = end
                else:
                    i += 1

        # 1. Overbolus: large meal/correction bolus followed by TBR <70 mg/dL within 180m
        bolus_indices = np.where(total_bolus >= 0.5)[0]
        for bi in bolus_indices:
            if bi < 12 or bi + 36 > n or occupied[bi]:
                continue
            b_30m = float(np.sum(total_bolus[max(0, bi - 3) : min(n, bi + 3)]))
            c_30m = float(np.sum(carbs[max(0, bi - 5) : min(n, bi + 4)]))
            excess_meal = (c_30m >= 10.0) and ((b_30m / c_30m) > 1.45 * med_icr) and (b_30m >= 1.2 * med_bolus)
            excess_corr = (c_30m < 10.0) and (b_30m >= max(2.0, 1.5 * med_bolus))
            if not (excess_meal or excess_corr):
                continue
            fut_cgm = cgm[bi + 3 : bi + 37]
            if np.sum(np.isfinite(fut_cgm)) < 12:
                continue
            if float(np.nanmin(fut_cgm)) < 70.0:
                _assign_episode(bi, min(n, bi + 36), "overbolus", win_lo_off=4, win_hi_off=22)

        # 2. Delayed bolus:
        #    (a) carbs >= 15g with delayed (20-90m) or omitted bolus + spike >180
        #    (b) AZT1D late/retrospective meal bolus logged after glucose already spiked (>=165 & +20 in 30m)
        for ci in carb_indices:
            if ci < 12 or ci + 36 > n or occupied[ci] or carbs[ci] < 15.0:
                continue
            near_bolus = float(np.sum(total_bolus[max(0, ci - 3) : min(n, ci + 4)]))
            late_bolus = float(np.sum(total_bolus[ci + 4 : min(n, ci + 19)]))
            fut_cgm = cgm[ci + 4 : min(n, ci + 25)]
            if np.sum(np.isfinite(fut_cgm)) < 10:
                continue
            cur_g = cgm[ci]
            prev_g30 = cgm[ci - 6]
            peak_g = float(np.nanmax(fut_cgm))
            is_delayed_late = (near_bolus < 0.3) and (late_bolus >= 0.5)
            is_omitted_spike = (near_bolus == 0.0) and (peak_g > 180.0) and (
                np.isnan(cur_g) or (peak_g - cur_g >= 25.0)
            )
            is_late_entry = (
                np.isfinite(cur_g)
                and np.isfinite(prev_g30)
                and (cur_g >= 165.0)
                and (cur_g - prev_g30 >= 20.0)
            )
            if is_delayed_late or is_omitted_spike or is_late_entry:
                # For late entry, center episode window around the preceding rise [ci-6, ci+30]
                ep_s = max(12, ci - 6) if (is_late_entry and not is_delayed_late and not is_omitted_spike) else ci
                _assign_episode(ep_s, min(n, ep_s + 36), "delayed_bolus", win_lo_off=3, win_hi_off=22)

        # 3. Unannounced exercise:
        #    HUPA-UCM: vigorous steps (>=350/15m) or elevated HR (+22 bpm + steps>=100) without carb rescue
        #    AZT1D: unbolused rapid drop >= 35 mg/dL over 45m (landing < 120) without DeviceMode=='exercise'
        ex_ep_count = 0
        max_ex_per_subject = 20
        if cohort == "HUPA-UCM":
            steps_clean = np.where(np.isfinite(steps), steps, 0.0)
            steps_15m = pd.Series(steps_clean).rolling(3, min_periods=1).sum().to_numpy()
            hr_s = pd.Series(hr).ffill(limit=3)
            hr_15m = hr_s.rolling(3, min_periods=1).mean().to_numpy()
            i = 12
            while i < n - 24 and ex_ep_count < max_ex_per_subject:
                if occupied[i] or dev_mode[i] == "exercise":
                    i += 1
                    continue
                carbs_recent = float(np.sum(carbs[max(0, i - 6) : i + 1]))
                elevated_steps = steps_15m[i] >= 350.0
                elevated_hr = np.isfinite(hr_15m[i]) and (hr_15m[i] >= hr_baseline + 22.0) and (steps_15m[i] >= 100.0)
                if (elevated_steps or elevated_hr) and carbs_recent < 10.0:
                    end = min(n, i + 24)
                    if np.sum(np.isfinite(cgm[i:end])) >= 12:
                        _assign_episode(i, end, "unannounced_exercise", win_lo_off=1, win_hi_off=11)
                        ex_ep_count += 1
                        i = end + 12
                        continue
                i += 1
        else:
            i = 18
            while i < n - 24 and ex_ep_count < max_ex_per_subject:
                if occupied[i] or dev_mode[i] == "exercise":
                    i += 1
                    continue
                if np.any(dev_mode[max(0, i - 6) : min(n, i + 12)] == "exercise"):
                    i += 1
                    continue
                bolus_prev_60m = float(np.sum(total_bolus[max(0, i - 12) : i + 1]))
                carbs_prev_30m = float(np.sum(carbs[max(0, i - 6) : i + 1]))
                if bolus_prev_60m == 0.0 and carbs_prev_30m == 0.0 and np.isfinite(cgm[i]):
                    g_ahead = cgm[i + 6 : min(n, i + 13)]
                    if np.sum(np.isfinite(g_ahead)) >= 3:
                        min_ahead = float(np.nanmin(g_ahead))
                        drop = cgm[i] - min_ahead
                        if drop >= 35.0 and min_ahead < 120.0:
                            end = min(n, i + 24)
                            if np.sum(np.isfinite(cgm[i:end])) >= 12:
                                _assign_episode(i, end, "unannounced_exercise", win_lo_off=6, win_hi_off=16)
                                ex_ep_count += 1
                                i = end + 12
                                continue
                i += 1

        # 4. Matched normal baseline windows (non-overlapping with any anomaly + buffer, calm baseline)
        steps_clean_all = np.where(np.isfinite(steps), steps, 0.0)
        candidate_starts = []
        i = 12
        while i < n - 36:
            win_cgm = cgm[i : i + 36]
            if (
                not np.any(occupied[i : i + 36])
                and np.all(dev_mode[i : i + 36] != "exercise")
                and np.mean(np.isfinite(win_cgm)) >= 0.85
                and float(np.sum(steps_clean_all[i : i + 36])) < 300.0
                and float(np.nanmin(win_cgm)) >= 72.0
                and float(np.nanmax(win_cgm)) <= 200.0
            ):
                candidate_starts.append(i)
                i += 42
                continue
            i += 6
        if candidate_starts:
            chosen = sorted(
                rng.choice(
                    candidate_starts,
                    size=min(max_normal_per_subject, len(candidate_starts)),
                    replace=False,
                ).tolist()
            )
            for s in chosen:
                _assign_episode(s, min(n, s + 36), "normal", win_lo_off=6, win_hi_off=22)

    episodes_df = pd.DataFrame(episode_rows)
    if not episodes_df.empty:
        episodes_df = episodes_df.sort_values(["scenario", "cohort", "subject_id", "start_time"]).reset_index(drop=True)

    # Compare AZT1D announced exercise mode vs unannounced_exercise
    ex_comp: dict[str, Any] = {}
    ann_df = pd.concat(announced_ex_frames, ignore_index=True) if announced_ex_frames else pd.DataFrame()
    unann_df = work[work["scenario"] == "unannounced_exercise"]
    if not ann_df.empty:
        ex_comp["azt1d_announced_exercise"] = compute_glycemic_metrics(ann_df["glucose_mgdl"])
    if not unann_df.empty:
        ex_comp["unannounced_exercise_all"] = compute_glycemic_metrics(unann_df["glucose_mgdl"])
        for c_name, c_df in unann_df.groupby("cohort"):
            ex_comp[f"unannounced_exercise_{c_name}"] = compute_glycemic_metrics(c_df["glucose_mgdl"])

    return episodes_df, work, ex_comp


def _normalize_simulator_to_unified(sim_df: pd.DataFrame) -> pd.DataFrame:
    """Map simulator DataFrame onto unified schema with scenario labels (0..3)."""
    out = pd.DataFrame(
        {
            "cohort": "SIMULATOR",
            "subject_id": sim_df["subject_id"].astype(str),
            "timestamp": pd.to_datetime(sim_df["timestamp"]),
            "glucose_mgdl": pd.to_numeric(sim_df["glucose_mgdl"], errors="coerce"),
            "basal_rate": pd.to_numeric(sim_df["basal_rate"], errors="coerce").fillna(0.0),
            "bolus_u": pd.to_numeric(sim_df["bolus_u"], errors="coerce").fillna(0.0),
            "correction_u": 0.0,
            "carbs_g": pd.to_numeric(sim_df["carbs_g"], errors="coerce").fillna(0.0),
            "heart_rate": pd.to_numeric(sim_df.get("heart_rate", np.nan), errors="coerce"),
            "steps": np.nan,
            "calories": np.nan,
            "device_mode": "normal",
            "bolus_type": "HCL",
        }
    )
    scen_raw = sim_df["scenario"].astype(str).str.lower()
    scen_norm = scen_raw.replace({"baseline": "normal"})
    out["scenario_raw"] = scen_raw
    out["scenario"] = scen_norm
    out["scenario_id"] = np.nan

    # Select causal windows inside simulated trajectories:
    # baseline: steady daytime windows; stress scenarios: active challenge windows (exclude initial 60m warm-up)
    for (subj, sc), grp in out.groupby(["subject_id", "scenario"], sort=False):
        idx = grp.index.to_numpy()
        n = len(idx)
        if n <= 24:
            continue
        # Mark active challenge hours (after 1h warmup, focusing on challenge events where bolus/carb/HR occur)
        if sc == "normal":
            # Sample daytime windows across the 24h trajectory
            sel = idx[18:min(n, 240):3]
        else:
            # Find indices around peak challenge activity (carbs, bolus, or elevated HR > 95)
            hr = out.loc[idx, "heart_rate"].fillna(70.0).to_numpy()
            carbs = out.loc[idx, "carbs_g"].fillna(0.0).to_numpy()
            bolus = out.loc[idx, "bolus_u"].fillna(0.0).to_numpy()
            active = np.zeros(n, dtype=bool)
            if sc == "unannounced_exercise":
                ex_pts = np.where(hr > 95.0)[0]
                for p in ex_pts:
                    active[p : min(n, p + 15)] = True
            elif sc == "delayed_bolus":
                meal_pts = np.where(carbs >= 15.0)[0]
                for p in meal_pts:
                    active[min(n, p + 2) : min(n, p + 22)] = True
            elif sc == "overbolus":
                bol_pts = np.where(bolus >= 1.5)[0]
                for p in bol_pts:
                    active[min(n, p + 1) : min(n, p + 22)] = True
            if not np.any(active):
                active[18:min(n, 240)] = True
            sel = idx[active]
        out.loc[sel, "scenario_id"] = float(SCENARIO_TO_ID[sc])
        out.loc[sel, "episode_id"] = f"{subj}_{sc}"

    # Make subject_id unique per (subject, scenario) for continuous per-trajectory feature computation
    out["sim_subject_orig"] = out["subject_id"]
    out["subject_id"] = out["subject_id"] + "__" + out["scenario"]
    out["source"] = "simulator"
    return out


def combine_real_and_simulated_scenarios(
    real_df: pd.DataFrame,
    sim_suite_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Combine real-world extracted episodes with multicenter HCL stress-test simulations."""
    from aid_hcl.simulator import run_multicenter_stress_suite

    real_episodes_df, real_tagged_df, exercise_comparison = extract_real_scenarios(real_df)

    # Real scenario clinical summary (computed on extracted episode rows)
    real_ep_rows = real_tagged_df[real_tagged_df["scenario"].isin(SCENARIO_TO_ID.keys())].copy()
    real_summary = compute_cohort_summary(real_ep_rows, group_col="scenario")
    real_stats = compare_scenarios_stats(real_ep_rows, group_col="scenario")

    # Multicenter stress-test suite
    if sim_suite_df is None:
        sim_out = run_multicenter_stress_suite()
        if isinstance(sim_out, tuple):
            sim_raw_df, sim_comparison_table = sim_out
        elif isinstance(sim_out, dict):
            sim_raw_df = sim_out["data"]
            sim_comparison_table = sim_out.get("scenario_summary", sim_out.get("summary"))
        else:
            sim_raw_df = sim_out
            sim_comparison_table = None
    else:
        sim_raw_df = sim_suite_df
        sim_comparison_table = None

    sim_unified = _normalize_simulator_to_unified(sim_raw_df)
    sim_summary = compute_cohort_summary(
        sim_raw_df,
        group_col="scenario",
        subject_col="subject_id",
        glucose_col="glucose_mgdl",
    )
    sim_stats = compare_scenarios_stats(
        sim_raw_df,
        group_col="scenario",
        subject_col="subject_id",
        glucose_col="glucose_mgdl",
    )

    real_tagged_df["source"] = "real"
    # Combine real & simulated timelines for Task 2 Scenario Risk Classifier
    # Keep original subject_id grouping for simulator so unseen subjects are split cleanly!
    sim_for_ml = sim_unified.copy()
    # Note: we must keep (subject, scenario) separate trajectories during causal feature extraction,
    # while storing `group_subject_id` = original subject_id so GroupShuffleSplit holds out entire patients!
    real_tagged_df["group_subject_id"] = real_tagged_df["subject_id"].astype(str)
    sim_for_ml["group_subject_id"] = sim_for_ml["sim_subject_orig"].astype(str)

    common_cols = [
        "cohort",
        "subject_id",
        "group_subject_id",
        "timestamp",
        "glucose_mgdl",
        "basal_rate",
        "bolus_u",
        "correction_u",
        "carbs_g",
        "heart_rate",
        "steps",
        "calories",
        "device_mode",
        "bolus_type",
        "episode_id",
        "scenario",
        "scenario_id",
        "source",
    ]
    combined_for_ml = pd.concat(
        [real_tagged_df[common_cols], sim_for_ml[common_cols]],
        ignore_index=True,
    )

    return {
        "real_episodes_df": real_episodes_df,
        "real_tagged_df": real_tagged_df,
        "real_summary": real_summary,
        "real_stats": real_stats,
        "exercise_comparison": exercise_comparison,
        "sim_raw_df": sim_raw_df,
        "sim_comparison_table": sim_comparison_table,
        "sim_summary": sim_summary,
        "sim_stats": sim_stats,
        "combined_for_ml": combined_for_ml,
    }
