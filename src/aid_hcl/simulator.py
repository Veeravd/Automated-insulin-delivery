"""Physiological Hybrid Closed-Loop (HCL) Inpatient Multicenter Stress-Test Simulator.

Implements a discrete-time (5-min output, 1-min internal RK2/Euler sub-stepping)
Bergman/Hovorka-inspired two-compartment glucose-insulin-IOB-COB model with
exercise-induced insulin sensitivity and non-insulin-mediated glucose uptake.
Calibrated to realistic adult T1D parameters across multicenter inpatient sites
for paired crossover evaluation of:
  - ``baseline``: Announced meals and exercise mode (temp target + pre-exercise prep)
  - ``unannounced_exercise``: Unannounced exercise bout without temp target
  - ``delayed_bolus``: Post-meal delayed bolus causing postprandial TAR >180 spikes
  - ``overbolus``: Overestimated meal bolus causing severe TBR <70 despite PLGS
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from aid_hcl.clinical_metrics import compare_scenarios_stats, compute_cohort_summary

VALID_SCENARIOS: tuple[str, ...] = (
    "baseline",
    "unannounced_exercise",
    "delayed_bolus",
    "overbolus",
)

CENTER_NAMES: tuple[str, ...] = (
    "Center_01_Boston",
    "Center_02_Charlottesville",
    "Center_03_Padova",
    "Center_04_Montpellier",
)


@dataclass(frozen=True)
class PatientParams:
    """Virtual adult Type 1 Diabetes physiological and pump parameters."""

    subject_id: str
    center_id: str
    body_weight_kg: float
    tdi_u: float
    nominal_basal_u_hr: float
    isf_mgdl_per_u: float
    icr_g_per_u: float
    tau_insulin_min: float = 58.0
    tau_action_min: float = 26.0
    tau_carb_min: float = 40.0
    target_mgdl: float = 119.0
    resting_hr_bpm: float = 68.0
    dawn_amplitude: float = 0.14
    sensor_noise_sd: float = 4.5
    subject_seed: int = 42


def generate_virtual_cohort(
    n_subjects: int = 24,
    n_centers: int = 4,
    seed: int = 42,
) -> list[PatientParams]:
    """Generate a matched virtual adult T1D cohort across multicenter inpatient sites."""
    rng = np.random.default_rng(seed)
    center_labels = [
        CENTER_NAMES[i] if i < len(CENTER_NAMES) else f"Center_{i + 1:02d}"
        for i in range(n_centers)
    ]
    # Small systematic site offsets (e.g., regional meal/sensitivity variability)
    center_isf_mult = np.linspace(0.95, 1.05, n_centers) if n_centers > 1 else np.array([1.0])

    cohort: list[PatientParams] = []
    for idx in range(n_subjects):
        c_idx = idx % n_centers
        bw_kg = float(np.clip(rng.normal(75.0, 11.0), 52.0, 105.0))
        tdi_u = float(np.clip(0.56 * bw_kg * rng.normal(1.0, 0.13), 26.0, 68.0))
        nominal_basal = float(round((0.45 * tdi_u) / 24.0, 3))
        isf = float(np.clip((1750.0 / tdi_u) * center_isf_mult[c_idx], 24.0, 65.0))
        icr = float(np.clip(480.0 / tdi_u, 7.0, 18.0))
        tau_i = float(np.clip(rng.normal(58.0, 5.0), 46.0, 70.0))
        tau_eff = float(np.clip(rng.normal(26.0, 3.0), 20.0, 34.0))
        tau_c = float(np.clip(rng.normal(40.0, 4.0), 31.0, 52.0))
        resting_hr = float(np.clip(rng.normal(68.0, 6.0), 54.0, 84.0))
        dawn_amp = float(np.clip(rng.normal(0.14, 0.04), 0.05, 0.24))

        cohort.append(
            PatientParams(
                subject_id=f"SIM_{idx + 1:02d}",
                center_id=center_labels[c_idx],
                body_weight_kg=round(bw_kg, 1),
                tdi_u=round(tdi_u, 1),
                nominal_basal_u_hr=nominal_basal,
                isf_mgdl_per_u=round(isf, 2),
                icr_g_per_u=round(icr, 2),
                tau_insulin_min=round(tau_i, 1),
                tau_action_min=round(tau_eff, 1),
                tau_carb_min=round(tau_c, 1),
                target_mgdl=119.0,
                resting_hr_bpm=round(resting_hr, 1),
                dawn_amplitude=round(dawn_amp, 3),
                sensor_noise_sd=4.5,
                subject_seed=int(seed * 1000 + idx + 1),
            )
        )
    return cohort


def _default_patient(seed: int, subject_id: str | None, center_id: str | None) -> PatientParams:
    """Create a representative adult T1D patient when ``patient_params`` is omitted."""
    p = generate_virtual_cohort(n_subjects=1, n_centers=1, seed=seed)[0]
    return PatientParams(
        subject_id=subject_id or p.subject_id,
        center_id=center_id or p.center_id,
        body_weight_kg=p.body_weight_kg,
        tdi_u=p.tdi_u,
        nominal_basal_u_hr=p.nominal_basal_u_hr,
        isf_mgdl_per_u=p.isf_mgdl_per_u,
        icr_g_per_u=p.icr_g_per_u,
        tau_insulin_min=p.tau_insulin_min,
        tau_action_min=p.tau_action_min,
        tau_carb_min=p.tau_carb_min,
        target_mgdl=p.target_mgdl,
        resting_hr_bpm=p.resting_hr_bpm,
        dawn_amplitude=p.dawn_amplitude,
        sensor_noise_sd=p.sensor_noise_sd,
        subject_seed=p.subject_seed,
    )


def _build_day_events(
    duration_min: int,
    rng: np.random.Generator,
    carb_scale: float,
) -> tuple[list[tuple[int, float]], list[tuple[int, int]]]:
    """Generate meal times (min, grams) and exercise bouts (start_min, end_min) per 24h cycle."""
    n_days = max(1, int(np.ceil(duration_min / 1440.0)))
    meals: list[tuple[int, float]] = []
    exercises: list[tuple[int, int]] = []

    for day in range(n_days):
        base = day * 1440
        # Breakfast (~07:45), Lunch (~12:30), Dinner (~19:00) aligned to 5-min grid
        b_min = base + int(rng.integers(90, 99)) * 5  # 07:30 - 08:15
        l_min = base + int(rng.integers(147, 156)) * 5  # 12:15 - 13:00
        d_min = base + int(rng.integers(225, 234)) * 5  # 18:45 - 19:30

        b_carbs = float(round(np.clip(rng.normal(48.0, 7.0), 30.0, 65.0) * carb_scale, 1))
        l_carbs = float(round(np.clip(rng.normal(68.0, 9.0), 45.0, 90.0) * carb_scale, 1))
        d_carbs = float(round(np.clip(rng.normal(65.0, 9.0), 45.0, 85.0) * carb_scale, 1))

        for m_t, m_g in ((b_min, b_carbs), (l_min, l_carbs), (d_min, d_carbs)):
            if m_t < duration_min:
                meals.append((m_t, m_g))

        # Afternoon aerobic exercise bout (~14:30-15:20, 50 min, overlapping lunch IOB tail)
        ex_start = base + int(rng.integers(172, 180)) * 5  # 14:20 - 15:00
        ex_dur = int(rng.integers(9, 12)) * 5  # 45 - 55 min
        if ex_start < duration_min:
            exercises.append((ex_start, min(duration_min, ex_start + ex_dur)))

    return meals, exercises


def run_hcl_scenario(
    scenario: str = "baseline",
    duration_hours: float = 24.0,
    seed: int = 42,
    exercise_intensity: float = 0.6,
    bolus_delay_min: int = 45,
    overbolus_factor: float = 1.6,
    patient_params: PatientParams | dict[str, Any] | None = None,
    carb_scale: float = 1.0,
    subject_id: str | None = None,
    center_id: str | None = None,
    start_time: str | pd.Timestamp = "2025-01-15 00:00:00",
) -> pd.DataFrame:
    """Simulate a 5-minute discrete-time Hybrid Closed-Loop (HCL) inpatient run.

    Parameters
    ----------
    scenario : str, default "baseline"
        One of ``"baseline"``, ``"unannounced_exercise"``, ``"delayed_bolus"``,
        or ``"overbolus"``.
    duration_hours : float, default 24.0
        Simulation duration in hours.
    seed : int, default 42
        Random seed used if ``patient_params`` is None.
    exercise_intensity : float, default 0.6
        Normalized aerobic intensity in ``[0.1, 1.0]``.
    bolus_delay_min : int, default 45
        Delay in minutes after meal onset for ``"delayed_bolus"`` scenario.
    overbolus_factor : float, default 1.6
        Multiplicative meal bolus overestimate factor for ``"overbolus"`` scenario.
    patient_params : PatientParams, dict, or None
        Virtual patient physiology & pump parameters.
    carb_scale : float, default 1.0
        Multiplier on scheduled meal carbohydrate grams (useful for stress testing).
    subject_id, center_id : str or None
        Optional overrides for subject/center labels.
    start_time : str or pd.Timestamp
        Initial simulation timestamp.

    Returns
    -------
    pd.DataFrame
        5-minute resolution DataFrame with columns:
        ``timestamp``, ``glucose_mgdl``, ``basal_rate``, ``bolus_u``, ``carbs_g``,
        ``iob_u``, ``cob_g``, ``heart_rate``, ``scenario``, ``subject_id``, ``center_id``.
    """
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {VALID_SCENARIOS}.")

    if patient_params is None:
        p = _default_patient(seed=seed, subject_id=subject_id, center_id=center_id)
    elif isinstance(patient_params, dict):
        p = PatientParams(**patient_params)
    else:
        p = patient_params

    subj_label = subject_id or p.subject_id
    center_label = center_id or p.center_id
    ex_intensity = float(np.clip(exercise_intensity, 0.1, 1.0))
    delay_steps = max(1, int(round(bolus_delay_min / 5.0)))
    over_factor = float(np.clip(overbolus_factor, 1.0, 2.5))

    dt_min = 5
    n_steps = max(12, int(round(duration_hours * 60.0 / dt_min)))
    duration_min = n_steps * dt_min

    # Deterministic per-subject RNG so crossover scenarios share identical meals & noise
    rng = np.random.default_rng(p.subject_seed)
    meals, exercises = _build_day_events(duration_min=duration_min, rng=rng, carb_scale=carb_scale)

    # Pre-schedule carb and bolus events on the 5-min grid
    carbs_sched = np.zeros(n_steps, dtype=float)
    bolus_sched = np.zeros(n_steps, dtype=float)

    for meal_min, carbs_g in meals:
        m_step = meal_min // dt_min
        if m_step >= n_steps:
            continue
        carbs_sched[m_step] += carbs_g
        nominal_bolus = carbs_g / p.icr_g_per_u

        # Check if an exercise bout follows within 3 hours of this meal
        near_exercise = any(0 <= (ex_s - meal_min) <= 180 for ex_s, _ in exercises)

        if scenario == "baseline":
            # Announced exercise mode trims prior meal bolus by 22% to prevent exercise drop;
            # standard HCL meal dosing covers ~96% of nominal carbs
            adj_bolus = nominal_bolus * (0.78 if near_exercise else 0.96)
            bolus_sched[m_step] += round(adj_bolus, 2)
        elif scenario == "unannounced_exercise":
            # Full meal bolus taken; patient does NOT adjust for upcoming exercise
            bolus_sched[m_step] += round(nominal_bolus * 0.98, 2)
        elif scenario == "delayed_bolus":
            b_step = m_step + delay_steps
            if b_step < n_steps:
                # Late bolus partially accounts for ongoing HCL corrections (~75% of nominal)
                bolus_sched[b_step] += round(nominal_bolus * 0.75, 2)
        elif scenario == "overbolus":
            bolus_sched[m_step] += round(nominal_bolus * over_factor, 2)

    # Exercise activity mask & announced exercise mode mask (per 5-min step)
    ex_mask = np.zeros(n_steps, dtype=float)
    ex_mode_mask = np.zeros(n_steps, dtype=bool)
    for ex_s, ex_e in exercises:
        s_idx = max(0, ex_s // dt_min)
        e_idx = min(n_steps, int(np.ceil(ex_e / dt_min)))
        ex_mask[s_idx:e_idx] = 1.0
        if scenario == "baseline":
            # Exercise mode / temp target enabled 30 min prior through 90 min post
            mode_s = max(0, s_idx - 6)
            mode_e = min(n_steps, e_idx + 18)
            ex_mode_mask[mode_s:mode_e] = True

    # Compartment initial steady state
    u_b_nom = p.nominal_basal_u_hr / 60.0  # U/min
    i1_ss = u_b_nom * p.tau_insulin_min
    i2_ss = u_b_nom * p.tau_insulin_min
    i_eff_ss = u_b_nom

    i1 = i1_ss
    i2 = i2_ss
    i_eff = i_eff_ss
    c1 = 0.0
    c2 = 0.0
    g_true = float(p.target_mgdl + rng.normal(0.0, 3.0))
    ex_acute = 0.0
    ex_sens = 0.0

    carb_impact = p.isf_mgdl_per_u / p.icr_g_per_u  # mg/dL per g CHO
    egp_base = p.isf_mgdl_per_u * u_b_nom
    s_g = 0.0045  # Glucose effectiveness damping (1/min)

    # AR(1) CGM noise process
    cgm_noise = float(rng.normal(0.0, p.sensor_noise_sd * 0.5))
    hr_noise = 0.0
    last_auto_corr_step = -100
    pre_ex_snack_taken_bouts: set[int] = set()

    cgm_hist = np.zeros(n_steps, dtype=float)
    basal_hist = np.zeros(n_steps, dtype=float)
    bolus_hist = np.zeros(n_steps, dtype=float)
    carbs_hist = np.zeros(n_steps, dtype=float)
    iob_hist = np.zeros(n_steps, dtype=float)
    cob_hist = np.zeros(n_steps, dtype=float)
    hr_hist = np.zeros(n_steps, dtype=float)

    start_ts = pd.Timestamp(start_time)
    timestamps = pd.date_range(start=start_ts, periods=n_steps, freq="5min")

    for step in range(n_steps):
        minute_of_day = (step * dt_min) % 1440
        hour_of_day = minute_of_day / 60.0

        # Sensor reading (clipped to realistic Dexcom/Libre floor 40..400 mg/dL)
        cgm_noise = 0.65 * cgm_noise + float(rng.normal(0.0, p.sensor_noise_sd * np.sqrt(1.0 - 0.65**2)))
        g_cgm = float(np.clip(g_true + cgm_noise, 40.0, 400.0))

        # Active IOB (above-basal insulin remaining in depot + action compartments)
        iob_u = float(max(0.0, (i1 - i1_ss) + (i2 - i2_ss) + p.tau_action_min * (i_eff - i_eff_ss)))
        cob_g = float(max(0.0, c1 + c2))

        # Announced baseline exercise safety snack if glucose < 130 right before exercise
        carbs_now = float(carbs_sched[step])
        if scenario == "baseline":
            for b_idx, (ex_s, _) in enumerate(exercises):
                if b_idx not in pre_ex_snack_taken_bouts and (ex_s - 15) <= step * dt_min <= ex_s:
                    if g_cgm < 130.0:
                        carbs_now += 15.0
                        pre_ex_snack_taken_bouts.add(b_idx)

        # HCL Controller step (every 5 min)
        if step >= 3:
            dg_dt = (g_cgm - cgm_hist[step - 3]) / 15.0
        elif step >= 1:
            dg_dt = (g_cgm - cgm_hist[step - 1]) / 5.0
        else:
            dg_dt = 0.0
        dg_dt_clamped = float(np.clip(dg_dt, -2.5, 2.5))

        is_ex_mode = bool(ex_mode_mask[step])
        if is_ex_mode:
            active_target = 155.0
        elif 0.0 <= hour_of_day < 6.0:
            active_target = 122.0
        else:
            active_target = p.target_mgdl

        # 30-minute predicted glucose accounting for current IOB and COB
        g_pred_30 = (
            g_cgm
            + 30.0 * dg_dt_clamped
            - 0.42 * iob_u * p.isf_mgdl_per_u
            + 0.25 * cob_g * carb_impact
        )

        # Predictive Low Glucose Suspend (PLGS) + Proportional-Predictive basal
        if g_cgm < 88.0 or g_pred_30 < 96.0 or (g_cgm < 105.0 and dg_dt_clamped < -0.7):
            basal_cmd = 0.0
        else:
            err = g_pred_30 - active_target
            basal_cmd = p.nominal_basal_u_hr * (1.0 + err / 80.0)
            max_basal = 0.50 * p.nominal_basal_u_hr if is_ex_mode else 2.2 * p.nominal_basal_u_hr
            basal_cmd = float(np.clip(basal_cmd, 0.0, max_basal))

        # Automated HCL micro-correction bolus (disabled during exercise mode)
        bolus_now = float(bolus_sched[step])
        if (
            not is_ex_mode
            and (step - last_auto_corr_step) >= 10
            and g_cgm > 180.0
            and g_pred_30 > 190.0
        ):
            needed_u = (g_pred_30 - active_target) / p.isf_mgdl_per_u - iob_u
            if needed_u > 0.35:
                auto_bolus = float(round(np.clip(0.30 * needed_u, 0.0, 0.60), 2))
                bolus_now += auto_bolus
                last_auto_corr_step = step

        # Record step observations before integrating next 5-min physiology interval
        hr_target = p.resting_hr_bpm + (82.0 * ex_intensity * ex_mask[step])
        hr_noise = 0.5 * hr_noise + float(rng.normal(0.0, 2.2))
        hr_val = float(np.clip(hr_target + hr_noise, 48.0, 185.0))

        cgm_hist[step] = round(g_cgm, 2)
        basal_hist[step] = round(basal_cmd, 3)
        bolus_hist[step] = round(bolus_now, 3)
        carbs_hist[step] = round(carbs_now, 2)
        iob_hist[step] = round(iob_u, 3)
        cob_hist[step] = round(cob_g, 2)
        hr_hist[step] = round(hr_val, 1)

        # Apply instantaneous meal carb and bolus impulses at t_step
        i1 += bolus_now
        c1 += carbs_now

        # Integrate 5 minutes using 1-minute substeps for numerical accuracy
        basal_per_min = basal_cmd / 60.0
        ex_active = float(ex_mask[step])
        # Mild dawn phenomenon peaking around 06:00
        dawn_factor = 1.0 + p.dawn_amplitude * max(0.0, np.sin(np.pi * (hour_of_day - 3.0) / 6.0)) if 3.0 <= hour_of_day <= 9.0 else 1.0
        egp_now = egp_base * dawn_factor

        for _ in range(dt_min):
            # Insulin two-compartment + remote effect
            di1 = basal_per_min - i1 / p.tau_insulin_min
            di2 = (i1 - i2) / p.tau_insulin_min
            di_eff = (i2 / p.tau_insulin_min - i_eff) / p.tau_action_min

            # Carb two-compartment absorption
            dc1 = -c1 / p.tau_carb_min
            dc2 = (c1 - c2) / p.tau_carb_min
            ra_carb = c2 / p.tau_carb_min  # g/min

            # Exercise acute uptake & sustained insulin sensitivity augmentation
            ex_acute += (ex_active * ex_intensity - ex_acute) / 8.0
            ex_sens += (ex_active * ex_intensity / 32.0) - (ex_sens / 195.0)
            ex_sens = float(np.clip(ex_sens, 0.0, 1.5))

            sens_mult = 1.0 + 0.95 * ex_sens
            non_ins_uptake = 0.55 * ex_acute * (g_true / 110.0)

            # Counter-regulatory hepatic rescue below 65 mg/dL
            counter_reg = 0.45 * max(0.0, 65.0 - g_true) / 15.0

            # Process glucose dynamics
            dg = (
                egp_now
                + counter_reg
                + carb_impact * ra_carb
                - p.isf_mgdl_per_u * (i_eff * sens_mult)
                - non_ins_uptake
                + s_g * (p.target_mgdl - g_true)
            )

            i1 = max(0.0, i1 + di1)
            i2 = max(0.0, i2 + di2)
            i_eff = max(0.0, i_eff + di_eff)
            c1 = max(0.0, c1 + dc1)
            c2 = max(0.0, c2 + dc2)
            g_true = float(np.clip(g_true + dg, 35.0, 420.0))

        # Small unmodeled physiological metabolic drift
        g_true = float(np.clip(g_true + rng.normal(0.0, 0.9), 35.0, 420.0))

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "glucose_mgdl": cgm_hist,
            "basal_rate": basal_hist,
            "bolus_u": bolus_hist,
            "carbs_g": carbs_hist,
            "iob_u": iob_hist,
            "cob_g": cob_hist,
            "heart_rate": hr_hist,
            "scenario": scenario,
            "subject_id": subj_label,
            "center_id": center_label,
        }
    )


def run_multicenter_stress_suite(
    n_subjects: int = 24,
    n_centers: int = 4,
    seed: int = 42,
    duration_hours: float = 24.0,
    exercise_intensity: float = 0.6,
    bolus_delay_min: int = 45,
    overbolus_factor: float = 1.6,
) -> dict[str, Any]:
    """Run paired inpatient crossover stress-test across virtual subjects and centers.

    Every virtual adult T1D subject completes all four scenarios
    (``baseline``, ``unannounced_exercise``, ``delayed_bolus``, ``overbolus``)
    under identical baseline physiology and meal schedules.

    Returns
    -------
    dict[str, Any]
        - ``data``: Combined 5-min DataFrame across all subjects and scenarios.
        - ``scenario_summary``: Per-scenario clinical metrics comparison table
          (mean, std, median, IQR across the cohort).
        - ``summary_long``: Long-format clinical summary table.
        - ``per_subject_metrics``: Per-(scenario, subject) consensus metrics.
        - ``stats``: Non-parametric Kruskal-Wallis, Friedman, Mann-Whitney U,
          and Wilcoxon signed-rank comparisons across scenarios.
        - ``cohort_params``: DataFrame of virtual subject physiological parameters.
    """
    cohort = generate_virtual_cohort(n_subjects=n_subjects, n_centers=n_centers, seed=seed)

    frames: list[pd.DataFrame] = []
    for patient in cohort:
        for scenario in VALID_SCENARIOS:
            sim_df = run_hcl_scenario(
                scenario=scenario,
                duration_hours=duration_hours,
                seed=seed,
                exercise_intensity=exercise_intensity,
                bolus_delay_min=bolus_delay_min,
                overbolus_factor=overbolus_factor,
                patient_params=patient,
            )
            frames.append(sim_df)

    combined_df = pd.concat(frames, ignore_index=True)
    cohort_summary = compute_cohort_summary(
        combined_df,
        group_col="scenario",
        glucose_col="glucose_mgdl",
        subject_col="subject_id",
    )
    stats_res = compare_scenarios_stats(
        combined_df,
        group_col="scenario",
        subject_col="subject_id",
        glucose_col="glucose_mgdl",
    )

    return {
        "data": combined_df,
        "scenario_summary": cohort_summary["summary_wide"],
        "summary_long": cohort_summary["summary"],
        "per_subject_metrics": cohort_summary["per_subject"],
        "stats": stats_res,
        "cohort_params": pd.DataFrame([asdict(p) for p in cohort]),
    }
