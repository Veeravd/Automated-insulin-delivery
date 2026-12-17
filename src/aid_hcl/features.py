"""Causal (zero future leakage) 5-minute feature engineering for AID/HCL CGM analytics.

All features at timestamp `t` depend strictly on observations at `<= t` within the
same `subject_id` trajectory. Future observations (`t + k`) are used ONLY to construct
prediction targets (`zone_t30`) and never enter the feature matrix `X`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ZONE_LABELS: dict[int, str] = {
    0: "TBR (<70)",
    1: "TIR (70-180)",
    2: "TAR (>180)",
}

# Precomputed causal IOB (4h DIA = 48 x 5-min steps) and COB (3h = 36 x 5-min steps) kernels
_IOB_STEPS = 48
_k_iob = np.arange(_IOB_STEPS, dtype=np.float64)
_IOB_KERNEL = np.clip((1.0 - _k_iob / _IOB_STEPS) * np.exp(-_k_iob / 18.0), 0.0, 1.0)
_IOB_KERNEL[0] = 1.0

_COB_STEPS = 36
_k_cob = np.arange(_COB_STEPS, dtype=np.float64)
# 15-min gastric delay (k < 3), followed by smooth cosine-linear absorption to 180 min
_COB_KERNEL = np.where(
    _k_cob < 3,
    1.0,
    np.clip(0.5 * (1.0 + np.cos(np.pi * (_k_cob - 3) / (_COB_STEPS - 3))), 0.0, 1.0),
)

CAUSAL_FEATURE_COLS: list[str] = [
    # Lagged CGM (strictly <= t)
    "cgm_t0",
    "cgm_lag_5m",
    "cgm_lag_10m",
    "cgm_lag_15m",
    "cgm_lag_30m",
    "cgm_lag_45m",
    "cgm_lag_60m",
    # Glucose velocity, acceleration & causal projection
    "dg_dt_5m",
    "dg_dt_15m",
    "dg_dt_30m",
    "dg_dt_60m",
    "d2g_dt2_15m",
    "d2g_dt2_30m",
    "cgm_linear_proj_30m",
    "dist_to_low_70",
    "dist_to_high_180",
    # Causal rolling CGM statistics
    "cgm_roll_mean_30m",
    "cgm_roll_std_30m",
    "cgm_roll_min_30m",
    "cgm_roll_max_30m",
    "cgm_roll_mean_60m",
    "cgm_roll_std_60m",
    "cgm_roll_min_60m",
    "cgm_roll_max_60m",
    "cgm_roll_mean_120m",
    "cgm_roll_std_120m",
    "cgm_roll_min_120m",
    "cgm_roll_max_120m",
    "cgm_range_60m",
    "cgm_zscore_120m",
    # Insulin & Carbohydrate kinetics (strictly causal)
    "iob_u",
    "iob_delta_15m",
    "cob_g",
    "cob_delta_15m",
    "bolus_u_cur",
    "carbs_g_cur",
    "basal_rate_cur",
    "bolus_sum_30m",
    "bolus_sum_60m",
    "bolus_sum_180m",
    "carb_sum_30m",
    "carb_sum_60m",
    "carb_sum_180m",
    "basal_mean_30m",
    "basal_mean_60m",
    "basal_mean_180m",
    "bolus_to_carb_ratio_60m",
    "mins_since_last_bolus",
    "mins_since_last_carb",
    "last_bolus_rel_median",
    # Physical activity & device mode (with missingness indicators)
    "heart_rate_filled",
    "hr_missing",
    "hr_roll_mean_30m",
    "hr_roll_max_30m",
    "hr_roll_mean_60m",
    "hr_delta_baseline",
    "steps_filled",
    "steps_missing",
    "steps_sum_30m",
    "steps_sum_60m",
    "steps_sum_120m",
    "activity_load_60m",
    "is_exercise_mode",
    "is_sleep_mode",
    # Cyclical time-of-day
    "tod_sin",
    "tod_cos",
]


def glucose_to_zone(glucose: pd.Series | np.ndarray) -> np.ndarray:
    """Map glucose values (mg/dL) to clinical zones: 0=TBR(<70), 1=TIR(70-180), 2=TAR(>180)."""
    g = np.asarray(glucose, dtype=np.float64)
    zones = np.full(g.shape, np.nan, dtype=np.float64)
    valid = ~np.isnan(g)
    zones[valid] = np.where(g[valid] < 70.0, 0.0, np.where(g[valid] > 180.0, 2.0, 1.0))
    return zones


def _compute_subject_causal_features(sub: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal 5-min features for a single sorted subject trajectory."""
    n = len(sub)
    if n == 0:
        return pd.DataFrame(index=sub.index)

    # Raw measured glucose kept untouched for target integrity; causal forward-fill (<=15m) for feature lags
    raw_cgm = pd.to_numeric(sub["glucose_mgdl"], errors="coerce")
    cgm = raw_cgm.ffill(limit=3)

    bolus = pd.to_numeric(sub.get("bolus_u", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    corr = pd.to_numeric(sub.get("correction_u", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    # Include correction_u if bolus_u does not already capture it
    total_bolus = np.maximum(bolus.to_numpy(dtype=np.float64), corr.to_numpy(dtype=np.float64))
    carbs = pd.to_numeric(sub.get("carbs_g", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    basal = pd.to_numeric(sub.get("basal_rate", 0.0), errors="coerce").ffill().fillna(0.0).clip(lower=0.0)

    out = pd.DataFrame(index=sub.index)
    out["raw_cgm"] = raw_cgm.to_numpy(dtype=np.float64)

    # 1. Lagged CGM (strictly causal: shift >= 0)
    out["cgm_t0"] = cgm.to_numpy(dtype=np.float64)
    out["cgm_lag_5m"] = cgm.shift(1).to_numpy(dtype=np.float64)
    out["cgm_lag_10m"] = cgm.shift(2).to_numpy(dtype=np.float64)
    out["cgm_lag_15m"] = cgm.shift(3).to_numpy(dtype=np.float64)
    out["cgm_lag_30m"] = cgm.shift(6).to_numpy(dtype=np.float64)
    out["cgm_lag_45m"] = cgm.shift(9).to_numpy(dtype=np.float64)
    out["cgm_lag_60m"] = cgm.shift(12).to_numpy(dtype=np.float64)

    # 2. Velocity (mg/dL/min) & Acceleration (mg/dL/min^2)
    out["dg_dt_5m"] = (out["cgm_t0"] - out["cgm_lag_5m"]) / 5.0
    out["dg_dt_15m"] = (out["cgm_t0"] - out["cgm_lag_15m"]) / 15.0
    out["dg_dt_30m"] = (out["cgm_t0"] - out["cgm_lag_30m"]) / 30.0
    out["dg_dt_60m"] = (out["cgm_t0"] - out["cgm_lag_60m"]) / 60.0

    prev_dg_15 = (out["cgm_lag_15m"] - out["cgm_lag_30m"]) / 15.0
    prev_dg_30 = (out["cgm_lag_30m"] - out["cgm_lag_60m"]) / 30.0
    out["d2g_dt2_15m"] = (out["dg_dt_15m"] - prev_dg_15) / 15.0
    out["d2g_dt2_30m"] = (out["dg_dt_30m"] - prev_dg_30) / 30.0
    out["cgm_linear_proj_30m"] = out["cgm_t0"] + out["dg_dt_15m"].fillna(0.0) * 30.0
    out["dist_to_low_70"] = out["cgm_t0"] - 70.0
    out["dist_to_high_180"] = 180.0 - out["cgm_t0"]

    # 3. Rolling CGM statistics (causal trailing windows)
    for win_steps, label in [(6, "30m"), (12, "60m"), (24, "120m")]:
        r = cgm.rolling(window=win_steps, min_periods=1)
        out[f"cgm_roll_mean_{label}"] = r.mean().to_numpy(dtype=np.float64)
        out[f"cgm_roll_std_{label}"] = r.std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
        out[f"cgm_roll_min_{label}"] = r.min().to_numpy(dtype=np.float64)
        out[f"cgm_roll_max_{label}"] = r.max().to_numpy(dtype=np.float64)

    out["cgm_range_60m"] = out["cgm_roll_max_60m"] - out["cgm_roll_min_60m"]
    out["cgm_zscore_120m"] = (out["cgm_t0"] - out["cgm_roll_mean_120m"]) / (out["cgm_roll_std_120m"] + 5.0)

    # 4. Causal IOB (4h DIA) & COB (3h absorption) via forward-only causal convolution
    iob = np.convolve(total_bolus, _IOB_KERNEL)[:n]
    cob = np.convolve(carbs, _COB_KERNEL)[:n]
    iob_s = pd.Series(iob, index=sub.index)
    cob_s = pd.Series(cob, index=sub.index)

    out["iob_u"] = iob
    out["iob_delta_15m"] = (iob_s - iob_s.shift(3).fillna(0.0)).to_numpy(dtype=np.float64)
    out["cob_g"] = cob
    out["cob_delta_15m"] = (cob_s - cob_s.shift(3).fillna(0.0)).to_numpy(dtype=np.float64)

    bolus_s = pd.Series(total_bolus, index=sub.index)
    carbs_s = pd.Series(carbs, index=sub.index)
    out["bolus_u_cur"] = total_bolus
    out["carbs_g_cur"] = carbs
    out["basal_rate_cur"] = basal.to_numpy(dtype=np.float64)

    for win_steps, label in [(6, "30m"), (12, "60m"), (36, "180m")]:
        out[f"bolus_sum_{label}"] = bolus_s.rolling(win_steps, min_periods=1).sum().to_numpy(dtype=np.float64)
        out[f"carb_sum_{label}"] = carbs_s.rolling(win_steps, min_periods=1).sum().to_numpy(dtype=np.float64)
        out[f"basal_mean_{label}"] = basal.rolling(win_steps, min_periods=1).mean().to_numpy(dtype=np.float64)

    out["bolus_to_carb_ratio_60m"] = out["bolus_sum_60m"] / (out["carb_sum_60m"] + 1.0)

    idx = np.arange(n, dtype=np.float64)
    b_idx = pd.Series(np.where(total_bolus > 0.05, idx, np.nan), index=sub.index).ffill().to_numpy()
    c_idx = pd.Series(np.where(carbs > 1.0, idx, np.nan), index=sub.index).ffill().to_numpy()
    out["mins_since_last_bolus"] = np.where(np.isnan(b_idx), 360.0, np.minimum((idx - b_idx) * 5.0, 360.0))
    out["mins_since_last_carb"] = np.where(np.isnan(c_idx), 360.0, np.minimum((idx - c_idx) * 5.0, 360.0))

    # Causal expanding median of positive boluses to avoid future leakage
    pos_bolus = pd.Series(np.where(total_bolus > 0.2, total_bolus, np.nan), index=sub.index)
    causal_med_bolus = pos_bolus.expanding(min_periods=1).median().ffill().fillna(2.0).to_numpy(dtype=np.float64)
    last_bolus_val = pos_bolus.ffill().fillna(0.0).to_numpy(dtype=np.float64)
    out["last_bolus_rel_median"] = last_bolus_val / (causal_med_bolus + 0.1)

    # 5. Activity features (HR & steps with missingness indicators)
    hr_raw = pd.to_numeric(sub.get("heart_rate", np.nan), errors="coerce")
    hr_missing = hr_raw.isna().astype(np.float64)
    hr_causal_med = hr_raw.expanding(min_periods=1).median().ffill().fillna(75.0)
    hr_filled = hr_raw.ffill(limit=6).fillna(75.0)
    out["heart_rate_filled"] = hr_filled.to_numpy(dtype=np.float64)
    out["hr_missing"] = hr_missing.to_numpy(dtype=np.float64)
    out["hr_roll_mean_30m"] = hr_filled.rolling(6, min_periods=1).mean().to_numpy(dtype=np.float64)
    out["hr_roll_max_30m"] = hr_filled.rolling(6, min_periods=1).max().to_numpy(dtype=np.float64)
    out["hr_roll_mean_60m"] = hr_filled.rolling(12, min_periods=1).mean().to_numpy(dtype=np.float64)
    out["hr_delta_baseline"] = np.where(hr_missing == 1.0, 0.0, (hr_filled - hr_causal_med).to_numpy(dtype=np.float64))

    steps_raw = pd.to_numeric(sub.get("steps", np.nan), errors="coerce")
    steps_missing = steps_raw.isna().astype(np.float64)
    steps_filled = steps_raw.fillna(0.0).clip(lower=0.0)
    out["steps_filled"] = steps_filled.to_numpy(dtype=np.float64)
    out["steps_missing"] = steps_missing.to_numpy(dtype=np.float64)
    out["steps_sum_30m"] = steps_filled.rolling(6, min_periods=1).sum().to_numpy(dtype=np.float64)
    out["steps_sum_60m"] = steps_filled.rolling(12, min_periods=1).sum().to_numpy(dtype=np.float64)
    out["steps_sum_120m"] = steps_filled.rolling(24, min_periods=1).sum().to_numpy(dtype=np.float64)
    out["activity_load_60m"] = (out["steps_sum_60m"] / 500.0) + np.maximum(out["hr_delta_baseline"], 0.0) / 20.0

    dev_mode = sub.get("device_mode", pd.Series("normal", index=sub.index)).astype(str).str.lower()
    out["is_exercise_mode"] = (dev_mode == "exercise").astype(np.float64).to_numpy()
    out["is_sleep_mode"] = (dev_mode == "sleep").astype(np.float64).to_numpy()

    # 6. Cyclical time-of-day
    ts = pd.to_datetime(sub["timestamp"])
    hour_float = ts.dt.hour + ts.dt.minute / 60.0
    out["tod_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0).to_numpy(dtype=np.float64)
    out["tod_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0).to_numpy(dtype=np.float64)

    # Target 1: 30-min ahead glycemic zone computed ONLY from actual un-imputed CGM at t + 6 steps
    cgm_t30 = raw_cgm.shift(-6)
    out["glucose_t30"] = cgm_t30.to_numpy(dtype=np.float64)
    out["zone_t30"] = glucose_to_zone(cgm_t30)
    return out


def build_causal_features(df: pd.DataFrame, drop_invalid_lags: bool = False) -> pd.DataFrame:
    """Build strictly causal 5-min feature matrix across all subjects.

    Preserves `cohort`, `subject_id`, `timestamp` (and `scenario`/`scenario_id` if present),
    computes all `CAUSAL_FEATURE_COLS`, and appends `glucose_t30` & `zone_t30` targets.
    """
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values(["subject_id", "timestamp"]).reset_index(drop=True)

    feat_chunks = []
    for _, sub in work.groupby("subject_id", sort=False):
        feat_chunks.append(_compute_subject_causal_features(sub))

    feats = pd.concat(feat_chunks, axis=0).reindex(work.index)

    meta_cols = [
        c
        for c in [
            "cohort",
            "subject_id",
            "group_subject_id",
            "timestamp",
            "scenario",
            "scenario_id",
            "episode_id",
            "source",
        ]
        if c in work.columns
    ]
    result = pd.concat([work[meta_cols], feats], axis=1)

    if drop_invalid_lags:
        result = result.dropna(subset=["cgm_t0", "cgm_lag_15m"]).reset_index(drop=True)

    # Assert zero leakage column names in CAUSAL_FEATURE_COLS
    for col in CAUSAL_FEATURE_COLS:
        assert "t30" not in col and "future" not in col, f"Leakage column detected: {col}"

    return result


def build_task1_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare Task 1 (30-min Glycemic Zone) dataset: returns (full_df, X, y, groups)."""
    feat_df = build_causal_features(df)
    valid_mask = feat_df["raw_cgm"].notna() & feat_df["zone_t30"].notna() & feat_df["cgm_lag_15m"].notna()
    task_df = feat_df.loc[valid_mask].copy().reset_index(drop=True)
    X = task_df[CAUSAL_FEATURE_COLS].copy()
    y = task_df["zone_t30"].astype(int)
    groups = task_df["subject_id"].astype(str)
    return task_df, X, y, groups


def build_task2_window_dataset(
    labeled_df: pd.DataFrame,
    scenario_col: str = "scenario_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare Task 2 (Scenario Risk Classifier) 60-min causal window dataset.

    Computes causal features over full subject trajectories first (so 60m/180m IOB/COB
    are valid), then selects causal observation timestamps inside labeled episodes.
    """
    feat_df = build_causal_features(labeled_df)
    valid_mask = (
        feat_df[scenario_col].notna()
        & feat_df["cgm_t0"].notna()
        & feat_df["cgm_lag_30m"].notna()
    )
    task_df = feat_df.loc[valid_mask].copy().reset_index(drop=True)
    X = task_df[CAUSAL_FEATURE_COLS].copy()
    y = task_df[scenario_col].astype(int)
    group_col = "group_subject_id" if "group_subject_id" in task_df.columns else "subject_id"
    groups = task_df[group_col].astype(str)
    return task_df, X, y, groups


def verify_no_future_leakage(df: pd.DataFrame, perturb_fraction: float = 0.5) -> bool:
    """Unit-checkable zero-leakage test: corrupting future rows (> t_cut) leaves features at <= t_cut identical."""
    if df.empty:
        return True
    first_sub = df["subject_id"].iloc[0]
    sub = df[df["subject_id"] == first_sub].sort_values("timestamp").reset_index(drop=True)
    if len(sub) < 30:
        return True

    t_cut_idx = int(len(sub) * perturb_fraction)
    sub_perturbed = sub.copy()
    sub_perturbed.loc[t_cut_idx + 1 :, "glucose_mgdl"] = 499.0
    sub_perturbed.loc[t_cut_idx + 1 :, "bolus_u"] = 25.0
    sub_perturbed.loc[t_cut_idx + 1 :, "carbs_g"] = 150.0
    if "heart_rate" in sub_perturbed.columns:
        sub_perturbed.loc[t_cut_idx + 1 :, "heart_rate"] = 195.0
    if "steps" in sub_perturbed.columns:
        sub_perturbed.loc[t_cut_idx + 1 :, "steps"] = 999.0

    f_orig = build_causal_features(sub).iloc[: t_cut_idx + 1][CAUSAL_FEATURE_COLS]
    f_pert = build_causal_features(sub_perturbed).iloc[: t_cut_idx + 1][CAUSAL_FEATURE_COLS]

    max_diff = np.nanmax(np.abs(f_orig.fillna(-9999.0).to_numpy() - f_pert.fillna(-9999.0).to_numpy()))
    if max_diff > 1e-12:
        raise AssertionError(f"Future leakage detected! Max feature diff at t <= t_cut: {max_diff}")
    return True
