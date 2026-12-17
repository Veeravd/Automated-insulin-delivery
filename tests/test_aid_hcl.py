"""Comprehensive verification suite for the AID Hybrid Closed-Loop (HCL) analytics platform."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from aid_hcl.clinical_metrics import (
    compare_scenarios_stats,
    compute_agp_profile,
    compute_cohort_summary,
    compute_glycemic_metrics,
)
from aid_hcl.features import (
    CAUSAL_FEATURE_COLS,
    ZONE_LABELS,
    build_causal_features,
    build_task1_dataset,
    build_task2_window_dataset,
    verify_no_future_leakage,
)
from aid_hcl.models import train_and_evaluate_task
from aid_hcl.scenarios import SCENARIO_LABELS, combine_real_and_simulated_scenarios
from aid_hcl.simulator import (
    VALID_SCENARIOS,
    run_hcl_scenario,
    run_multicenter_stress_suite,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Clinical Metrics Unit & Edge-Case Tests
# ---------------------------------------------------------------------------


def test_glycemic_metrics_partition_and_formulas():
    """Verify TIR + TAR + TBR == 100%, sub-range partitions, GMI, CV%, and GRI."""
    # Exact boundary coverage: <54, [54,70), [70,180], (180,250], >250
    readings = np.array([48.0, 54.0, 69.9, 70.0, 120.0, 180.0, 180.1, 250.0, 250.1, 300.0])
    m = compute_glycemic_metrics(readings)

    assert m["n_readings"] == 10
    assert m["valid_pct"] == pytest.approx(100.0)

    # Boundary expectations:
    # TBR <54: {48.0} -> 10%
    # TBR 54-70: {54.0, 69.9} -> 20%, total TBR <70 = 30%
    # TIR 70-180: {70.0, 120.0, 180.0} -> 30%
    # TAR 180-250: {180.1, 250.0} -> 20%
    # TAR >250: {250.1, 300.0} -> 20%, total TAR >180 = 40%
    assert m["tbr_lt54_pct"] == pytest.approx(10.0)
    assert m["tbr_54_70_pct"] == pytest.approx(20.0)
    assert m["tbr_lt70_pct"] == pytest.approx(30.0)
    assert m["tir_70_180_pct"] == pytest.approx(30.0)
    assert m["tar_180_250_pct"] == pytest.approx(20.0)
    assert m["tar_gt250_pct"] == pytest.approx(20.0)
    assert m["tar_gt180_pct"] == pytest.approx(40.0)

    assert m["tir_70_180_pct"] + m["tar_gt180_pct"] + m["tbr_lt70_pct"] == pytest.approx(100.0)
    assert m["tar_gt180_pct"] == pytest.approx(m["tar_180_250_pct"] + m["tar_gt250_pct"])
    assert m["tbr_lt70_pct"] == pytest.approx(m["tbr_54_70_pct"] + m["tbr_lt54_pct"])

    expected_mean = float(np.mean(readings))
    expected_sd = float(np.std(readings, ddof=1))
    expected_cv = 100.0 * expected_sd / expected_mean
    expected_gmi = 3.31 + 0.02392 * expected_mean
    expected_gri = 3.0 * 10.0 + 2.4 * 20.0 + 1.6 * 20.0 + 0.8 * 20.0

    assert m["mean_glucose"] == pytest.approx(expected_mean)
    assert m["sd_glucose"] == pytest.approx(expected_sd)
    assert m["cv_pct"] == pytest.approx(expected_cv)
    assert m["gmi_pct"] == pytest.approx(expected_gmi)
    assert m["gri"] == pytest.approx(expected_gri)


@pytest.mark.parametrize(
    "bad_series",
    [
        [],
        [np.nan, np.nan],
        [np.nan, np.inf, -np.inf],
        pd.Series([], dtype=float),
    ],
)
def test_glycemic_metrics_empty_and_all_nonfinite(bad_series):
    """Empty or all-NaN/inf inputs return 0 readings and NaN summary metrics."""
    m = compute_glycemic_metrics(bad_series)
    assert m["n_readings"] == 0
    assert m["valid_pct"] == pytest.approx(0.0)
    assert np.isnan(m["mean_glucose"])
    assert np.isnan(m["cv_pct"])
    assert np.isnan(m["gmi_pct"])
    assert np.isnan(m["gri"])


def test_glycemic_metrics_single_and_partial_nan_edge_cases():
    """Single valid reading & mixed NaN/inf inputs compute valid_pct and zero SD/CV."""
    m_single = compute_glycemic_metrics([120.0])
    assert m_single["n_readings"] == 1
    assert m_single["valid_pct"] == pytest.approx(100.0)
    assert m_single["sd_glucose"] == pytest.approx(0.0)
    assert m_single["cv_pct"] == pytest.approx(0.0)
    assert m_single["tir_70_180_pct"] == pytest.approx(100.0)
    assert m_single["gri"] == pytest.approx(0.0)

    m_mixed = compute_glycemic_metrics([100.0, np.nan, 140.0, np.inf])
    assert m_mixed["n_readings"] == 2
    assert m_mixed["valid_pct"] == pytest.approx(50.0)
    assert m_mixed["mean_glucose"] == pytest.approx(120.0)
    assert m_mixed["tir_70_180_pct"] + m_mixed["tar_gt180_pct"] + m_mixed["tbr_lt70_pct"] == pytest.approx(100.0)


def test_agp_cohort_summary_and_stats():
    """Verify AGP percentile ordering, cohort summaries, and statistical tests."""
    frames = []
    for i, seed in enumerate((101, 102, 103), start=1):
        for scen in ("baseline", "overbolus"):
            frames.append(run_hcl_scenario(scenario=scen, duration_hours=24.0, seed=seed, subject_id=f"S{i}"))
    combined = pd.concat(frames, ignore_index=True)

    summary = compute_cohort_summary(combined, group_col="scenario")
    assert len(summary["summary_wide"]) == 2
    assert set(summary["per_subject"]["subject_id"]) == {"S1", "S2", "S3"}

    agp = compute_agp_profile(combined, group_col="scenario")
    assert not agp.empty
    assert (agp["p05"] <= agp["p25"]).all()
    assert (agp["p25"] <= agp["p50"]).all()
    assert (agp["p50"] <= agp["p75"]).all()
    assert (agp["p75"] <= agp["p95"]).all()
    assert (agp["minute_of_day"] % 5 == 0).all()

    stats_res = compare_scenarios_stats(combined, group_col="scenario")
    assert not stats_res["omnibus"].empty
    assert not stats_res["pairwise"].empty
    assert (stats_res["pairwise"]["mwu_pvalue_holm"].dropna() <= 1.0).all()
    assert (stats_res["pairwise"]["mwu_pvalue_holm"].dropna() >= 0.0).all()


# ---------------------------------------------------------------------------
# 2. Physiological HCL Simulator Physics Sanity Tests
# ---------------------------------------------------------------------------


def test_simulator_schema_and_invalid_scenario():
    """Single scenario output conforms to 5-min schema and rejects invalid scenario."""
    df = run_hcl_scenario(scenario="baseline", duration_hours=24.0, seed=42)
    expected_cols = {
        "timestamp",
        "glucose_mgdl",
        "basal_rate",
        "bolus_u",
        "carbs_g",
        "iob_u",
        "cob_g",
        "heart_rate",
        "scenario",
        "subject_id",
        "center_id",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) == 288
    assert not df.isna().any().any()
    assert df["glucose_mgdl"].between(40.0, 400.0).all()
    assert (df["basal_rate"] >= 0.0).all()
    assert (df["bolus_u"] >= 0.0).all()
    assert (df["carbs_g"] >= 0.0).all()
    assert (df["iob_u"] >= 0.0).all()
    assert (df["cob_g"] >= 0.0).all()

    with pytest.raises(ValueError, match="Unknown scenario"):
        run_hcl_scenario(scenario="invalid_scenario")


def test_simulator_multicenter_physics_sanity():
    """Verify physiological directions across matched crossover cohort."""
    suite = run_multicenter_stress_suite(n_subjects=8, n_centers=4, seed=42)
    df = suite["data"]
    summary = suite["scenario_summary"].set_index("scenario")

    assert set(df["scenario"].unique()) == set(VALID_SCENARIOS)
    assert df["subject_id"].nunique() == 8
    assert df["center_id"].nunique() == 4
    assert len(df) == 8 * 4 * 288

    # Baseline HCL achieves strong glycemic control
    assert summary.loc["baseline", "tir_70_180_pct_mean"] > 75.0

    # Unannounced exercise increases TBR <70 vs announced baseline exercise mode
    assert (
        summary.loc["unannounced_exercise", "tbr_lt70_pct_mean"]
        > summary.loc["baseline", "tbr_lt70_pct_mean"]
    )

    # Delayed meal bolus causes higher postprandial TAR >180 vs baseline
    assert (
        summary.loc["delayed_bolus", "tar_gt180_pct_mean"]
        > summary.loc["baseline", "tar_gt180_pct_mean"]
    )

    # Overbolus causes severe TBR <70 increase vs baseline
    assert (
        summary.loc["overbolus", "tbr_lt70_pct_mean"]
        > summary.loc["baseline", "tbr_lt70_pct_mean"]
    )
    assert (
        summary.loc["overbolus", "tbr_lt54_pct_mean"]
        >= summary.loc["baseline", "tbr_lt54_pct_mean"]
    )


# ---------------------------------------------------------------------------
# 3. Causal Feature Engineering Zero-Leakage & Split Integrity Tests
# ---------------------------------------------------------------------------


def test_causal_features_zero_future_leakage():
    """Corrupting future rows (> t_cut) must leave all causal features at <= t_cut identical."""
    sim_a = run_hcl_scenario(scenario="baseline", duration_hours=24.0, seed=11, subject_id="SUB_A")
    sim_b = run_hcl_scenario(scenario="unannounced_exercise", duration_hours=24.0, seed=12, subject_id="SUB_B")
    for df_part in (sim_a, sim_b):
        df_part["cohort"] = "SIM"
        df_part["correction_u"] = 0.0
        df_part["steps"] = 10.0
        df_part["calories"] = 5.0
        df_part["device_mode"] = "normal"
        df_part["bolus_type"] = "Standard"

    combined = pd.concat([sim_a, sim_b], ignore_index=True)

    # Built-in leakage check
    assert verify_no_future_leakage(combined) is True

    # Independent strict check across ALL feature columns, including device_mode, basal_rate, steps, HR
    for col in CAUSAL_FEATURE_COLS:
        low = col.lower()
        assert "t30" not in low and "future" not in low and "target" not in low

    t_cut = 140
    sub_a = sim_a.sort_values("timestamp").reset_index(drop=True)
    sub_a_corrupt = sub_a.copy()
    sub_a_corrupt.loc[t_cut + 1 :, "glucose_mgdl"] = 395.0
    sub_a_corrupt.loc[t_cut + 1 :, "bolus_u"] = 18.0
    sub_a_corrupt.loc[t_cut + 1 :, "carbs_g"] = 140.0
    sub_a_corrupt.loc[t_cut + 1 :, "basal_rate"] = 4.5
    sub_a_corrupt.loc[t_cut + 1 :, "heart_rate"] = 188.0
    sub_a_corrupt.loc[t_cut + 1 :, "steps"] = 500.0
    sub_a_corrupt.loc[t_cut + 1 :, "device_mode"] = "exercise"

    feat_orig = build_causal_features(sub_a).iloc[: t_cut + 1][CAUSAL_FEATURE_COLS]
    feat_corr = build_causal_features(sub_a_corrupt).iloc[: t_cut + 1][CAUSAL_FEATURE_COLS]
    pd.testing.assert_frame_equal(feat_orig, feat_corr, check_exact=False, atol=1e-12, rtol=0.0)

    # Verify cross-subject isolation: altering SUB_B cannot alter SUB_A features
    combined_corr = pd.concat([sub_a, sim_b.assign(glucose_mgdl=350.0, bolus_u=20.0)], ignore_index=True)
    feat_comb_orig = build_causal_features(combined)
    feat_comb_corr = build_causal_features(combined_corr)
    a_orig = feat_comb_orig[feat_comb_orig["subject_id"] == "SUB_A"][CAUSAL_FEATURE_COLS].reset_index(drop=True)
    a_corr = feat_comb_corr[feat_comb_corr["subject_id"] == "SUB_A"][CAUSAL_FEATURE_COLS].reset_index(drop=True)
    pd.testing.assert_frame_equal(a_orig, a_corr, check_exact=False, atol=1e-12, rtol=0.0)


def test_group_split_zero_subject_overlap():
    """Verify GroupShuffleSplit and GroupKFold maintain zero subject_id overlap."""
    suite = run_multicenter_stress_suite(n_subjects=10, n_centers=2, seed=7)
    sim_df = suite["data"].copy()
    sim_df["cohort"] = "SIMULATOR"
    sim_df["correction_u"] = 0.0
    sim_df["steps"] = np.nan
    sim_df["calories"] = np.nan
    sim_df["device_mode"] = "normal"
    sim_df["bolus_type"] = "HCL"

    # Combine scenarios on matched subjects with group_subject_id preserving patient identity
    scen_map = {"baseline": 0, "unannounced_exercise": 1, "delayed_bolus": 2, "overbolus": 3}
    sim_df["group_subject_id"] = sim_df["subject_id"].astype(str)
    sim_df["subject_id"] = sim_df["subject_id"].astype(str) + "__" + sim_df["scenario"].astype(str)
    sim_df["scenario_id"] = sim_df["scenario"].replace({"baseline": "normal"}).map(
        {"normal": 0, "unannounced_exercise": 1, "delayed_bolus": 2, "overbolus": 3}
    )

    task_df, X, y, groups = build_task2_window_dataset(sim_df)
    assert list(X.columns) == CAUSAL_FEATURE_COLS
    assert set(groups.unique()) == {f"SIM_{i:02d}" for i in range(1, 11)}

    eval_res = train_and_evaluate_task(
        task_name="scenario_test_check",
        meta_df=task_df,
        X=X,
        y=y,
        groups=groups,
        class_map=SCENARIO_LABELS,
        random_state=42,
        n_cv_splits=5,
        test_size=0.2,
        fast=True,
    )
    gs = eval_res["metrics"]["group_split"]
    assert gs["subject_overlap"] == 0
    assert gs["train_subjects"] + gs["test_subjects"] == 10
    assert len(gs["test_subject_ids"]) == gs["test_subjects"]


# ---------------------------------------------------------------------------
# 4. Saved Model & Pipeline Artifact Verification Tests
# ---------------------------------------------------------------------------


def test_saved_model_metrics_and_artifacts():
    """Verify saved models/model_metrics.json (>90% unseen-subject accuracy) and .pkl inference."""
    metrics_path = PROJECT_ROOT / "models" / "model_metrics.json"
    zone_pkl = PROJECT_ROOT / "models" / "glycemic_zone_model.pkl"
    scen_pkl = PROJECT_ROOT / "models" / "scenario_classifier.pkl"
    feat_imp_csv = PROJECT_ROOT / "models" / "feature_importance.csv"

    assert metrics_path.exists(), "models/model_metrics.json is missing"
    assert zone_pkl.exists(), "models/glycemic_zone_model.pkl is missing"
    assert scen_pkl.exists(), "models/scenario_classifier.pkl is missing"
    assert feat_imp_csv.exists(), "models/feature_importance.csv is missing"

    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["leakage_check_passed"] is True
    assert metrics["feature_columns"] == CAUSAL_FEATURE_COLS

    t1 = metrics["tasks"]["glycemic_zone_t30"]
    t2 = metrics["tasks"]["scenario_classifier"]

    # Zero subject overlap in GroupShuffleSplit
    assert t1["group_split"]["subject_overlap"] == 0
    assert t2["group_split"]["subject_overlap"] == 0

    # >90% test accuracy on held-out unseen subjects for both tasks
    t1_acc = metrics["summary"]["glycemic_zone_test_accuracy"]
    t2_acc = metrics["summary"]["scenario_test_accuracy"]
    assert t1_acc > 0.90, f"Task 1 unseen-subject test accuracy <= 0.90: {t1_acc}"
    assert t2_acc > 0.90, f"Task 2 unseen-subject test accuracy <= 0.90: {t2_acc}"

    # Load saved .pkl models and verify valid predictions on causal features
    zone_model = joblib.load(zone_pkl)
    scen_model = joblib.load(scen_pkl)

    sim_sample = run_hcl_scenario(scenario="delayed_bolus", duration_hours=6.0, seed=99)
    sim_sample["cohort"] = "SIM"
    sim_sample["correction_u"] = 0.0
    sim_sample["steps"] = np.nan
    sim_sample["calories"] = np.nan
    sim_sample["device_mode"] = "normal"
    sim_sample["bolus_type"] = "HCL"

    feat_df = build_causal_features(sim_sample, drop_invalid_lags=True)
    X_sample = feat_df[CAUSAL_FEATURE_COLS].tail(20)
    assert len(X_sample) == 20

    z_preds = zone_model.predict(X_sample)
    z_probs = zone_model.predict_proba(X_sample)
    assert set(np.unique(z_preds)).issubset(set(ZONE_LABELS.keys()))
    assert z_probs.shape == (20, len(ZONE_LABELS))
    assert np.allclose(z_probs.sum(axis=1), 1.0, atol=1e-5)

    s_preds = scen_model.predict(X_sample)
    s_probs = scen_model.predict_proba(X_sample)
    assert set(np.unique(s_preds)).issubset(set(SCENARIO_LABELS.keys()))
    assert s_probs.shape == (20, len(SCENARIO_LABELS))
    assert np.allclose(s_probs.sum(axis=1), 1.0, atol=1e-5)

    # Check reports artifacts exist
    assert (PROJECT_ROOT / "reports" / "summary_metrics.json").exists()
    assert (PROJECT_ROOT / "reports" / "clinical_summary.md").exists()
    for fig_name in (
        "tir_tar_tbr_comparison.png",
        "agp_profile.png",
        "scenario_glucose_traces.png",
        "confusion_matrices.png",
        "feature_importance.png",
    ):
        assert (PROJECT_ROOT / "reports" / "figures" / fig_name).exists()


def test_unified_dataset_schema_and_cohorts():
    """Verify cached unified dataset matches the 13-column dual-cohort schema."""
    from aid_hcl.data_loader import load_unified_dataset

    df = load_unified_dataset()
    expected_cols = {
        "cohort",
        "subject_id",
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
    }
    assert expected_cols.issubset(df.columns)
    assert set(df["cohort"].unique()) == {"AZT1D", "HUPA-UCM"}
    assert df["subject_id"].nunique() == 50


def test_streamlit_app_smoke():
    """Smoke-test app.py via AppTest across tabs and sidebar cohort filters."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"AppTest exceptions: {at.exception}"
    assert not at.error, f"AppTest errors: {at.error}"
    assert len(at.tabs) == 6

    for opt in ("AZT1D", "HUPA-UCM", "All"):
        at.sidebar.selectbox[0].select(opt).run()
        assert not at.exception
        assert not at.error
