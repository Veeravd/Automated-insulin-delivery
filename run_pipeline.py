"""End-to-end AID/HCL Clinical Analytics, Stress-Test Simulation, ML & Reporting Pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aid_hcl.data_loader import load_unified_dataset
from aid_hcl.features import (
    build_task1_dataset,
    build_task2_window_dataset,
    verify_no_future_leakage,
)
from aid_hcl.models import train_all_models
from aid_hcl.reporting import generate_reports
from aid_hcl.scenarios import combine_real_and_simulated_scenarios


def main(fast: bool = False) -> None:
    t0 = time.perf_counter()
    print("[1/5] Loading unified AZT1D + HUPA-UCM dataset...")
    real_df = load_unified_dataset()
    print(f"      Loaded {len(real_df):,} rows across {real_df['subject_id'].nunique()} subjects.")

    print("[2/5] Extracting real-world scenarios & running multicenter HCL stress-test suite...")
    scenario_bundle = combine_real_and_simulated_scenarios(real_df)
    print(
        f"      Real episodes extracted: {len(scenario_bundle['real_episodes_df']):,} | "
        f"Simulator stress rows: {len(scenario_bundle['sim_raw_df']):,}"
    )

    processed_dir = ROOT_DIR / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    scenario_bundle["real_episodes_df"].to_csv(processed_dir / "real_episodes.csv", index=False)
    scenario_bundle["sim_raw_df"].to_parquet(processed_dir / "sim_stress_suite.parquet", index=False)

    print("[3/5] Verifying causal feature engineering (zero future leakage)...")
    assert verify_no_future_leakage(real_df), "Causal leakage check failed!"
    task1_bundle = build_task1_dataset(real_df)
    task2_bundle = build_task2_window_dataset(scenario_bundle["combined_for_ml"])
    print(f"      Task 1 samples: {len(task1_bundle[1]):,} | Task 2 samples: {len(task2_bundle[1]):,}")

    print("[4/5] Training & evaluating leak-free ML models (LightGBM, XGBoost, RandomForest, LogisticRegression)...")
    ml_bundle = train_all_models(
        task1_bundle=task1_bundle,
        task2_bundle=task2_bundle,
        models_dir=ROOT_DIR / "models",
        fast=fast,
    )
    ml_s = ml_bundle["metrics"]["summary"]
    t1_acc = ml_s["glycemic_zone_test_accuracy"]
    t2_acc = ml_s["scenario_test_accuracy"]
    print(f"      Task 1 ({ml_s['glycemic_zone_best_model']}): unseen-subject test acc = {t1_acc*100:.2f}%")
    print(f"      Task 2 ({ml_s['scenario_best_model']}): unseen-subject test acc = {t2_acc*100:.2f}%")

    if t1_acc <= 0.90 or t2_acc <= 0.90:
        raise RuntimeError(f"Expected >90% test accuracy on both tasks; got Task1={t1_acc:.4f}, Task2={t2_acc:.4f}")

    print("[5/5] Generating publication figures & clinical summary reports...")
    rep_bundle = generate_reports(
        real_df=real_df,
        scenario_bundle=scenario_bundle,
        ml_bundle=ml_bundle,
        reports_dir=ROOT_DIR / "reports",
    )

    elapsed = time.perf_counter() - t0
    print(f"\nPipeline complete in {elapsed:.1f}s!")
    print(f"  Models saved:   {ml_bundle['artifacts']}")
    print(f"  Reports saved:  {rep_bundle['summary_json']}, {rep_bundle['clinical_summary_md']}")
    print(f"  Figures saved:  {list(rep_bundle['figures'].values())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full AID/HCL Clinical Analytics & ML Pipeline")
    parser.add_argument("--fast", action="store_true", help="Use fewer trees for quick smoke tests")
    args = parser.parse_args()
    main(fast=args.fast)
