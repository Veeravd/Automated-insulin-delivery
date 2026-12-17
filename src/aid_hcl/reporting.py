"""Publication-quality static figures and clinical/ML summary report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from aid_hcl.clinical_metrics import compute_agp_profile, compute_cohort_summary, compute_glycemic_metrics

REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

# Medical-grade colorblind-safe palette
_TIR_COLOR = "#2ca02c"
_TAR_COLOR = "#ff7f0e"
_TBR_COLOR = "#d62728"
_COHORT_COLORS = {"AZT1D": "#1f77b4", "HUPA-UCM": "#ff7f0e"}
_SCEN_COLORS = {
    "baseline": "#2ca02c",
    "normal": "#2ca02c",
    "unannounced_exercise": "#1f77b4",
    "delayed_bolus": "#ff7f0e",
    "overbolus": "#d62728",
}


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return [_json_safe(r) for r in obj.to_dict(orient="records")]
    return obj


def plot_tir_tar_tbr_comparison(
    cohort_wide: pd.DataFrame,
    real_scen_wide: pd.DataFrame,
    sim_scen_wide: pd.DataFrame,
    out_path: Path,
) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    panels = [
        (axes[0], cohort_wide, "cohort", "Real Cohorts (N=50)"),
        (axes[1], real_scen_wide, "scenario", "Real-World Extracted Scenarios"),
        (axes[2], sim_scen_wide, "scenario", "Inpatient HCL Stress Suite (N=24)"),
    ]

    for ax, df_w, key_col, title in panels:
        if df_w.empty:
            ax.set_title(title)
            continue
        labels = df_w[key_col].astype(str).tolist()
        tbr = df_w["tbr_lt70_pct_mean"].to_numpy(dtype=float)
        tir = df_w["tir_70_180_pct_mean"].to_numpy(dtype=float)
        tar = df_w["tar_gt180_pct_mean"].to_numpy(dtype=float)

        x = np.arange(len(labels))
        ax.bar(x, tbr, color=_TBR_COLOR, label="TBR (<70 mg/dL)")
        ax.bar(x, tir, bottom=tbr, color=_TIR_COLOR, label="TIR (70–180 mg/dL)")
        ax.bar(x, tar, bottom=tbr + tir, color=_TAR_COLOR, label="TAR (>180 mg/dL)")
        ax.axhline(70.0, color="#1b5e20", linestyle="--", linewidth=1.0, alpha=0.8)

        for xi, (b, i_val, a) in enumerate(zip(tbr, tir, tar)):
            ax.text(xi, b + i_val / 2.0, f"{i_val:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
            if b >= 3.5:
                ax.text(xi, b / 2.0, f"{b:.1f}%", ha="center", va="center", color="white", fontsize=7.5)
            if a >= 6.0:
                ax.text(xi, b + i_val + a / 2.0, f"{a:.1f}%", ha="center", va="center", color="black", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylim(0, 102)
        ax.set_title(title)
        ax.set_ylabel("Percentage of CGM Readings (%)" if ax is axes[0] else "")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), frameon=True)
    fig.suptitle("Glycemic Control Comparison: Real Cohorts vs. Stress-Test Scenarios", y=1.08, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_agp_profile(real_df: pd.DataFrame, out_path: Path) -> None:
    _set_style()
    agp = compute_agp_profile(real_df, group_col="cohort")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)

    for ax, coh in zip(axes, ["AZT1D", "HUPA-UCM"]):
        sub = agp[agp["cohort"] == coh].sort_values("hours_from_midnight")
        if sub.empty:
            continue
        hrs = sub["hours_from_midnight"].to_numpy()
        col = _COHORT_COLORS.get(coh, "#1f77b4")

        ax.axhspan(70, 180, color="#c8e6c9", alpha=0.35, label="Target Range (70–180 mg/dL)")
        ax.axhline(70, color="#d62728", linestyle=":", linewidth=1.1)
        ax.axhline(180, color="#ff7f0e", linestyle="--", linewidth=1.1)
        ax.fill_between(hrs, sub["p05"], sub["p95"], color=col, alpha=0.15, label="5th–95th Percentile")
        ax.fill_between(hrs, sub["p25"], sub["p75"], color=col, alpha=0.35, label="25th–75th (IQR)")
        ax.plot(hrs, sub["p50"], color=col, linewidth=2.4, label="Median (50th)")

        ax.set_xlim(0, 24)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax.set_xticklabels(["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"])
        ax.set_ylim(40, 320)
        ax.set_xlabel("Time of Day")
        ax.set_title(f"{coh} — Ambulatory Glucose Profile (AGP)")
        if ax is axes[0]:
            ax.set_ylabel("Glucose (mg/dL)")
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("24-Hour Ambulatory Glucose Profiles: Real-World HCL (AZT1D) vs. Free-Living (HUPA-UCM)", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_glucose_traces(sim_df: pd.DataFrame, out_path: Path) -> None:
    _set_style()
    work = sim_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work["hours"] = (work["timestamp"] - work.groupby(["subject_id", "scenario"])["timestamp"].transform("min")).dt.total_seconds() / 3600.0

    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.axhspan(70, 180, color="#c8e6c9", alpha=0.3, label="Target Range (70–180 mg/dL)")
    ax.axhline(70, color="#d62728", linestyle=":", linewidth=1.0)
    ax.axhline(180, color="#ff7f0e", linestyle="--", linewidth=1.0)

    for scen in ["baseline", "unannounced_exercise", "delayed_bolus", "overbolus"]:
        sub = work[work["scenario"] == scen]
        if sub.empty:
            continue
        agg = sub.groupby("hours")["glucose_mgdl"].agg(
            med="median",
            q25=lambda s: np.percentile(s, 25),
            q75=lambda s: np.percentile(s, 75),
        ).reset_index()
        col = _SCEN_COLORS.get(scen, "#333333")
        ax.fill_between(agg["hours"], agg["q25"], agg["q75"], color=col, alpha=0.14)
        ax.plot(agg["hours"], agg["med"], color=col, linewidth=2.2, label=f"{scen} (median & IQR)")

    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(40, 280)
    ax.set_xlabel("Simulation Elapsed Time (Hours)")
    ax.set_ylabel("CGM Glucose (mg/dL)")
    ax.set_title("Multicenter Inpatient HCL Stress-Test: 24-Hour Crossover Glucose Trajectories (N=24)")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(model_metrics: dict[str, Any], out_path: Path) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    specs = [
        (axes[0], "glycemic_zone_t30", "Task 1: 30-min Glycemic Zone (Unseen Subjects)"),
        (axes[1], "scenario_classifier", "Task 2: Causal Scenario Risk (Unseen Subjects)"),
    ]
    for ax, task_key, title in specs:
        t_info = model_metrics["tasks"][task_key]
        best = t_info["best_model"]
        m = t_info["group_split"]["models"][best]
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        labels = t_info["class_names"]

        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{int(cm[i, j]):,}\n({cm_norm[i, j]*100:.1f}%)"

        sns.heatmap(
            cm_norm * 100.0,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
            vmin=0,
            vmax=100,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(
            f"{title}\n{best}: Acc={m['accuracy']*100:.2f}% | Macro-F1={m['macro_f1']:.3f}"
        )
        ax.tick_params(axis="x", rotation=18)
        ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path, top_k: int = 15) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for ax, (task_key, title) in zip(
        axes,
        [
            ("glycemic_zone_t30", "Task 1 Top Causal Features (30-min Zone)"),
            ("scenario_classifier", "Task 2 Top Causal Features (Scenario Risk)"),
        ],
    ):
        sub = imp_df[imp_df["task"] == task_key].sort_values("importance_norm", ascending=False).head(top_k)
        sub_rev = sub.iloc[::-1]
        ax.barh(sub_rev["feature"], sub_rev["importance_norm"] * 100.0, color="#1f77b4", alpha=0.88)
        ax.set_xlabel("Normalized Feature Importance (%)")
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_reports(
    real_df: pd.DataFrame,
    scenario_bundle: dict[str, Any],
    ml_bundle: dict[str, Any],
    reports_dir: str | Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Generate all publication figures, `summary_metrics.json`, and `clinical_summary.md`."""
    rep_dir = Path(reports_dir)
    fig_dir = rep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cohort clinical metrics
    cohort_res = compute_cohort_summary(real_df, group_col="cohort")
    overall_metrics = compute_glycemic_metrics(real_df["glucose_mgdl"])
    cohort_wide = cohort_res["summary_wide"]

    # Per-cohort overall pooled metrics (not only mean across subjects)
    pooled_cohorts = {
        coh: compute_glycemic_metrics(c_df["glucose_mgdl"])
        for coh, c_df in real_df.groupby("cohort")
    }

    real_scen_wide = scenario_bundle["real_summary"]["summary_wide"]
    sim_scen_wide = scenario_bundle["sim_comparison_table"]
    if sim_scen_wide is None or sim_scen_wide.empty:
        sim_scen_wide = scenario_bundle["sim_summary"]["summary_wide"]

    # 2. Generate 5 publication figures
    fig_paths = {
        "tir_tar_tbr_comparison": fig_dir / "tir_tar_tbr_comparison.png",
        "agp_profile": fig_dir / "agp_profile.png",
        "scenario_glucose_traces": fig_dir / "scenario_glucose_traces.png",
        "confusion_matrices": fig_dir / "confusion_matrices.png",
        "feature_importance": fig_dir / "feature_importance.png",
    }

    plot_tir_tar_tbr_comparison(cohort_wide, real_scen_wide, sim_scen_wide, fig_paths["tir_tar_tbr_comparison"])
    plot_agp_profile(real_df, fig_paths["agp_profile"])
    plot_scenario_glucose_traces(scenario_bundle["sim_raw_df"], fig_paths["scenario_glucose_traces"])
    plot_confusion_matrices(ml_bundle["metrics"], fig_paths["confusion_matrices"])
    plot_feature_importance(ml_bundle["feature_importance"], fig_paths["feature_importance"])

    # 3. Build summary_metrics.json
    real_ep_counts = (
        scenario_bundle["real_episodes_df"]
        .groupby(["scenario", "cohort"])["episode_id"]
        .count()
        .reset_index(name="n_episodes")
    )

    summary_payload = {
        "cohorts": {
            "overall": overall_metrics,
            "pooled_by_cohort": pooled_cohorts,
            "subject_level_summary": cohort_wide,
        },
        "real_scenarios": {
            "episode_counts": real_ep_counts,
            "scenario_summary": real_scen_wide,
            "exercise_mode_comparison": scenario_bundle["exercise_comparison"],
            "stats_omnibus": scenario_bundle["real_stats"]["omnibus"],
            "stats_pairwise": scenario_bundle["real_stats"]["pairwise"],
        },
        "simulator_stress_suite": {
            "n_subjects": int(scenario_bundle["sim_raw_df"]["subject_id"].nunique()),
            "n_centers": int(scenario_bundle["sim_raw_df"]["center_id"].nunique()),
            "n_rows": int(len(scenario_bundle["sim_raw_df"])),
            "scenario_summary": sim_scen_wide,
            "stats_omnibus": scenario_bundle["sim_stats"]["omnibus"],
            "stats_pairwise": scenario_bundle["sim_stats"]["pairwise"],
        },
        "ml_summary": ml_bundle["metrics"]["summary"],
        "figures": {k: str(v) for k, v in fig_paths.items()},
    }

    summary_json_path = rep_dir / "summary_metrics.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(summary_payload), f, indent=2)

    # 4. Write clinical_summary.md
    azt_m = pooled_cohorts.get("AZT1D", {})
    hupa_m = pooled_cohorts.get("HUPA-UCM", {})
    ml_s = ml_bundle["metrics"]["summary"]
    t1_best = ml_bundle["metrics"]["tasks"]["glycemic_zone_t30"]
    t2_best = ml_bundle["metrics"]["tasks"]["scenario_classifier"]
    t1_m = t1_best["group_split"]["models"][t1_best["best_model"]]
    t2_m = t2_best["group_split"]["models"][t2_best["best_model"]]

    md_lines = [
        "# Automated Insulin Delivery (AID/HCL) Clinical & ML Summary",
        "",
        "## 1. Real-World Cohort Consensus Metrics (N = 50 Subjects)",
        "| Cohort | Readings | Mean Glucose (mg/dL) | CV (%) | GMI (%) | TIR 70–180 (%) | TAR >180 (%) | TBR <70 (%) | GRI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **AZT1D (Real HCL)** | {azt_m.get('n_readings', 0):,} | {azt_m.get('mean_glucose', 0):.1f} | {azt_m.get('cv_pct', 0):.1f} | {azt_m.get('gmi_pct', 0):.2f} | {azt_m.get('tir_70_180_pct', 0):.2f} | {azt_m.get('tar_gt180_pct', 0):.2f} | {azt_m.get('tbr_lt70_pct', 0):.2f} | {azt_m.get('gri', 0):.2f} |",
        f"| **HUPA-UCM (Free-Living)** | {hupa_m.get('n_readings', 0):,} | {hupa_m.get('mean_glucose', 0):.1f} | {hupa_m.get('cv_pct', 0):.1f} | {hupa_m.get('gmi_pct', 0):.2f} | {hupa_m.get('tir_70_180_pct', 0):.2f} | {hupa_m.get('tar_gt180_pct', 0):.2f} | {hupa_m.get('tbr_lt70_pct', 0):.2f} | {hupa_m.get('gri', 0):.2f} |",
        f"| **Combined** | {overall_metrics.get('n_readings', 0):,} | {overall_metrics.get('mean_glucose', 0):.1f} | {overall_metrics.get('cv_pct', 0):.1f} | {overall_metrics.get('gmi_pct', 0):.2f} | {overall_metrics.get('tir_70_180_pct', 0):.2f} | {overall_metrics.get('tar_gt180_pct', 0):.2f} | {overall_metrics.get('tbr_lt70_pct', 0):.2f} | {overall_metrics.get('gri', 0):.2f} |",
        "",
        "## 2. Multicenter Inpatient HCL Stress-Test Suite (24 Subjects x 4 Centers)",
        "| Scenario | TIR 70–180 (%) | TAR >180 (%) | TBR <70 (%) | CV (%) | GRI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in sim_scen_wide.iterrows():
        md_lines.append(
            f"| `{row['scenario']}` | {row['tir_70_180_pct_mean']:.2f} | {row['tar_gt180_pct_mean']:.2f} | "
            f"{row['tbr_lt70_pct_mean']:.2f} | {row['cv_pct_mean']:.2f} | {row['gri_mean']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Leak-Free Machine Learning Evaluation (Unseen Subjects via GroupShuffleSplit & GroupKFold)",
            f"- **Task 1 (30-min Glycemic Zone)**: Best = **{ml_s['glycemic_zone_best_model']}** | "
            f"Test Accuracy = **{t1_m['accuracy']*100:.2f}%** | Macro-F1 = **{t1_m['macro_f1']:.4f}** | "
            f"Weighted-F1 = **{t1_m['weighted_f1']:.4f}** | ROC-AUC (OvR) = **{t1_m['roc_auc_ovr']:.4f}** | "
            f"5-fold GroupKFold Acc = **{t1_best['group_kfold']['accuracy_mean']*100:.2f}% ± {t1_best['group_kfold']['accuracy_std']*100:.2f}%**",
            f"- **Task 2 (Causal Scenario Risk Classifier)**: Best = **{ml_s['scenario_best_model']}** | "
            f"Test Accuracy = **{t2_m['accuracy']*100:.2f}%** | Macro-F1 = **{t2_m['macro_f1']:.4f}** | "
            f"Weighted-F1 = **{t2_m['weighted_f1']:.4f}** | ROC-AUC (OvR) = **{t2_m['roc_auc_ovr']:.4f}** | "
            f"5-fold GroupKFold Acc = **{t2_best['group_kfold']['accuracy_mean']*100:.2f}% ± {t2_best['group_kfold']['accuracy_std']*100:.2f}%**",
            "",
            "## 4. Generated Figures",
        ]
    )
    for name, fpath in fig_paths.items():
        md_lines.append(f"- `{name}`: `{fpath}`")

    md_path = rep_dir / "clinical_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "summary_json": str(summary_json_path),
        "clinical_summary_md": str(md_path),
        "figures": {k: str(v) for k, v in fig_paths.items()},
    }
