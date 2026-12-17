"""International consensus CGM glycemic metrics and statistical comparisons.

Implements Battelino et al. (Diabetes Care 2019) consensus CGM metrics,
Klonoff et al. (2023) Glycemia Risk Index (GRI), Ambulatory Glucose Profile
(AGP) 5-minute time-of-day percentile curves, and non-parametric scenario
comparisons (Kruskal-Wallis, Friedman, Mann-Whitney U, Wilcoxon signed-rank).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


CONSENSUS_METRIC_COLS: tuple[str, ...] = (
    "n_readings",
    "valid_pct",
    "mean_glucose",
    "sd_glucose",
    "cv_pct",
    "gmi_pct",
    "tir_70_180_pct",
    "tar_gt180_pct",
    "tar_180_250_pct",
    "tar_gt250_pct",
    "tbr_lt70_pct",
    "tbr_54_70_pct",
    "tbr_lt54_pct",
    "gri",
)


def compute_glycemic_metrics(
    glucose_series: pd.Series | np.ndarray | Sequence[float],
) -> dict[str, float | int]:
    """Compute international consensus CGM glycemic metrics on glucose (mg/dL).

    Parameters
    ----------
    glucose_series : array-like
        CGM glucose values in mg/dL. Non-finite values (NaN/inf) are excluded
        from glycemic metrics while reflected in ``valid_pct``.

    Returns
    -------
    dict
        Dictionary containing ``n_readings``, ``valid_pct``, ``mean_glucose``,
        ``sd_glucose``, ``cv_pct``, ``gmi_pct``, ``tir_70_180_pct``,
        ``tar_gt180_pct``, ``tar_180_250_pct``, ``tar_gt250_pct``,
        ``tbr_lt70_pct``, ``tbr_54_70_pct``, ``tbr_lt54_pct``, and ``gri``.
    """
    arr = pd.to_numeric(pd.Series(glucose_series), errors="coerce").to_numpy(dtype=float)
    total_count = int(arr.size)
    valid = arr[np.isfinite(arr)]
    n_readings = int(valid.size)
    valid_pct = float(100.0 * n_readings / total_count) if total_count > 0 else 0.0

    if n_readings == 0:
        return {
            "n_readings": 0,
            "valid_pct": 0.0,
            "mean_glucose": float("nan"),
            "sd_glucose": float("nan"),
            "cv_pct": float("nan"),
            "gmi_pct": float("nan"),
            "tir_70_180_pct": float("nan"),
            "tar_gt180_pct": float("nan"),
            "tar_180_250_pct": float("nan"),
            "tar_gt250_pct": float("nan"),
            "tbr_lt70_pct": float("nan"),
            "tbr_54_70_pct": float("nan"),
            "tbr_lt54_pct": float("nan"),
            "gri": float("nan"),
        }

    mean_glucose = float(np.mean(valid))
    sd_glucose = float(np.std(valid, ddof=1)) if n_readings > 1 else 0.0
    cv_pct = float(100.0 * sd_glucose / mean_glucose) if mean_glucose > 0 else 0.0
    gmi_pct = float(3.31 + 0.02392 * mean_glucose)

    tir_70_180_pct = float(100.0 * np.mean((valid >= 70.0) & (valid <= 180.0)))
    tar_gt180_pct = float(100.0 * np.mean(valid > 180.0))
    tar_gt250_pct = float(100.0 * np.mean(valid > 250.0))
    tbr_lt70_pct = float(100.0 * np.mean(valid < 70.0))
    tbr_lt54_pct = float(100.0 * np.mean(valid < 54.0))

    tar_180_250_pct = float(tar_gt180_pct - tar_gt250_pct)
    tbr_54_70_pct = float(tbr_lt70_pct - tbr_lt54_pct)

    # Glycemia Risk Index (Klonoff et al., J Diabetes Sci Technol 2023)
    gri = float(
        (3.0 * tbr_lt54_pct)
        + (2.4 * tbr_54_70_pct)
        + (1.6 * tar_gt250_pct)
        + (0.8 * tar_180_250_pct)
    )

    return {
        "n_readings": n_readings,
        "valid_pct": valid_pct,
        "mean_glucose": mean_glucose,
        "sd_glucose": sd_glucose,
        "cv_pct": cv_pct,
        "gmi_pct": gmi_pct,
        "tir_70_180_pct": tir_70_180_pct,
        "tar_gt180_pct": tar_gt180_pct,
        "tar_180_250_pct": tar_180_250_pct,
        "tar_gt250_pct": tar_gt250_pct,
        "tbr_lt70_pct": tbr_lt70_pct,
        "tbr_54_70_pct": tbr_54_70_pct,
        "tbr_lt54_pct": tbr_lt54_pct,
        "gri": gri,
    }


def _compute_per_subject_metrics(
    df: pd.DataFrame,
    group_col: str | None,
    glucose_col: str,
    subject_col: str,
) -> pd.DataFrame:
    """Compute per-subject glycemic metrics grouped by ``group_col`` and ``subject_col``."""
    if glucose_col not in df.columns:
        raise KeyError(f"Column '{glucose_col}' not found in DataFrame.")

    has_group = group_col is not None and group_col in df.columns
    has_subject = subject_col in df.columns

    work = df.copy()
    if not has_group:
        group_key = "_group"
        work[group_key] = "All"
    else:
        group_key = group_col

    if not has_subject:
        subj_key = "_subject"
        work[subj_key] = work[group_key].astype(str)
    else:
        subj_key = subject_col

    rows: list[dict[str, Any]] = []
    for (grp, subj), sub_df in work.groupby([group_key, subj_key], sort=True, dropna=False):
        metrics = compute_glycemic_metrics(sub_df[glucose_col])
        row: dict[str, Any] = {}
        if has_group:
            row[group_key] = grp
        if has_subject:
            row[subj_key] = subj
        else:
            row["subject_id"] = subj
        row.update(metrics)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_cohort_summary(
    df: pd.DataFrame,
    group_col: str | None = "cohort",
    glucose_col: str = "glucose_mgdl",
    subject_col: str = "subject_id",
) -> dict[str, pd.DataFrame]:
    """Compute per-subject glycemic metrics and cohort-level summary statistics.

    Parameters
    ----------
    df : pd.DataFrame
        CGM dataset containing glucose values and optionally group/subject columns.
    group_col : str or None, default "cohort"
        Column identifying cohorts or scenarios. If None or absent, summarizes
        the entire dataset as a single group.
    glucose_col : str, default "glucose_mgdl"
        Column containing CGM readings in mg/dL.
    subject_col : str, default "subject_id"
        Column identifying individual subjects.

    Returns
    -------
    dict[str, pd.DataFrame]
        - ``per_subject``: One row per (group, subject) with all consensus metrics.
        - ``summary``: Long-format cohort summary with ``n_subjects``, ``mean``,
          ``std``, ``median``, ``q25``, ``q75``, ``iqr`` per metric and group.
        - ``summary_wide``: One row per group with ``<metric>_mean``, ``<metric>_std``,
          ``<metric>_median``, ``<metric>_iqr`` columns for display tables.
    """
    per_subject_df = _compute_per_subject_metrics(
        df=df,
        group_col=group_col,
        glucose_col=glucose_col,
        subject_col=subject_col,
    )

    if per_subject_df.empty:
        return {
            "per_subject": per_subject_df,
            "summary": pd.DataFrame(
                columns=["group", "metric", "n_subjects", "mean", "std", "median", "q25", "q75", "iqr"]
            ),
            "summary_wide": pd.DataFrame(),
        }

    use_group = group_col if (group_col is not None and group_col in per_subject_df.columns) else None
    metric_cols = [c for c in CONSENSUS_METRIC_COLS if c in per_subject_df.columns]

    if use_group is None:
        grouped: Iterable[tuple[Any, pd.DataFrame]] = [("All", per_subject_df)]
        out_group_col = "group"
    else:
        grouped = per_subject_df.groupby(use_group, sort=True, dropna=False)
        out_group_col = use_group

    summary_rows: list[dict[str, Any]] = []
    wide_rows: list[dict[str, Any]] = []

    for grp_name, grp_df in grouped:
        wide_row: dict[str, Any] = {
            out_group_col: grp_name,
            "n_subjects": int(len(grp_df)),
            "total_readings": int(grp_df["n_readings"].sum()) if "n_readings" in grp_df else 0,
        }
        for metric in metric_cols:
            vals = pd.to_numeric(grp_df[metric], errors="coerce").dropna().to_numpy(dtype=float)
            n_subj = int(vals.size)
            if n_subj == 0:
                mean_v = std_v = med_v = q25_v = q75_v = iqr_v = float("nan")
            else:
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1)) if n_subj > 1 else 0.0
                q25_v, med_v, q75_v = [float(x) for x in np.percentile(vals, [25.0, 50.0, 75.0])]
                iqr_v = float(q75_v - q25_v)

            summary_rows.append(
                {
                    out_group_col: grp_name,
                    "metric": metric,
                    "n_subjects": n_subj,
                    "mean": mean_v,
                    "std": std_v,
                    "median": med_v,
                    "q25": q25_v,
                    "q75": q75_v,
                    "iqr": iqr_v,
                }
            )
            wide_row[f"{metric}_mean"] = mean_v
            wide_row[f"{metric}_std"] = std_v
            wide_row[f"{metric}_median"] = med_v
            wide_row[f"{metric}_iqr"] = iqr_v

        wide_rows.append(wide_row)

    return {
        "per_subject": per_subject_df.reset_index(drop=True),
        "summary": pd.DataFrame(summary_rows),
        "summary_wide": pd.DataFrame(wide_rows),
    }


def compute_agp_profile(
    df: pd.DataFrame,
    group_col: str | None = None,
    timestamp_col: str = "timestamp",
    glucose_col: str = "glucose_mgdl",
) -> pd.DataFrame:
    """Compute 5-minute time-of-day Ambulatory Glucose Profile (AGP) percentiles.

    Parameters
    ----------
    df : pd.DataFrame
        CGM DataFrame with timestamp and glucose columns.
    group_col : str or None, default None
        Optional grouping column (e.g., ``"cohort"`` or ``"scenario"``).
    timestamp_col : str, default "timestamp"
        Timestamp column name.
    glucose_col : str, default "glucose_mgdl"
        Glucose column name in mg/dL.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame with ``minute_of_day``, ``time_of_day``,
        ``hours_from_midnight``, ``p05``, ``p25``, ``p50``, ``p75``, ``p95``,
        ``mean``, ``n_readings`` (plus ``group_col`` if supplied).
    """
    if timestamp_col not in df.columns or glucose_col not in df.columns:
        raise KeyError(f"DataFrame must contain '{timestamp_col}' and '{glucose_col}'.")

    cols = [timestamp_col, glucose_col]
    has_group = group_col is not None and group_col in df.columns
    if has_group:
        cols.append(group_col)  # type: ignore[arg-type]

    work = df[cols].copy()
    work[timestamp_col] = pd.to_datetime(work[timestamp_col], errors="coerce")
    work[glucose_col] = pd.to_numeric(work[glucose_col], errors="coerce")
    work = work.dropna(subset=[timestamp_col, glucose_col])

    if work.empty:
        base_cols = ([group_col] if has_group else []) + [
            "minute_of_day",
            "time_of_day",
            "hours_from_midnight",
            "p05",
            "p25",
            "p50",
            "p75",
            "p95",
            "mean",
            "n_readings",
        ]
        return pd.DataFrame(columns=base_cols)

    work["minute_of_day"] = (
        (work[timestamp_col].dt.hour * 60 + work[timestamp_col].dt.minute) // 5
    ) * 5

    group_keys = [group_col, "minute_of_day"] if has_group else ["minute_of_day"]
    grouped = work.groupby(group_keys, sort=True)[glucose_col]

    agg_df = grouped.agg(
        p05=lambda s: float(np.percentile(s, 5.0)),
        p25=lambda s: float(np.percentile(s, 25.0)),
        p50=lambda s: float(np.percentile(s, 50.0)),
        p75=lambda s: float(np.percentile(s, 75.0)),
        p95=lambda s: float(np.percentile(s, 95.0)),
        mean="mean",
        n_readings="count",
    ).reset_index()

    agg_df["time_of_day"] = agg_df["minute_of_day"].map(
        lambda m: f"{int(m) // 60:02d}:{int(m) % 60:02d}"
    )
    agg_df["hours_from_midnight"] = agg_df["minute_of_day"].astype(float) / 60.0

    ordered_cols = ([group_col] if has_group else []) + [
        "minute_of_day",
        "time_of_day",
        "hours_from_midnight",
        "p05",
        "p25",
        "p50",
        "p75",
        "p95",
        "mean",
        "n_readings",
    ]
    return agg_df[ordered_cols].sort_values(group_keys).reset_index(drop=True)


def _holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values preserving order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (np.isnan(x[1]), x[1]))
    adjusted = [float("nan")] * m
    running_max = 0.0
    valid_m = sum(1 for _, p in indexed if np.isfinite(p))
    rank = 0
    for orig_idx, p in indexed:
        if not np.isfinite(p):
            continue
        adj = min(1.0, p * (valid_m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
        rank += 1
    return adjusted


def compare_scenarios_stats(
    df: pd.DataFrame,
    group_col: str = "scenario",
    subject_col: str = "subject_id",
    glucose_col: str = "glucose_mgdl",
    metrics: Sequence[str] = ("tir_70_180_pct", "tar_gt180_pct", "tbr_lt70_pct", "gri"),
) -> dict[str, pd.DataFrame]:
    """Compare glycemic metrics across scenarios using non-parametric tests.

    Computes per-subject metrics per scenario, then runs:
    1. Omnibus Kruskal-Wallis H-test (with epsilon-squared effect size) and
       paired Friedman test when all scenarios share common subjects.
    2. Pairwise Mann-Whitney U tests (with rank-biserial correlation) and
       paired Wilcoxon signed-rank tests (with matched-pairs rank-biserial
       effect size and Holm-Bonferroni adjusted p-values).

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys: ``omnibus``, ``pairwise``, and ``per_subject``.
    """
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame.")

    per_subject = _compute_per_subject_metrics(
        df=df,
        group_col=group_col,
        glucose_col=glucose_col,
        subject_col=subject_col,
    )

    groups = sorted(per_subject[group_col].dropna().unique().tolist())
    omnibus_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []

    has_subj = subject_col in per_subject.columns

    for metric in metrics:
        if metric not in per_subject.columns:
            continue

        group_arrays = []
        valid_groups = []
        for g in groups:
            vals = (
                pd.to_numeric(per_subject.loc[per_subject[group_col] == g, metric], errors="coerce")
                .dropna()
                .to_numpy(dtype=float)
            )
            if vals.size > 0:
                group_arrays.append(vals)
                valid_groups.append(g)

        k = len(group_arrays)
        total_n = sum(arr.size for arr in group_arrays)

        kw_stat = kw_p = eps_sq = float("nan")
        if k >= 2 and total_n > k:
            combined_vals = np.concatenate(group_arrays)
            if np.ptp(combined_vals) == 0.0:
                kw_stat, kw_p, eps_sq = 0.0, 1.0, 0.0
            else:
                kw_res = stats.kruskal(*group_arrays)
                kw_stat = float(kw_res.statistic)
                kw_p = float(kw_res.pvalue)
                eps_sq = float(max(0.0, (kw_stat - k + 1.0) / (total_n - k)))

        friedman_stat = friedman_p = float("nan")
        n_paired_all = 0
        if has_subj and k >= 3:
            piv = per_subject.pivot_table(
                index=subject_col, columns=group_col, values=metric, aggfunc="mean"
            )[valid_groups].dropna()
            n_paired_all = int(len(piv))
            if n_paired_all >= 3:
                cols_data = [piv[g].to_numpy(dtype=float) for g in valid_groups]
                if np.ptp(np.column_stack(cols_data)) == 0.0:
                    friedman_stat, friedman_p = 0.0, 1.0
                else:
                    fr_res = stats.friedmanchisquare(*cols_data)
                    friedman_stat = float(fr_res.statistic)
                    friedman_p = float(fr_res.pvalue)

        omnibus_rows.append(
            {
                "metric": metric,
                "n_groups": k,
                "total_subject_observations": total_n,
                "kruskal_stat": kw_stat,
                "kruskal_pvalue": kw_p,
                "epsilon_sq": eps_sq,
                "n_paired_subjects": n_paired_all,
                "friedman_stat": friedman_stat,
                "friedman_pvalue": friedman_p,
            }
        )

        metric_pair_rows: list[dict[str, Any]] = []
        for g_a, g_b in combinations(valid_groups, 2):
            vals_a = (
                pd.to_numeric(per_subject.loc[per_subject[group_col] == g_a, metric], errors="coerce")
                .dropna()
                .to_numpy(dtype=float)
            )
            vals_b = (
                pd.to_numeric(per_subject.loc[per_subject[group_col] == g_b, metric], errors="coerce")
                .dropna()
                .to_numpy(dtype=float)
            )

            n_a, n_b = int(vals_a.size), int(vals_b.size)
            mwu_res = stats.mannwhitneyu(vals_a, vals_b, alternative="two-sided")
            mwu_stat = float(mwu_res.statistic)
            mwu_p = float(mwu_res.pvalue)
            rank_biserial_r = float((2.0 * mwu_stat) / (n_a * n_b) - 1.0) if (n_a * n_b) > 0 else float("nan")

            wilcoxon_stat = wilcoxon_p = wilcoxon_r = float("nan")
            n_paired = 0
            mean_diff = float(np.mean(vals_a) - np.mean(vals_b))
            median_diff = float(np.median(vals_a) - np.median(vals_b))

            if has_subj:
                sub_a = per_subject[per_subject[group_col] == g_a].set_index(subject_col)[metric]
                sub_b = per_subject[per_subject[group_col] == g_b].set_index(subject_col)[metric]
                paired = pd.concat([sub_a.rename("a"), sub_b.rename("b")], axis=1).dropna()
                n_paired = int(len(paired))
                if n_paired >= 1:
                    diffs = (paired["a"] - paired["b"]).to_numpy(dtype=float)
                    mean_diff = float(np.mean(diffs))
                    median_diff = float(np.median(diffs))
                    nz_diffs = diffs[diffs != 0.0]
                    if nz_diffs.size == 0:
                        wilcoxon_stat, wilcoxon_p, wilcoxon_r = 0.0, 1.0, 0.0
                    elif nz_diffs.size >= 2:
                        w_res = stats.wilcoxon(paired["a"], paired["b"], alternative="two-sided")
                        wilcoxon_stat = float(w_res.statistic)
                        wilcoxon_p = float(w_res.pvalue)
                        ranks = stats.rankdata(np.abs(nz_diffs))
                        r_plus = float(np.sum(ranks[nz_diffs > 0]))
                        r_minus = float(np.sum(ranks[nz_diffs < 0]))
                        total_rank = r_plus + r_minus
                        wilcoxon_r = float((r_plus - r_minus) / total_rank) if total_rank > 0 else 0.0

            metric_pair_rows.append(
                {
                    "metric": metric,
                    "group_a": g_a,
                    "group_b": g_b,
                    "n_a": n_a,
                    "n_b": n_b,
                    "mean_a": float(np.mean(vals_a)),
                    "mean_b": float(np.mean(vals_b)),
                    "median_a": float(np.median(vals_a)),
                    "median_b": float(np.median(vals_b)),
                    "mean_diff": mean_diff,
                    "median_diff": median_diff,
                    "mwu_stat": mwu_stat,
                    "mwu_pvalue": mwu_p,
                    "rank_biserial_r": rank_biserial_r,
                    "n_paired": n_paired,
                    "wilcoxon_stat": wilcoxon_stat,
                    "wilcoxon_pvalue": wilcoxon_p,
                    "wilcoxon_r": wilcoxon_r,
                }
            )

        if metric_pair_rows:
            mwu_adj = _holm_bonferroni([r["mwu_pvalue"] for r in metric_pair_rows])
            wil_adj = _holm_bonferroni([r["wilcoxon_pvalue"] for r in metric_pair_rows])
            for row, ma, wa in zip(metric_pair_rows, mwu_adj, wil_adj):
                row["mwu_pvalue_holm"] = ma
                row["wilcoxon_pvalue_holm"] = wa
            pairwise_rows.extend(metric_pair_rows)

    return {
        "omnibus": pd.DataFrame(omnibus_rows),
        "pairwise": pd.DataFrame(pairwise_rows),
        "per_subject": per_subject.reset_index(drop=True),
    }
