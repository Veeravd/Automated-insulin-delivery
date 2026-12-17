"""
Automated Insulin Delivery (AID) / Hybrid Closed-Loop (HCL) Clinical & ML Analytics Dashboard.

Interactive Streamlit + Plotly application featuring:
1. Patient Upload (CSV/XLSX/JSON/TXT/Image), Care Plan & AI Clinical Chatbot
2. Overview & International Consensus CGM Metrics (AZT1D + HUPA-UCM)
3. Real-World Scenario Analysis & Non-Parametric Statistical Testing
4. Live Physiological Inpatient HCL Stress-Test Simulator & Multicenter Breakdown
5. Leak-Free ML Glycemic Zone & Scenario Risk Predictors (>91% Unseen-Subject Accuracy)
6. Per-Subject Telemetry & Rate-of-Change Explorer
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aid_hcl.clinical_advisor import assess_patient_status, generate_chat_response  # noqa: E402
from aid_hcl.clinical_metrics import (  # noqa: E402
    compute_agp_profile,
    compute_cohort_summary,
    compute_glycemic_metrics,
)
from aid_hcl.data_loader import load_unified_dataset  # noqa: E402
from aid_hcl.features import CAUSAL_FEATURE_COLS, ZONE_LABELS  # noqa: E402
from aid_hcl.patient_intake import (  # noqa: E402
    build_manual_patient_summary,
    get_sample_patient_profiles,
    parse_patient_upload,
)
from aid_hcl.scenarios import SCENARIO_LABELS  # noqa: E402
from aid_hcl.simulator import run_hcl_scenario, run_multicenter_stress_suite  # noqa: E402

st.set_page_config(
    page_title="AID / HCL Clinical AI & Telemetry Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "tir": "#10b981",
    "tar_mild": "#f59e0b",
    "tar_sev": "#dc2626",
    "tbr_mild": "#fb7185",
    "tbr_sev": "#9f1239",
    "primary": "#0284c7",
    "secondary": "#0f766e",
    "indigo": "#4f46e5",
    "slate": "#475569",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f8fafc;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #0e7490 55%, #0284c7 100%);
            color: #ffffff;
            padding: 1.4rem 1.8rem;
            border-radius: 16px;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #e0f2fe;
            margin: 0 0 0.75rem 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .pill-badge {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #ffffff;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .kpi-card {
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            color: #ffffff;
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.10);
            margin-bottom: 0.5rem;
        }
        .kpi-emerald { background: linear-gradient(135deg, #059669 0%, #10b981 100%); }
        .kpi-amber   { background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%); }
        .kpi-crimson { background: linear-gradient(135deg, #be123c 0%, #f43f5e 100%); }
        .kpi-cyan    { background: linear-gradient(135deg, #0284c7 0%, #06b6d4 100%); }
        .kpi-teal    { background: linear-gradient(135deg, #0f766e 0%, #14b8a6 100%); }
        .kpi-indigo  { background: linear-gradient(135deg, #4338ca 0%, #6366f1 100%); }
        .kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.92;
            font-weight: 700;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            margin: 0.15rem 0;
            line-height: 1.15;
        }
        .kpi-foot {
            font-size: 0.76rem;
            opacity: 0.92;
        }
        .urgency-banner {
            border-radius: 14px;
            padding: 1.05rem 1.35rem;
            margin: 0.75rem 0 1.0rem 0;
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
            border-left: 7px solid;
        }
        .urgency-emergency {
            background: linear-gradient(90deg, #fff1f2 0%, #ffe4e6 100%);
            border-left-color: #dc2626;
            color: #7f1d1d;
        }
        .urgency-review {
            background: linear-gradient(90deg, #fffbeb 0%, #fef3c7 100%);
            border-left-color: #d97706;
            color: #78350f;
        }
        .urgency-ontrack {
            background: linear-gradient(90deg, #ecfdf5 0%, #d1fae5 100%);
            border-left-color: #059669;
            color: #064e3b;
        }
        .care-card {
            background: #ffffff;
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
            border-top: 5px solid #0284c7;
            margin-bottom: 0.85rem;
            min-height: 235px;
        }
        .care-insulin { border-top-color: #4f46e5; }
        .care-food    { border-top-color: #10b981; }
        .care-act     { border-top-color: #0284c7; }
        .care-checks  { border-top-color: #f59e0b; }
        .care-title {
            font-size: 1.03rem;
            font-weight: 800;
            color: #0f172a;
            margin-bottom: 0.45rem;
        }
        .risk-pill {
            display: inline-block;
            background: rgba(15, 23, 42, 0.08);
            border-radius: 999px;
            padding: 0.18rem 0.6rem;
            font-size: 0.76rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }
        .mode-pill-live {
            background: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-block;
        }
        .mode-pill-local {
            background: #e0f2fe;
            color: #075985;
            border: 1px solid #7dd3fc;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-block;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_gradient_card(label: str, value: str, footer: str, style_cls: str) -> str:
    return (
        f'<div class="kpi-card {style_cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-foot">{footer}</div>'
        f"</div>"
    )


@st.cache_data(show_spinner="Loading unified CGM dataset...")
def get_unified_data() -> pd.DataFrame:
    df = load_unified_dataset()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_json_artifact(rel_path: str) -> dict[str, Any] | None:
    path = ROOT_DIR / rel_path
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv_artifact(rel_path: str) -> pd.DataFrame | None:
    path = ROOT_DIR / rel_path
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_joblib_artifact(rel_path: str) -> Any | None:
    path = ROOT_DIR / rel_path
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def get_cached_sample_profiles() -> dict[str, dict[str, Any]]:
    return get_sample_patient_profiles()


@st.cache_data(show_spinner=False)
def get_cached_multicenter_suite() -> dict[str, Any]:
    return run_multicenter_stress_suite(n_subjects=24, n_centers=4, seed=42)


def render_kpi_row(metrics: dict[str, Any], extra_rate_info: dict[str, float] | None = None) -> None:
    cols = st.columns(6)
    cards = [
        (
            "TIR (70–180 mg/dL)",
            f"{metrics.get('tir_70_180_pct', 0.0):.1f}%",
            "Target >70% (Consensus)",
            "kpi-emerald",
        ),
        (
            "TAR (>180 mg/dL)",
            f"{metrics.get('tar_gt180_pct', 0.0):.1f}%",
            f">250 mg/dL: {metrics.get('tar_gt250_pct', 0.0):.1f}% (Target <25%)",
            "kpi-amber",
        ),
        (
            "TBR (<70 mg/dL)",
            f"{metrics.get('tbr_lt70_pct', 0.0):.1f}%",
            f"<54 mg/dL: {metrics.get('tbr_lt54_pct', 0.0):.1f}% (Target <4%)",
            "kpi-crimson",
        ),
        (
            "Mean / CV%",
            f"{metrics.get('mean_glucose', 0.0):.0f} mg/dL",
            f"CV: {metrics.get('cv_pct', 0.0):.1f}% (Target ≤36%)",
            "kpi-cyan",
        ),
        (
            "GMI (%)",
            f"{metrics.get('gmi_pct', 0.0):.2f}%",
            (
                f"Max Rise +{extra_rate_info.get('max_inc_hr', 0):.0f} / Drop -{extra_rate_info.get('max_dec_hr', 0):.0f}"
                if extra_rate_info
                else f"Valid CGM: {metrics.get('valid_pct', 0.0):.1f}%"
            ),
            "kpi-teal",
        ),
        (
            "GRI (Risk Index)",
            f"{metrics.get('gri', 0.0):.1f}",
            f"{int(metrics.get('n_readings', 0)):,} CGM readings",
            "kpi-indigo",
        ),
    ]
    for col, (lbl, val, foot, cls) in zip(cols, cards):
        col.markdown(render_gradient_card(lbl, val, foot, cls), unsafe_allow_html=True)


def compute_excursion_and_rate_stats(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty or "glucose_mgdl" not in df.columns:
        return {"max_inc_hr": 0.0, "max_dec_hr": 0.0, "hypo_lt70_n": 0, "hypo_lt54_n": 0, "hyper_gt180_n": 0, "hyper_gt250_n": 0}
    work = df[["subject_id", "timestamp", "glucose_mgdl"]].sort_values(["subject_id", "timestamp"]).copy()
    dg_hr = work.groupby("subject_id")["glucose_mgdl"].diff() * 12.0
    pos = dg_hr[dg_hr > 0]
    neg = -dg_hr[dg_hr < 0]
    g = pd.to_numeric(work["glucose_mgdl"], errors="coerce").dropna()
    return {
        "mean_inc_hr": float(pos.mean()) if not pos.empty else 0.0,
        "mean_dec_hr": float(neg.mean()) if not neg.empty else 0.0,
        "p95_inc_hr": float(np.percentile(pos, 95)) if not pos.empty else 0.0,
        "p95_dec_hr": float(np.percentile(neg, 95)) if not neg.empty else 0.0,
        "max_inc_hr": float(pos.max()) if not pos.empty else 0.0,
        "max_dec_hr": float(neg.max()) if not neg.empty else 0.0,
        "hypo_lt70_n": int((g < 70.0).sum()),
        "hypo_lt54_n": int((g < 54.0).sum()),
        "hyper_gt180_n": int((g > 180.0).sum()),
        "hyper_gt250_n": int((g > 250.0).sum()),
    }


def _col_or_mean(df: pd.DataFrame, base: str) -> pd.Series:
    if base in df.columns:
        return pd.to_numeric(df[base], errors="coerce").fillna(0.0)
    mean_col = f"{base}_mean"
    if mean_col in df.columns:
        return pd.to_numeric(df[mean_col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index)


def plot_tir_stacked_bars(summary_df: pd.DataFrame, group_col: str, title: str = "") -> go.Figure:
    fig = go.Figure()
    tbr_sev = _col_or_mean(summary_df, "tbr_lt54_pct")
    tbr_lt70 = _col_or_mean(summary_df, "tbr_lt70_pct")
    tbr_mild = (tbr_lt70 - tbr_sev).clip(lower=0.0)
    tir = _col_or_mean(summary_df, "tir_70_180_pct")
    tar_sev = _col_or_mean(summary_df, "tar_gt250_pct")
    tar_gt180 = _col_or_mean(summary_df, "tar_gt180_pct")
    tar_mild = (tar_gt180 - tar_sev).clip(lower=0.0)

    x_vals = summary_df[group_col].astype(str)
    segments = [
        ("TBR <54 mg/dL", tbr_sev, PALETTE["tbr_sev"]),
        ("TBR 54–70 mg/dL", tbr_mild, PALETTE["tbr_mild"]),
        ("TIR 70–180 mg/dL", tir, PALETTE["tir"]),
        ("TAR 180–250 mg/dL", tar_mild, PALETTE["tar_mild"]),
        ("TAR >250 mg/dL", tar_sev, PALETTE["tar_sev"]),
    ]
    for label, vals, color in segments:
        fig.add_trace(
            go.Bar(
                name=label,
                x=x_vals,
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" if v >= 3.0 else "" for v in vals],
                textposition="inside",
            )
        )
    fig.add_hline(y=70.0, line_dash="dash", line_color="#14532d", annotation_text="70% Target")
    fig.update_layout(
        title=title,
        barmode="stack",
        yaxis_title="Percentage of Readings (%)",
        yaxis=dict(range=[0, 103]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        template="plotly_white",
        height=430,
        margin=dict(t=70, b=40, l=50, r=20),
    )
    return fig


def plot_agp_figure(agp_df: pd.DataFrame, title: str = "Ambulatory Glucose Profile (AGP)") -> go.Figure:
    fig = go.Figure()
    x_col = "hours_from_midnight" if "hours_from_midnight" in agp_df.columns else agp_df.columns[0]
    x = agp_df[x_col]

    fig.add_hrect(y0=70, y1=180, fillcolor="rgba(16, 185, 129, 0.09)", line_width=0)
    fig.add_hline(y=70, line_dash="dash", line_color=PALETTE["tbr_sev"], annotation_text="70 mg/dL")
    fig.add_hline(y=180, line_dash="dash", line_color=PALETTE["tar_mild"], annotation_text="180 mg/dL")

    if {"p05", "p95"}.issubset(agp_df.columns):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([x, x[::-1]]),
                y=pd.concat([agp_df["p95"], agp_df["p05"][::-1]]),
                fill="toself",
                fillcolor="rgba(2, 132, 199, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="5th–95th Percentile",
            )
        )
    if {"p25", "p75"}.issubset(agp_df.columns):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([x, x[::-1]]),
                y=pd.concat([agp_df["p75"], agp_df["p25"][::-1]]),
                fill="toself",
                fillcolor="rgba(2, 132, 199, 0.30)",
                line=dict(color="rgba(255,255,255,0)"),
                name="25th–75th Percentile (IQR)",
            )
        )
    if "p50" in agp_df.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=agp_df["p50"],
                mode="lines",
                line=dict(color=PALETTE["primary"], width=3),
                name="Median (50th)",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Time of Day (Hours)",
        xaxis=dict(
            range=[0, 24],
            tickvals=[0, 4, 8, 12, 16, 20, 24],
            ticktext=["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"],
        ),
        yaxis_title="Glucose (mg/dL)",
        template="plotly_white",
        height=430,
        margin=dict(t=60, b=40, l=50, r=20),
    )
    return fig


def plot_patient_telemetry_and_rates(summary: dict[str, Any]) -> go.Figure | None:
    ts_df = summary.get("timeseries")
    if ts_df is None or not isinstance(ts_df, pd.DataFrame) or len(ts_df) < 2:
        return None
    work = ts_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp")
    dg_hr = pd.to_numeric(work.get("dg_dt_hr", work["glucose_mgdl"].diff() * 12.0), errors="coerce").fillna(0.0)
    rate_colors = [
        "#dc2626" if v <= -60 else ("#f43f5e" if v < 0 else ("#d97706" if v >= 60 else "#10b981"))
        for v in dg_hr
    ]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.48, 0.26, 0.26],
        subplot_titles=(
            "Patient CGM Trajectory (mg/dL) with 70–180 Target Band",
            "Glucose Increase / Decrease Rate (mg/dL/hr)",
            "Basal Rate (U/hr), Bolus (U), Carbs (g) & IOB (U)",
        ),
    )
    fig.add_hrect(y0=70, y1=180, fillcolor="rgba(16,185,129,0.09)", line_width=0, row=1, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color=PALETTE["tbr_sev"], row=1, col=1)
    fig.add_hline(y=180, line_dash="dash", line_color=PALETTE["tar_mild"], row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=work["timestamp"],
            y=work["glucose_mgdl"],
            name="CGM (mg/dL)",
            line=dict(color=PALETTE["primary"], width=2.5),
        ),
        row=1,
        col=1,
    )
    # 30-min projected point
    last_t = work["timestamp"].iloc[-1]
    proj_t = last_t + pd.Timedelta(minutes=30)
    fig.add_trace(
        go.Scatter(
            x=[last_t, proj_t],
            y=[summary["current_glucose_mgdl"], summary["projected_30m_glucose"]],
            name="30-Min Linear Projection",
            line=dict(color=PALETTE["indigo"], width=2.5, dash="dot"),
            mode="lines+markers",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(x=work["timestamp"], y=dg_hr, name="Rate (mg/dL/hr)", marker_color=rate_colors),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_color="#64748b", line_width=1, row=2, col=1)

    if "basal_rate" in work.columns:
        fig.add_trace(
            go.Scatter(x=work["timestamp"], y=work["basal_rate"], name="Basal (U/hr)", line=dict(color=PALETTE["secondary"])),
            row=3,
            col=1,
        )
    if "iob_u" in work.columns:
        fig.add_trace(
            go.Scatter(x=work["timestamp"], y=work["iob_u"], name="IOB (U)", line=dict(color=PALETTE["indigo"], dash="dot")),
            row=3,
            col=1,
        )
    if "bolus_u" in work.columns:
        fig.add_trace(
            go.Bar(x=work["timestamp"], y=work["bolus_u"], name="Bolus (U)", marker_color="#6366f1"),
            row=3,
            col=1,
        )
    if "carbs_g" in work.columns:
        fig.add_trace(
            go.Bar(x=work["timestamp"], y=work["carbs_g"], name="Carbs (g)", marker_color=PALETTE["tar_mild"]),
            row=3,
            col=1,
        )

    fig.update_layout(template="plotly_white", height=620, margin=dict(t=45, b=30))
    return fig


def build_manual_causal_vector(
    cgm_now: float,
    dg_dt_15m: float,
    dg_dt_30m: float,
    iob_u: float,
    cob_g: float,
    bolus_60m: float,
    carbs_60m: float,
    basal_rate: float,
    heart_rate: float,
    steps_30m: float,
    hour_of_day: float,
    mins_since_bolus: float,
    mins_since_carb: float,
    exercise_mode: bool,
) -> pd.DataFrame:
    """Construct a valid 66-column causal feature vector matching CAUSAL_FEATURE_COLS."""
    g0 = float(cgm_now)
    g5 = float(np.clip(g0 - dg_dt_15m * 5.0, 40.0, 400.0))
    g10 = float(np.clip(g0 - dg_dt_15m * 10.0, 40.0, 400.0))
    g15 = float(np.clip(g0 - dg_dt_15m * 15.0, 40.0, 400.0))
    g30 = float(np.clip(g0 - dg_dt_30m * 30.0, 40.0, 400.0))
    g45 = float(np.clip(g0 - dg_dt_30m * 45.0, 40.0, 400.0))
    g60 = float(np.clip(g0 - dg_dt_30m * 60.0, 40.0, 400.0))

    vals_30 = np.array([g0, g5, g10, g15, g30])
    vals_60 = np.array([g0, g5, g10, g15, g30, g45, g60])
    accel_15 = float(dg_dt_15m - dg_dt_30m)
    std_60 = float(np.std(vals_60)) if np.std(vals_60) > 1e-6 else 5.0
    angle = 2.0 * np.pi * (hour_of_day / 24.0)

    row: dict[str, float] = {
        "cgm_t0": g0,
        "cgm_lag_5m": g5,
        "cgm_lag_10m": g10,
        "cgm_lag_15m": g15,
        "cgm_lag_30m": g30,
        "cgm_lag_45m": g45,
        "cgm_lag_60m": g60,
        "dg_dt_5m": float(dg_dt_15m),
        "dg_dt_15m": float(dg_dt_15m),
        "dg_dt_30m": float(dg_dt_30m),
        "dg_dt_60m": float(dg_dt_30m),
        "d2g_dt2_15m": accel_15,
        "d2g_dt2_30m": accel_15 * 0.5,
        "cgm_linear_proj_30m": float(np.clip(g0 + dg_dt_15m * 30.0, 40.0, 400.0)),
        "dist_to_low_70": g0 - 70.0,
        "dist_to_high_180": 180.0 - g0,
        "cgm_roll_mean_30m": float(np.mean(vals_30)),
        "cgm_roll_std_30m": float(np.std(vals_30)),
        "cgm_roll_min_30m": float(np.min(vals_30)),
        "cgm_roll_max_30m": float(np.max(vals_30)),
        "cgm_roll_mean_60m": float(np.mean(vals_60)),
        "cgm_roll_std_60m": std_60,
        "cgm_roll_min_60m": float(np.min(vals_60)),
        "cgm_roll_max_60m": float(np.max(vals_60)),
        "cgm_roll_mean_120m": float(np.mean(vals_60)),
        "cgm_roll_std_120m": max(std_60, 8.0),
        "cgm_roll_min_120m": float(np.min(vals_60)),
        "cgm_roll_max_120m": float(np.max(vals_60)),
        "cgm_range_60m": float(np.max(vals_60) - np.min(vals_60)),
        "cgm_zscore_120m": float((g0 - np.mean(vals_60)) / max(std_60, 8.0)),
        "iob_u": float(iob_u),
        "iob_delta_15m": float(bolus_60m * 0.25 if mins_since_bolus <= 15 else -iob_u * 0.1),
        "cob_g": float(cob_g),
        "cob_delta_15m": float(carbs_60m * 0.3 if mins_since_carb <= 15 else -cob_g * 0.15),
        "bolus_u_cur": float(bolus_60m if mins_since_bolus == 0 else 0.0),
        "carbs_g_cur": float(carbs_60m if mins_since_carb == 0 else 0.0),
        "basal_rate_cur": float(basal_rate),
        "bolus_sum_30m": float(bolus_60m if mins_since_bolus <= 30 else 0.0),
        "bolus_sum_60m": float(bolus_60m),
        "bolus_sum_180m": float(bolus_60m),
        "carb_sum_30m": float(carbs_60m if mins_since_carb <= 30 else 0.0),
        "carb_sum_60m": float(carbs_60m),
        "carb_sum_180m": float(carbs_60m),
        "basal_mean_30m": float(basal_rate),
        "basal_mean_60m": float(basal_rate),
        "basal_mean_180m": float(basal_rate),
        "bolus_to_carb_ratio_60m": float(bolus_60m / max(carbs_60m, 1.0)),
        "mins_since_last_bolus": float(mins_since_bolus),
        "mins_since_last_carb": float(mins_since_carb),
        "last_bolus_rel_median": float(bolus_60m / 3.5),
        "heart_rate_filled": float(heart_rate),
        "hr_missing": 0.0,
        "hr_roll_mean_30m": float(heart_rate),
        "hr_roll_max_30m": float(heart_rate + (8.0 if heart_rate > 100 else 2.0)),
        "hr_roll_mean_60m": float(max(70.0, heart_rate * 0.92)),
        "hr_delta_baseline": float(heart_rate - 72.0),
        "steps_filled": float(steps_30m / 6.0),
        "steps_missing": 0.0,
        "steps_sum_30m": float(steps_30m),
        "steps_sum_60m": float(steps_30m * 1.4),
        "steps_sum_120m": float(steps_30m * 1.6),
        "activity_load_60m": float((steps_30m * 1.4) / 1000.0 + max(0.0, heart_rate - 72.0) / 30.0),
        "is_exercise_mode": 1.0 if exercise_mode else 0.0,
        "is_sleep_mode": 0.0,
        "tod_sin": float(np.sin(angle)),
        "tod_cos": float(np.cos(angle)),
    }
    return pd.DataFrame([[row[col] for col in CAUSAL_FEATURE_COLS]], columns=CAUSAL_FEATURE_COLS)


def render_patient_intake_and_ai_tab(gemini_api_key: str) -> None:
    st.subheader("Patient Data / Image Upload, Care Plan & AI Clinical Advisor")

    sample_profiles = get_cached_sample_profiles()
    preset_names = list(sample_profiles.keys())

    if "active_patient_summary" not in st.session_state:
        st.session_state["active_patient_summary"] = sample_profiles[preset_names[0]]
        st.session_state["active_source_label"] = f"Sample Preset: {preset_names[0]}"
        st.session_state["last_upload_token"] = None
        st.session_state["uploaded_image_bytes"] = None
        st.session_state["patient_chat_history"] = []

    # ------------------------------------------------------------------
    # 1. Intake Controls: Upload File/Image OR 1-Click Sample Preset
    # ------------------------------------------------------------------
    up_col, preset_col = st.columns([1.35, 1.0])
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload Single-Patient Telemetry (CSV, Excel, JSON, TXT) or CGM/Lab Image (PNG, JPG, WEBP)",
            type=["csv", "xlsx", "xls", "json", "txt", "png", "jpg", "jpeg", "webp"],
            key="patient_file_uploader",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            token = f"{uploaded_file.name}:{len(raw_bytes)}:{bool(gemini_api_key)}"
            if st.session_state.get("last_upload_token") != token:
                try:
                    parsed = parse_patient_upload(
                        raw_bytes,
                        filename=uploaded_file.name,
                        gemini_api_key=gemini_api_key or None,
                    )
                    st.session_state["active_patient_summary"] = parsed
                    st.session_state["active_source_label"] = f"Uploaded File: {uploaded_file.name}"
                    st.session_state["last_upload_token"] = token
                    ext = Path(uploaded_file.name).suffix.lower()
                    st.session_state["uploaded_image_bytes"] = raw_bytes if ext in {".png", ".jpg", ".jpeg", ".webp"} else None
                    st.session_state["patient_chat_history"] = []
                except Exception as exc:
                    st.error(f"Could not parse `{uploaded_file.name}`: {exc}")

    with preset_col:
        selected_preset = st.selectbox("Or Load 24h Demo Patient Scenario", preset_names, index=0)
        if st.button("Load Selected Demo Patient", width="stretch"):
            st.session_state["active_patient_summary"] = sample_profiles[selected_preset]
            st.session_state["active_source_label"] = f"Sample Preset: {selected_preset}"
            st.session_state["uploaded_image_bytes"] = None
            st.session_state["patient_chat_history"] = []

    summary = st.session_state["active_patient_summary"]
    st.caption(f"**Active Patient Profile**: `{st.session_state.get('active_source_label', '')}`")

    # Show Image Preview + Extraction Diagnostics if an image was uploaded
    if summary.get("image_extraction") is not None:
        img_ext = summary["image_extraction"]
        img_c1, img_c2 = st.columns([0.9, 1.4])
        with img_c1:
            if st.session_state.get("uploaded_image_bytes"):
                st.image(
                    Image.open(pd.io.common.BytesIO(st.session_state["uploaded_image_bytes"])),
                    caption=f"Uploaded Medical Image ({img_ext.get('filename', '')})",
                    width="stretch",
                )
        with img_c2:
            mode = img_ext.get("extraction_mode", "manual_review_ready")
            diag = img_ext.get("image_diagnostics", {})
            st.info(
                f"**Image Extraction Mode**: `{mode}`  \n"
                f"**Resolution**: {diag.get('width', '?')}×{diag.get('height', '?')} ({diag.get('format', 'IMG')})  \n"
                f"**Notes**: {img_ext.get('notes', 'Review and adjust telemetry below.')}"
            )
            if img_ext.get("extracted_text"):
                with st.expander("Extracted Image Text / OCR Snippet"):
                    st.text(img_ext["extracted_text"][:1500])

    # Editable Patient Telemetry Panel
    with st.expander("✏️ Review / Edit Patient Telemetry Values (Manual Override & Live Recalculation)", expanded=False):
        with st.form("edit_patient_telemetry_form"):
            e1, e2, e3, e4 = st.columns(4)
            ed_glucose = e1.number_input("Current Glucose (mg/dL)", 20.0, 600.0, float(summary.get("current_glucose_mgdl", 140.0)), 1.0)
            ed_rate = e2.number_input("Rate of Change (mg/dL/hr)", -300.0, 300.0, float(summary.get("dg_dt_hr", 0.0)), 5.0)
            ed_basal = e3.number_input("Basal Rate (U/hr)", 0.0, 10.0, float(summary.get("basal_rate_u_hr", 0.9)), 0.05)
            ed_bolus = e4.number_input("Last Bolus (U)", 0.0, 40.0, float(summary.get("recent_bolus_u", 0.0)), 0.5)

            e5, e6, e7, e8 = st.columns(4)
            ed_carbs = e5.number_input("Recent Carbs (g)", 0.0, 250.0, float(summary.get("recent_carbs_g", 0.0)), 5.0)
            default_a1c = float(summary["hba1c_pct"]) if summary.get("hba1c_pct") is not None else 7.0
            ed_a1c = e6.number_input("HbA1c (%)", 4.0, 16.0, default_a1c, 0.1)
            default_hr = float(summary["heart_rate"]) if summary.get("heart_rate") is not None else 76.0
            ed_hr = e7.number_input("Heart Rate (bpm)", 40.0, 220.0, default_hr, 1.0)
            ed_mode = e8.selectbox("Pump Device Mode", ["normal", "exercise", "sleep"], index=0)

            if st.form_submit_button("Apply Edited Values & Recalculate Care Plan", width="stretch"):
                updated = build_manual_patient_summary(
                    current_glucose_mgdl=float(ed_glucose),
                    dg_dt_hr=float(ed_rate),
                    basal_rate_u_hr=float(ed_basal),
                    bolus_u=float(ed_bolus),
                    carbs_g=float(ed_carbs),
                    hba1c_pct=float(ed_a1c),
                    heart_rate=float(ed_hr),
                    device_mode=ed_mode,
                    patient_id=str(summary.get("patient_id", "MANUAL_PATIENT")),
                    source_type="manual_edit",
                    filename=str(summary.get("filename", "manual_entry")),
                    image_extraction=summary.get("image_extraction"),
                    notes=["Telemetry updated interactively by user."],
                )
                st.session_state["active_patient_summary"] = updated
                st.session_state["active_source_label"] = "Manual / Edited Telemetry"
                summary = updated

    # ------------------------------------------------------------------
    # 2. Clinical Assessment & Urgency Banner
    # ------------------------------------------------------------------
    assessment = assess_patient_status(summary)
    urgency = assessment["urgency_level"]
    urg_cls = (
        "urgency-emergency"
        if urgency == "EMERGENCY"
        else ("urgency-review" if urgency == "CLINICAL_REVIEW" else "urgency-ontrack")
    )
    esc = assessment["treatment_escalation"]
    flags_html = "".join(f'<span class="risk-pill">{f}</span>' for f in assessment.get("risk_flags", []))
    er_items = "".join(f"<li>{item}</li>" for item in esc.get("when_to_seek_emergency", []))
    dr_items = "".join(f"<li>{item}</li>" for item in esc.get("when_to_contact_doctor", []))
    st.markdown(
        f"""
        <div class="urgency-banner {urg_cls}">
            <div style="font-size:1.12rem; font-weight:800; margin-bottom:0.25rem;">{assessment['urgency_badge']}</div>
            <div style="font-size:0.95rem; margin-bottom:0.45rem;">{assessment['summary_headline']}</div>
            <div style="margin-bottom:0.45rem;">{flags_html}</div>
            <div style="font-size:0.86rem;">
                <b>Immediate Step:</b> {esc['immediate_next_step']}
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem; margin-top:0.5rem;">
                    <div><b>When to Seek Emergency / Urgent Care:</b><ul style="margin:0.2rem 0 0 1.1rem;">{er_items}</ul></div>
                    <div><b>When to Contact Doctor / Endocrinologist:</b><ul style="margin:0.2rem 0 0 1.1rem;">{dr_items}</ul></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # 3. Color-Coded Clinical Telemetry, Rate-of-Change & ML Predictions
    # ------------------------------------------------------------------
    rate_info = assessment["rate_analysis"]
    gm = summary.get("glycemic_metrics", {})
    g_now = float(summary.get("current_glucose_mgdl", 120.0))
    dg_hr = float(summary.get("dg_dt_hr", 0.0))
    arrow = summary.get("trend_arrow", "→")

    p_cards = st.columns(6)
    p_cards[0].markdown(
        render_gradient_card(
            "Current Glucose",
            f"{g_now:.0f} mg/dL {arrow}",
            f"{rate_info['trend_label']} · 30m Proj: {rate_info['projected_30m_glucose']:.0f} mg/dL",
            "kpi-crimson" if (g_now < 70 or g_now >= 250) else ("kpi-amber" if g_now > 180 else "kpi-emerald"),
        ),
        unsafe_allow_html=True,
    )
    p_cards[1].markdown(
        render_gradient_card(
            "Increase / Decrease Rate",
            f"{dg_hr:+.0f} mg/dL/hr",
            f"Max ↑ +{rate_info['max_increase_rate_hr']:.0f} | Max ↓ -{rate_info['max_decrease_rate_hr']:.0f} mg/dL/hr",
            "kpi-cyan",
        ),
        unsafe_allow_html=True,
    )
    p_cards[2].markdown(
        render_gradient_card(
            "Insulin Rate & IOB",
            f"{summary.get('basal_rate_u_hr', 0.9):.2f} U/hr",
            f"IOB: {summary.get('iob_u', 0.0):.2f} U · Last Bolus: {summary.get('recent_bolus_u', 0.0):.1f} U",
            "kpi-indigo",
        ),
        unsafe_allow_html=True,
    )
    p_cards[3].markdown(
        render_gradient_card(
            "Active COB & Carbs",
            f"{summary.get('cob_g', 0.0):.1f} g COB",
            f"Recent Carbs: {summary.get('recent_carbs_g', 0.0):.0f} g",
            "kpi-amber",
        ),
        unsafe_allow_html=True,
    )
    p_cards[4].markdown(
        render_gradient_card(
            "TIR / GMI / GRI",
            f"{gm.get('tir_70_180_pct', 0.0):.1f}% TIR",
            f"GMI {gm.get('gmi_pct', 0.0):.2f}% · TAR {gm.get('tar_gt180_pct', 0.0):.1f}% · TBR {gm.get('tbr_lt70_pct', 0.0):.1f}%",
            "kpi-teal",
        ),
        unsafe_allow_html=True,
    )
    p_cards[5].markdown(
        render_gradient_card(
            "ML Risk Forecast (>91% Models)",
            f"{summary.get('predicted_zone', 'TIR')}",
            f"Scenario: {summary.get('predicted_scenario', 'normal')} ({summary.get('ml_confidence_pct', 0.0):.1f}%)",
            "kpi-indigo",
        ),
        unsafe_allow_html=True,
    )

    # Trace + ML Probability Breakdown
    trace_fig = plot_patient_telemetry_and_rates(summary)
    if trace_fig is not None:
        t_col, ml_col = st.columns([2.1, 1.0])
        with t_col:
            st.plotly_chart(trace_fig, width="stretch")
        with ml_col:
            st.markdown("#### Live ML Risk Probabilities")
            z_probs = summary.get("zone_probabilities", {})
            if z_probs:
                z_df = pd.DataFrame({"Zone": list(z_probs.keys()), "Probability (%)": [v * 100.0 for v in z_probs.values()]})
                fig_z = px.bar(
                    z_df,
                    x="Zone",
                    y="Probability (%)",
                    color="Zone",
                    color_discrete_map={"TBR (<70)": "#dc2626", "TIR (70-180)": "#10b981", "TAR (>180)": "#f59e0b"},
                    range_y=[0, 100],
                    title="30-Min Glycemic Zone Forecast",
                    template="plotly_white",
                    height=285,
                )
                fig_z.update_layout(showlegend=False, margin=dict(t=45, b=20))
                st.plotly_chart(fig_z, width="stretch")

            s_probs = summary.get("scenario_probabilities", {})
            if s_probs:
                s_df = pd.DataFrame({"Scenario": list(s_probs.keys()), "Probability (%)": [v * 100.0 for v in s_probs.values()]})
                fig_s = px.bar(
                    s_df,
                    x="Probability (%)",
                    y="Scenario",
                    orientation="h",
                    color="Scenario",
                    range_x=[0, 100],
                    title="HCL Scenario Risk Classification",
                    template="plotly_white",
                    height=295,
                )
                fig_s.update_layout(showlegend=False, margin=dict(t=45, b=20))
                st.plotly_chart(fig_s, width="stretch")

    # ------------------------------------------------------------------
    # 4. 4-Card Structured Clinical Care Plan
    # ------------------------------------------------------------------
    st.markdown("### Personalized Clinical Decision-Support Care Plan")
    ins = assessment["insulin_guidance"]
    food = assessment["food_suggestions"]
    act = assessment["activity_suggestions"]
    chk = assessment["next_checks"]

    c_row1_a, c_row1_b = st.columns(2)
    with c_row1_a:
        ins_recs = "".join(f"<li>{r}</li>" for r in ins.get("recommendations", []))
        st.markdown(
            f"""
            <div class="care-card care-insulin">
                <div class="care-title">💉 When to Take Insulin &amp; Rate Guidance</div>
                <p><b>Basal Rate:</b> {ins['current_basal_rate_u_hr']:.2f} U/hr &nbsp;|&nbsp; <b>Active IOB:</b> {ins['iob_u']:.2f} U &nbsp;|&nbsp; <b>Recent Bolus:</b> {ins['recent_bolus_u']:.2f} U</p>
                <p><b>Timing:</b> {ins['when_to_take_insulin']}</p>
                <p><b>Stacking Safeguard:</b> {ins['stacking_warning']}</p>
                <ul>{ins_recs}</ul>
                <small style="color:#475569;">{ins['clinician_note']}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_row1_b:
        food_recs = "".join(f"<li>{r}</li>" for r in food.get("recommendations", []))
        meals_txt = ", ".join(food.get("meal_examples", []))
        caution_raw = food.get("avoid_or_caution", [])
        caution_txt = "; ".join(caution_raw) if isinstance(caution_raw, list) else str(caution_raw)
        st.markdown(
            f"""
            <div class="care-card care-food">
                <div class="care-title">🥗 Food &amp; Carbohydrate Intake Suggestions</div>
                <p><b>Priority Action:</b> {food['priority_action']} &nbsp;|&nbsp; <b>Target Carbs:</b> {food['recommended_carbs_g']}</p>
                <p><b>Suggested Options:</b> {meals_txt}</p>
                <p><b>Caution:</b> {caution_txt}</p>
                <ul>{food_recs}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_row2_a, c_row2_b = st.columns(2)
    with c_row2_a:
        act_recs = "".join(f"<li>{r}</li>" for r in act.get("recommendations", []))
        act_opts = ", ".join(act.get("recommended_activities", []))
        st.markdown(
            f"""
            <div class="care-card care-act">
                <div class="care-title">🏃 Activity &amp; Exercise Safety</div>
                <p><b>Safety Status:</b> {act['safety_status']}</p>
                <p><b>Guidance:</b> {act['guidance']}</p>
                <p><b>Recommended:</b> {act_opts}</p>
                <ul>{act_recs}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_row2_b:
        chk_recs = "".join(f"<li>{r}</li>" for r in chk.get("recommendations", []))
        lab_raw = chk.get("lab_schedule", [])
        lab_txt = "; ".join(lab_raw) if isinstance(lab_raw, list) else str(lab_raw)
        st.markdown(
            f"""
            <div class="care-card care-checks">
                <div class="care-title">🩸 Next Blood Test &amp; Monitoring Checks</div>
                <p><b>Next Glucose Check:</b> {chk['next_glucose_check_label']}</p>
                <p><b>Ketone Check:</b> {'Yes — Recommended Now' if chk['ketone_check_needed'] else 'Routine'} — {chk['ketone_guidance']}</p>
                <p><b>Lab Schedule:</b> {lab_txt}</p>
                <ul>{chk_recs}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(f"⚕️ {assessment['disclaimer']}")

    # ------------------------------------------------------------------
    # 5. Interactive AI Clinical Advisor Chatbot
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 🤖 AI Clinical Advisor Chatbot")
    q_prompts = [
        "What should I do now?",
        "When to take insulin?",
        "When should I go for treatment?",
        "What food should I eat?",
        "What activity is safe?",
        "When is my next blood test?",
    ]
    q_cols = st.columns(6)
    triggered_prompt: str | None = None
    for idx, q_text in enumerate(q_prompts):
        if q_cols[idx].button(q_text, key=f"quick_q_{idx}", width="stretch"):
            triggered_prompt = q_text

    user_chat_input = st.chat_input(
        "Ask about glucose rise/drop rate, insulin timing, food, exercise, or when to seek care..."
    )
    active_query = user_chat_input or triggered_prompt

    if active_query:
        st.session_state["patient_chat_history"].append({"role": "user", "content": active_query})
        ai_out = generate_chat_response(
            user_message=active_query,
            patient_summary=summary,
            assessment=assessment,
            chat_history=st.session_state["patient_chat_history"][:-1],
            gemini_api_key=gemini_api_key or None,
        )
        st.session_state["patient_chat_history"].append(
            {
                "role": "assistant",
                "content": ai_out["reply"],
                "mode": ai_out.get("mode", "clinical_rule_ai"),
            }
        )

    for msg in st.session_state["patient_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("mode"):
                st.caption(f"Engine: `{msg['mode']}`")


def main() -> None:
    inject_custom_css()

    try:
        df = get_unified_data()
    except Exception as exc:
        st.error(f"Could not load unified CGM dataset: {exc}")
        st.stop()

    summary_metrics = load_json_artifact("reports/summary_metrics.json")
    model_metrics = load_json_artifact("models/model_metrics.json")
    feature_importance_df = load_csv_artifact("models/feature_importance.csv")
    zone_model = load_joblib_artifact("models/glycemic_zone_model.pkl")
    scen_model = load_joblib_artifact("models/scenario_classifier.pkl")

    # Sidebar: Gemini API Key + Clinical Cohort Filters
    st.sidebar.header("🤖 AI Clinical Advisor Engine")
    gemini_api_key = st.sidebar.text_input(
        "Gemini API Key (Optional)",
        type="password",
        help="Optional Google Gemini API key for live multimodal Vision OCR & AI chat. Works 100% offline without a key.",
    )
    has_live_key = bool(gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip())
    if has_live_key:
        st.sidebar.markdown('<span class="mode-pill-live">✨ Live Gemini AI + Vision Active</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="mode-pill-local">🛡️ Built-in Clinical AI (Zero-Config)</span>', unsafe_allow_html=True)

    st.sidebar.divider()
    st.sidebar.header("Clinical Cohort Filters")
    cohorts = ["All"] + sorted(df["cohort"].dropna().unique().tolist())
    selected_cohort = st.sidebar.selectbox("Cohort", cohorts, index=0)

    filtered_df = df if selected_cohort == "All" else df[df["cohort"] == selected_cohort]

    subjects = sorted(filtered_df["subject_id"].dropna().unique().tolist())
    selected_subject = st.sidebar.selectbox("Subject Explorer Target", subjects, index=0)

    scenario_options = ["All", "normal", "unannounced_exercise", "delayed_bolus", "overbolus"]
    selected_scenario = st.sidebar.selectbox("Scenario Filter", scenario_options, index=0)

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Loaded Telemetry**: {len(df):,} rows  \n"
        f"**Subjects**: {df['subject_id'].nunique()} ({', '.join(sorted(df['cohort'].unique()))})  \n"
        f"**Filtered Rows**: {len(filtered_df):,}"
    )

    # Hero Banner
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🩺 Automated Insulin Delivery (AID) / Hybrid Closed-Loop Clinical AI Platform</div>
            <div class="hero-sub">
                Single-Patient Telemetry &amp; Image Intake · Personalized Care Plan &amp; AI Chatbot ·
                Dual-Cohort Clinical Analytics (AZT1D + HUPA-UCM) · Leak-Free ML (&gt;91% Unseen-Subject Accuracy)
            </div>
            <div class="pill-row">
                <span class="pill-badge">50 Real T1D Subjects · {len(df):,} 5-Min Intervals</span>
                <span class="pill-badge">24-Subject 4-Center HCL Stress Suite</span>
                <span class="pill-badge">Task 1 Zone Acc: 91.50% (RandomForest)</span>
                <span class="pill-badge">Task 2 Scenario Acc: 91.73% (XGBoost)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "🩺 Patient Upload, Care Plan & AI Assistant",
            "📊 Overview & Consensus Metrics",
            "⚡ Real-World Scenario Analysis",
            "🏥 Inpatient HCL Stress-Test Simulator",
            "🤖 ML Glycemic Predictor (>90% Acc)",
            "🔍 Subject Explorer",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Patient Upload, Care Plan & AI Assistant
    # ------------------------------------------------------------------
    with tabs[0]:
        render_patient_intake_and_ai_tab(gemini_api_key=gemini_api_key.strip())

    # ------------------------------------------------------------------
    # TAB 2: Overview & Clinical Consensus Metrics
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader(f"International Consensus CGM Metrics — Cohort: {selected_cohort}")
        overall_metrics = compute_glycemic_metrics(filtered_df["glucose_mgdl"])
        rate_stats = compute_excursion_and_rate_stats(filtered_df)
        render_kpi_row(overall_metrics, extra_rate_info=rate_stats)

        st.info(
            f"**Glucose Excursion & Rate Summary ({selected_cohort})**: "
            f"Mean Rise Rate **+{rate_stats.get('mean_inc_hr', 0):.1f} mg/dL/hr** (95th pct +{rate_stats.get('p95_inc_hr', 0):.0f} mg/dL/hr) · "
            f"Mean Drop Rate **-{rate_stats.get('mean_dec_hr', 0):.1f} mg/dL/hr** (95th pct -{rate_stats.get('p95_dec_hr', 0):.0f} mg/dL/hr) · "
            f"Excursion Intervals: **{rate_stats['hypo_lt70_n']:,}** <70 mg/dL (**{rate_stats['hypo_lt54_n']:,}** <54), "
            f"**{rate_stats['hyper_gt180_n']:,}** >180 mg/dL (**{rate_stats['hyper_gt250_n']:,}** >250)."
        )

        col_left, col_right = st.columns([1.05, 1.2])
        with col_left:
            st.markdown("#### Cohort Glycemic Distribution (TIR / TAR / TBR)")
            cohort_res = compute_cohort_summary(df, group_col="cohort")
            cohort_wide = cohort_res["summary_wide"]
            if not cohort_wide.empty:
                st.plotly_chart(
                    plot_tir_stacked_bars(cohort_wide, "cohort", title="Subject-Mean TIR / TAR / TBR by Cohort"),
                    width="stretch",
                )
                disp_cols = [
                    "cohort",
                    "n_subjects",
                    "mean_glucose_mean",
                    "cv_pct_mean",
                    "gmi_pct_mean",
                    "tir_70_180_pct_mean",
                    "tar_gt180_pct_mean",
                    "tbr_lt70_pct_mean",
                    "gri_mean",
                ]
                disp_cols = [c for c in disp_cols if c in cohort_wide.columns]
                st.dataframe(cohort_wide[disp_cols].round(2), width="stretch", hide_index=True)

        with col_right:
            st.markdown("#### Ambulatory Glucose Profile (AGP)")
            agp = compute_agp_profile(filtered_df)
            st.plotly_chart(
                plot_agp_figure(agp, title=f"24-Hour AGP Percentile Ribbon ({selected_cohort})"),
                width="stretch",
            )

    # ------------------------------------------------------------------
    # TAB 3: Real-World Scenario Analysis
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Real-World HCL Challenge Scenarios (AZT1D + HUPA-UCM)")
        if summary_metrics and "real_scenarios" in summary_metrics:
            rs = summary_metrics["real_scenarios"]
            scen_df = pd.DataFrame(rs.get("scenario_summary", []))
            if not scen_df.empty:
                scen_view = scen_df if selected_scenario == "All" else scen_df[scen_df["scenario"] == selected_scenario]

                c_a, c_b = st.columns([1.15, 1.1])
                with c_a:
                    st.plotly_chart(
                        plot_tir_stacked_bars(scen_df, "scenario", title="Extracted Real-World Episodes: TIR / TAR / TBR"),
                        width="stretch",
                    )
                with c_b:
                    st.markdown("#### Episode Summary Metrics")
                    cols = [
                        c
                        for c in [
                            "scenario",
                            "n_subjects",
                            "tir_70_180_pct_mean",
                            "tar_gt180_pct_mean",
                            "tbr_lt70_pct_mean",
                            "cv_pct_mean",
                            "gri_mean",
                        ]
                        if c in scen_view.columns
                    ]
                    st.dataframe(scen_view[cols].round(2), width="stretch", hide_index=True)

                    ep_counts = pd.DataFrame(rs.get("episode_counts", []))
                    if not ep_counts.empty:
                        st.markdown("#### Episode Counts by Cohort (2,114 Total)")
                        st.dataframe(ep_counts, width="stretch", hide_index=True)

            ex_comp = rs.get("exercise_mode_comparison", {})
            if ex_comp:
                st.markdown("#### AZT1D Announced `exercise` Mode vs. Unannounced Exercise")
                ex_rows = []
                for k, v in ex_comp.items():
                    if isinstance(v, dict):
                        ex_rows.append(
                            {
                                "Group": k,
                                "Readings": v.get("n_readings", 0),
                                "TIR 70–180 (%)": round(v.get("tir_70_180_pct", 0.0), 2),
                                "TAR >180 (%)": round(v.get("tar_gt180_pct", 0.0), 2),
                                "TBR <70 (%)": round(v.get("tbr_lt70_pct", 0.0), 2),
                                "TBR <54 (%)": round(v.get("tbr_lt54_pct", 0.0), 2),
                                "GRI": round(v.get("gri", 0.0), 2),
                            }
                        )
                if ex_rows:
                    st.dataframe(pd.DataFrame(ex_rows), width="stretch", hide_index=True)

            st.markdown("#### Non-Parametric Statistical Hypothesis Tests")
            omnibus_df = pd.DataFrame(rs.get("stats_omnibus", []))
            pairwise_df = pd.DataFrame(rs.get("stats_pairwise", []))
            s1, s2 = st.columns(2)
            with s1:
                if not omnibus_df.empty:
                    st.caption("Kruskal–Wallis / Friedman Omnibus Tests")
                    st.dataframe(omnibus_df, width="stretch", hide_index=True)
            with s2:
                if not pairwise_df.empty:
                    st.caption("Pairwise Mann–Whitney U / Wilcoxon (Holm-adjusted)")
                    st.dataframe(pairwise_df, width="stretch", hide_index=True)
        else:
            st.info("Run `python3 run_pipeline.py` to generate real-world scenario analytics in `reports/summary_metrics.json`.")

    # ------------------------------------------------------------------
    # TAB 4: Interactive Inpatient HCL Stress-Test Simulator
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Interactive Physiological Inpatient HCL Stress-Test Simulator")
        ctrl_col, viz_col = st.columns([1.0, 2.3])

        with ctrl_col:
            sim_scenario = st.selectbox(
                "Stress-Test Scenario",
                ["baseline", "unannounced_exercise", "delayed_bolus", "overbolus"],
                index=1,
            )
            exercise_intensity = st.slider("Exercise Intensity", 0.1, 1.0, 0.60, 0.05)
            bolus_delay_min = st.slider("Meal Bolus Delay (min)", 5, 120, 45, 5)
            overbolus_factor = st.slider("Overbolus Factor (×)", 1.0, 2.5, 1.6, 0.1)
            meal_carbs_g = st.slider("Nominal Meal Carbs (g)", 30, 120, 60, 5)
            duration_hours = st.slider("Simulation Horizon (hours)", 6.0, 48.0, 24.0, 6.0)
            sim_seed = st.number_input("Virtual Patient Seed", min_value=1, max_value=999, value=42, step=1)

        carb_scale = float(meal_carbs_g) / 60.0
        sim_df = run_hcl_scenario(
            scenario=sim_scenario,
            duration_hours=float(duration_hours),
            seed=int(sim_seed),
            exercise_intensity=float(exercise_intensity),
            bolus_delay_min=int(bolus_delay_min),
            overbolus_factor=float(overbolus_factor),
            carb_scale=carb_scale,
        )
        base_df = run_hcl_scenario(
            scenario="baseline",
            duration_hours=float(duration_hours),
            seed=int(sim_seed),
            carb_scale=carb_scale,
        )

        sim_metrics = compute_glycemic_metrics(sim_df["glucose_mgdl"])
        base_metrics = compute_glycemic_metrics(base_df["glucose_mgdl"])
        sim_rates = compute_excursion_and_rate_stats(sim_df)

        with viz_col:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "TIR (70–180)",
                f"{sim_metrics['tir_70_180_pct']:.1f}%",
                delta=f"{sim_metrics['tir_70_180_pct'] - base_metrics['tir_70_180_pct']:+.1f}% vs base",
            )
            m2.metric(
                "TAR (>180)",
                f"{sim_metrics['tar_gt180_pct']:.1f}%",
                delta=f"{sim_metrics['tar_gt180_pct'] - base_metrics['tar_gt180_pct']:+.1f}%",
                delta_color="inverse",
            )
            m3.metric(
                "TBR (<70)",
                f"{sim_metrics['tbr_lt70_pct']:.1f}%",
                delta=f"{sim_metrics['tbr_lt70_pct'] - base_metrics['tbr_lt70_pct']:+.1f}%",
                delta_color="inverse",
            )
            m4.metric("Max Rise / Drop", f"+{sim_rates['max_inc_hr']:.0f} / -{sim_rates['max_dec_hr']:.0f} mg/dL/hr")
            m5.metric("GRI", f"{sim_metrics['gri']:.1f}")

            fig = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.07,
                row_heights=[0.52, 0.25, 0.23],
                subplot_titles=(
                    f"Simulated CGM vs. Baseline ({sim_scenario})",
                    "Insulin-on-Board (IOB) & Carbs-on-Board (COB)",
                    "HCL Basal (U/hr), Bolus (U) & Meal Carbs (g)",
                ),
            )
            fig.add_hrect(y0=70, y1=180, fillcolor="rgba(16,185,129,0.09)", line_width=0, row=1, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color=PALETTE["tbr_sev"], row=1, col=1)
            fig.add_hline(y=180, line_dash="dash", line_color=PALETTE["tar_mild"], row=1, col=1)
            fig.add_trace(
                go.Scatter(x=base_df["timestamp"], y=base_df["glucose_mgdl"], name="Baseline CGM", line=dict(color="#94a3b8", dash="dot")),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=sim_df["timestamp"], y=sim_df["glucose_mgdl"], name=f"{sim_scenario} CGM", line=dict(color=PALETTE["primary"], width=2.5)),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=sim_df["timestamp"], y=sim_df["iob_u"], name="IOB (U)", line=dict(color=PALETTE["secondary"])),
                row=2,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=sim_df["timestamp"], y=sim_df["cob_g"], name="COB (g)", line=dict(color=PALETTE["tar_mild"])),
                row=2,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=sim_df["timestamp"], y=sim_df["basal_rate"], name="Basal (U/hr)", line=dict(color="#64748b")),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Bar(x=sim_df["timestamp"], y=sim_df["bolus_u"], name="Bolus (U)", marker_color="#6366f1"),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Bar(x=sim_df["timestamp"], y=sim_df["carbs_g"], name="Carbs (g)", marker_color=PALETTE["tar_mild"]),
                row=3,
                col=1,
            )
            fig.update_layout(template="plotly_white", height=620, margin=dict(t=50, b=30))
            st.plotly_chart(fig, width="stretch")

        with st.expander("🏥 Multicenter Center-by-Center Crossover Breakdown (24 Virtual Adults × 4 Centers)"):
            suite = get_cached_multicenter_suite()
            suite_df = suite["data"]
            center_rows = []
            for (center_id, scen), grp in suite_df.groupby(["center_id", "scenario"]):
                gm_c = compute_glycemic_metrics(grp["glucose_mgdl"])
                center_rows.append(
                    {
                        "Center": center_id,
                        "Scenario": scen,
                        "TIR 70–180 (%)": round(gm_c["tir_70_180_pct"], 2),
                        "TAR >180 (%)": round(gm_c["tar_gt180_pct"], 2),
                        "TBR <70 (%)": round(gm_c["tbr_lt70_pct"], 2),
                        "CV (%)": round(gm_c["cv_pct"], 2),
                        "GRI": round(gm_c["gri"], 2),
                    }
                )
            st.dataframe(pd.DataFrame(center_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 5: ML Glycemic Predictor (>90% Accuracy)
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Leak-Free ML Glycemic Zone & Scenario Risk Predictors")
        if model_metrics and "tasks" in model_metrics:
            t1 = model_metrics["tasks"]["glycemic_zone_t30"]
            t2 = model_metrics["tasks"]["scenario_classifier"]
            t1_best = t1["best_model"]
            t2_best = t2["best_model"]
            t1_m = t1["group_split"]["models"][t1_best]
            t2_m = t2["group_split"]["models"][t2_best]

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                render_gradient_card("Task 1 Best Model", t1_best, f"Test Acc {t1_m['accuracy']*100:.2f}% · AUC {t1_m['roc_auc_ovr']:.4f}", "kpi-emerald"),
                unsafe_allow_html=True,
            )
            k2.markdown(
                render_gradient_card("Task 1 5-Fold GroupKFold", f"{t1['group_kfold']['accuracy_mean']*100:.2f}%", f"±{t1['group_kfold']['accuracy_std']*100:.2f}% (0 Subject Overlap)", "kpi-cyan"),
                unsafe_allow_html=True,
            )
            k3.markdown(
                render_gradient_card("Task 2 Best Model", t2_best, f"Test Acc {t2_m['accuracy']*100:.2f}% · AUC {t2_m['roc_auc_ovr']:.4f}", "kpi-indigo"),
                unsafe_allow_html=True,
            )
            k4.markdown(
                render_gradient_card("Task 2 5-Fold GroupKFold", f"{t2['group_kfold']['accuracy_mean']*100:.2f}%", f"±{t2['group_kfold']['accuracy_std']*100:.2f}% (74 Total Subjects)", "kpi-teal"),
                unsafe_allow_html=True,
            )

            comp_rows = []
            for task_label, task_obj in [("30-min Glycemic Zone", t1), ("Scenario Risk Classifier", t2)]:
                for m_name, m_vals in task_obj["group_split"]["models"].items():
                    comp_rows.append(
                        {
                            "Task": task_label,
                            "Model": m_name,
                            "Test Accuracy (%)": round(m_vals["accuracy"] * 100.0, 2),
                            "Macro-F1": round(m_vals["macro_f1"], 4),
                            "Weighted-F1": round(m_vals["weighted_f1"], 4),
                            "ROC-AUC (OvR)": round(m_vals.get("roc_auc_ovr", 0.0), 4),
                        }
                    )
            st.markdown("#### Unseen-Subject Holdout Evaluation (`GroupShuffleSplit` by `subject_id`)")
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            cm_c1, cm_c2 = st.columns(2)
            for col_obj, task_title, task_obj, m_dict in [
                (cm_c1, f"Task 1 Confusion Matrix ({t1_best})", t1, t1_m),
                (cm_c2, f"Task 2 Confusion Matrix ({t2_best})", t2, t2_m),
            ]:
                with col_obj:
                    cm = np.array(m_dict["confusion_matrix"])
                    cls_names = task_obj["class_names"]
                    fig_cm = px.imshow(
                        cm,
                        x=cls_names,
                        y=cls_names,
                        text_auto=True,
                        color_continuous_scale="Teal",
                        labels=dict(x="Predicted", y="True", color="Count"),
                        title=task_title,
                    )
                    fig_cm.update_layout(height=390, margin=dict(t=50, b=30))
                    st.plotly_chart(fig_cm, width="stretch")
        else:
            st.info("Run `python3 run_pipeline.py` to train models and populate `models/model_metrics.json`.")

        if feature_importance_df is not None and not feature_importance_df.empty:
            st.markdown("#### Top Causal Feature Importances")
            fi_c1, fi_c2 = st.columns(2)
            for col_obj, task_key, title in [
                (fi_c1, "glycemic_zone_t30", "Task 1: 30-Min Glycemic Zone"),
                (fi_c2, "scenario_classifier", "Task 2: Scenario Risk Classifier"),
            ]:
                with col_obj:
                    sub_fi = (
                        feature_importance_df[feature_importance_df["task"] == task_key]
                        .sort_values("importance_norm", ascending=False)
                        .head(12)
                    )
                    fig_fi = px.bar(
                        sub_fi,
                        x="importance_norm",
                        y="feature",
                        orientation="h",
                        color="importance_norm",
                        color_continuous_scale="Viridis",
                        title=title,
                        template="plotly_white",
                    )
                    fig_fi.update_layout(
                        yaxis=dict(autorange="reversed"),
                        xaxis_title="Normalized Importance",
                        showlegend=False,
                        coloraxis_showscale=False,
                        height=380,
                    )
                    st.plotly_chart(fig_fi, width="stretch")

        st.divider()
        st.markdown("#### Interactive Live Risk Predictor (Saved `models/*.pkl` Inference)")
        if zone_model is not None and scen_model is not None:
            w1, w2, w3, w4 = st.columns(4)
            with w1:
                in_cgm = st.slider("Current CGM (mg/dL)", 45, 320, 118, 1)
                in_dg15 = st.slider("15-min Velocity dG/dt (mg/dL/min)", -4.0, 4.0, -1.2, 0.1)
                in_dg30 = st.slider("30-min Velocity dG/dt (mg/dL/min)", -4.0, 4.0, -0.8, 0.1)
            with w2:
                in_iob = st.slider("Active IOB (U)", 0.0, 12.0, 2.8, 0.1)
                in_cob = st.slider("Active COB (g)", 0.0, 100.0, 15.0, 1.0)
                in_basal = st.slider("Current Basal (U/hr)", 0.0, 3.0, 0.65, 0.05)
            with w3:
                in_bolus60 = st.slider("Bolus in Last 60m (U)", 0.0, 15.0, 3.2, 0.2)
                in_carbs60 = st.slider("Carbs in Last 60m (g)", 0.0, 120.0, 30.0, 5.0)
                in_ms_bolus = st.slider("Minutes Since Last Bolus", 0, 240, 35, 5)
            with w4:
                in_hr = st.slider("Heart Rate (bpm)", 50, 185, 132, 1)
                in_steps = st.slider("Steps in Last 30m", 0, 4500, 1800, 100)
                in_ms_carb = st.slider("Minutes Since Last Meal", 0, 240, 60, 5)
                in_ex_mode = st.checkbox("Pump Exercise Mode Active", value=False)

            X_live = build_manual_causal_vector(
                cgm_now=in_cgm,
                dg_dt_15m=in_dg15,
                dg_dt_30m=in_dg30,
                iob_u=in_iob,
                cob_g=in_cob,
                bolus_60m=in_bolus60,
                carbs_60m=in_carbs60,
                basal_rate=in_basal,
                heart_rate=in_hr,
                steps_30m=in_steps,
                hour_of_day=15.0,
                mins_since_bolus=in_ms_bolus,
                mins_since_carb=in_ms_carb,
                exercise_mode=in_ex_mode,
            )

            z_prob = zone_model.predict_proba(X_live)[0]
            z_pred = int(np.argmax(z_prob))
            s_prob = scen_model.predict_proba(X_live)[0]
            s_pred = int(np.argmax(s_prob))

            p1, p2 = st.columns(2)
            with p1:
                st.success(f"**Predicted 30-Min Glycemic Zone**: `{ZONE_LABELS[z_pred]}` ({z_prob[z_pred]*100:.1f}%)")
                z_df = pd.DataFrame({"Zone": [ZONE_LABELS[i] for i in range(len(z_prob))], "Probability (%)": z_prob * 100.0})
                st.plotly_chart(px.bar(z_df, x="Zone", y="Probability (%)", color="Zone", range_y=[0, 100], template="plotly_white", height=260), width="stretch")
            with p2:
                st.warning(f"**Predicted Scenario Risk**: `{SCENARIO_LABELS[s_pred]}` ({s_prob[s_pred]*100:.1f}%)")
                s_df = pd.DataFrame({"Scenario": [SCENARIO_LABELS[i] for i in range(len(s_prob))], "Probability (%)": s_prob * 100.0})
                st.plotly_chart(px.bar(s_df, x="Scenario", y="Probability (%)", color="Scenario", range_y=[0, 100], template="plotly_white", height=260), width="stretch")
        else:
            st.info("Saved `.pkl` models not found yet. Run `python3 run_pipeline.py` first.")

    # ------------------------------------------------------------------
    # TAB 6: Subject Explorer
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader(f"Subject Telemetry Trace — {selected_subject}")
        subj_df = filtered_df[filtered_df["subject_id"] == selected_subject].sort_values("timestamp")
        if subj_df.empty:
            st.warning("No telemetry rows found for selected subject.")
        else:
            subj_metrics = compute_glycemic_metrics(subj_df["glucose_mgdl"])
            subj_rates = compute_excursion_and_rate_stats(subj_df)
            render_kpi_row(subj_metrics, extra_rate_info=subj_rates)

            window_days = st.slider("Trace Window (Most Recent Days)", 1, 14, 5, 1)
            max_rows = min(len(subj_df), window_days * 288)
            view_df = subj_df.tail(max_rows).copy()
            view_df["dg_dt_hr"] = pd.to_numeric(view_df["glucose_mgdl"], errors="coerce").diff() * 12.0

            fig_subj = make_subplots(
                rows=4,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.42, 0.18, 0.22, 0.18],
                subplot_titles=(
                    "CGM Glucose (mg/dL)",
                    "Glucose Increase / Decrease Rate (mg/dL/hr)",
                    "Insulin (Basal U/hr & Bolus U) / Carbs (g)",
                    "Activity (Heart Rate / Steps)",
                ),
            )
            fig_subj.add_hrect(y0=70, y1=180, fillcolor="rgba(16,185,129,0.09)", line_width=0, row=1, col=1)
            fig_subj.add_hline(y=70, line_dash="dash", line_color=PALETTE["tbr_sev"], row=1, col=1)
            fig_subj.add_hline(y=180, line_dash="dash", line_color=PALETTE["tar_mild"], row=1, col=1)
            fig_subj.add_trace(
                go.Scatter(x=view_df["timestamp"], y=view_df["glucose_mgdl"], name="CGM", line=dict(color=PALETTE["primary"])),
                row=1,
                col=1,
            )
            fig_subj.add_trace(
                go.Bar(x=view_df["timestamp"], y=view_df["dg_dt_hr"].fillna(0.0), name="Rate (mg/dL/hr)", marker_color="#0ea5e9"),
                row=2,
                col=1,
            )
            fig_subj.add_trace(
                go.Scatter(x=view_df["timestamp"], y=view_df["basal_rate"], name="Basal (U/hr)", line=dict(color=PALETTE["secondary"])),
                row=3,
                col=1,
            )
            fig_subj.add_trace(
                go.Bar(x=view_df["timestamp"], y=view_df["bolus_u"], name="Bolus (U)", marker_color="#6366f1"),
                row=3,
                col=1,
            )
            fig_subj.add_trace(
                go.Bar(x=view_df["timestamp"], y=view_df["carbs_g"], name="Carbs (g)", marker_color=PALETTE["tar_mild"]),
                row=3,
                col=1,
            )
            if view_df["heart_rate"].notna().any():
                fig_subj.add_trace(
                    go.Scatter(x=view_df["timestamp"], y=view_df["heart_rate"], name="Heart Rate (bpm)", line=dict(color="#ef4444")),
                    row=4,
                    col=1,
                )
            if view_df["steps"].notna().any():
                fig_subj.add_trace(
                    go.Bar(x=view_df["timestamp"], y=view_df["steps"], name="Steps", marker_color="#10b981"),
                    row=4,
                    col=1,
                )
            fig_subj.update_layout(template="plotly_white", height=740, margin=dict(t=45, b=30))
            st.plotly_chart(fig_subj, width="stretch")


if __name__ == "__main__":
    main()
