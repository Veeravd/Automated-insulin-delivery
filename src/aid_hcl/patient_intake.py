"""Single-patient medical data intake, image OCR/Vision extraction, and ML inference.

Supports uploading a single patient's medical data in CSV, Excel (.xlsx/.xls),
JSON, TXT, or Image (.png/.jpg/.jpeg/.webp) formats, normalizing telemetry onto
a 5-minute grid, computing international consensus glycemic metrics and glucose
increase/decrease rates, running causal feature engineering + saved ML models
(`glycemic_zone_model.pkl` & `scenario_classifier.pkl`), and providing realistic
24-hour preset patient profiles plus manual telemetry editing.
"""

from __future__ import annotations

import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageStat

from aid_hcl.clinical_metrics import compute_glycemic_metrics
from aid_hcl.data_loader import UNIFIED_COLUMNS
from aid_hcl.features import CAUSAL_FEATURE_COLS, ZONE_LABELS, build_causal_features
from aid_hcl.scenarios import SCENARIO_LABELS

SUPPORTED_TABULAR_EXTENSIONS: tuple[str, ...] = (".csv", ".xlsx", ".xls", ".json", ".txt")
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = _PROJECT_ROOT / "models" if (_PROJECT_ROOT / "models").exists() else Path("models")

_MODEL_CACHE: dict[str, Any] = {}

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": (
        "timestamp",
        "time",
        "date",
        "datetime",
        "eventdatetime",
        "date_time",
        "datestring",
        "recorded_at",
        "ts",
    ),
    "glucose_mgdl": (
        "glucose_mgdl",
        "glucose",
        "cgm",
        "bg",
        "blood_glucose",
        "sugar",
        "sgv",
        "glucose_mg_dl",
        "glucose_value",
        "glucose_mmol",
        "cgm_glucose",
        "sensor_glucose",
        "readings_cgm_bgm",
        "bg_value",
        "reading",
    ),
    "basal_rate": (
        "basal_rate",
        "basal",
        "basal_u_hr",
        "basal_rate_u_hr",
        "scheduled_basal",
        "temp_basal",
        "basal_insulin",
    ),
    "bolus_u": (
        "bolus_u",
        "bolus",
        "insulin",
        "total_bolus",
        "totalbolusinsulindelivered",
        "meal_bolus",
        "bolus_insulin",
        "bolus_volume",
    ),
    "correction_u": (
        "correction_u",
        "correction",
        "correctiondelivered",
        "corr_u",
    ),
    "carbs_g": (
        "carbs_g",
        "carbs",
        "carb_input",
        "carb_g",
        "carbsize",
        "carbohydrates",
        "carb",
        "meal_carbs",
    ),
    "heart_rate": (
        "heart_rate",
        "hr",
        "pulse",
        "bpm",
        "heartrate",
    ),
    "steps": (
        "steps",
        "step_count",
        "step",
    ),
    "calories": (
        "calories",
        "kcal",
        "active_calories",
    ),
    "device_mode": (
        "device_mode",
        "devicemode",
        "mode",
    ),
    "hba1c_pct": (
        "hba1c_pct",
        "hba1c",
        "a1c",
        "a1c_pct",
    ),
}


def _coerce_bytes_and_name(
    file_input: bytes | bytearray | memoryview | io.IOBase | str | Path | Any,
    filename: str | None = None,
) -> tuple[bytes, str]:
    """Normalize bytes, file-like objects, or filesystem paths into (bytes, filename)."""
    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        return path.read_bytes(), filename or path.name
    if isinstance(file_input, (bytes, bytearray, memoryview)):
        return bytes(file_input), filename or "upload.csv"
    if hasattr(file_input, "read"):
        inferred_name = filename or getattr(file_input, "name", None) or "upload.csv"
        if hasattr(file_input, "seek"):
            try:
                file_input.seek(0)
            except Exception:
                pass
        data = file_input.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        return bytes(data), str(inferred_name)
    raise TypeError(f"Unsupported upload input type: {type(file_input)!r}")


def _clean_col_key(name: str) -> str:
    """Normalize a raw header string for flexible alias matching."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return cleaned


def _load_ml_models() -> tuple[Any | None, Any | None]:
    """Load and cache the trained glycemic zone and scenario classifier models."""
    if "zone" not in _MODEL_CACHE:
        zone_path = _MODELS_DIR / "glycemic_zone_model.pkl"
        _MODEL_CACHE["zone"] = joblib.load(zone_path) if zone_path.exists() else None
    if "scenario" not in _MODEL_CACHE:
        scen_path = _MODELS_DIR / "scenario_classifier.pkl"
        _MODEL_CACHE["scenario"] = joblib.load(scen_path) if scen_path.exists() else None
    return _MODEL_CACHE["zone"], _MODEL_CACHE["scenario"]


def classify_glucose_trend(dg_dt_hr: float) -> tuple[str, str]:
    """Map glucose rate of change (mg/dL/hr) to standard CGM arrow & trend label."""
    if not np.isfinite(dg_dt_hr):
        return "→", "Steady"
    if dg_dt_hr >= 180.0:
        return "↑↑", "Rising Rapidly"
    if dg_dt_hr >= 120.0:
        return "↑", "Rising"
    if dg_dt_hr >= 60.0:
        return "↗", "Rising Slowly"
    if dg_dt_hr <= -180.0:
        return "↓↓", "Falling Rapidly"
    if dg_dt_hr <= -120.0:
        return "↓", "Falling"
    if dg_dt_hr <= -60.0:
        return "↘", "Falling Slowly"
    return "→", "Steady"


def compute_glucose_rate_stats(df_5m: pd.DataFrame) -> dict[str, Any]:
    """Compute current and historical glucose increase/decrease rates from a 5-min sequence."""
    if df_5m.empty or "glucose_mgdl" not in df_5m.columns:
        return {
            "current_glucose_mgdl": float("nan"),
            "dg_dt_5m": 0.0,
            "dg_dt_15m": 0.0,
            "dg_dt_hr": 0.0,
            "max_increase_rate_hr": 0.0,
            "max_decrease_rate_hr": 0.0,
            "min_dg_dt_hr": 0.0,
            "trend_arrow": "→",
            "trend_label": "Steady",
            "projected_30m_glucose": float("nan"),
        }

    raw_g = pd.to_numeric(df_5m["glucose_mgdl"], errors="coerce")
    valid_g = raw_g.dropna()
    if valid_g.empty:
        return {
            "current_glucose_mgdl": float("nan"),
            "dg_dt_5m": 0.0,
            "dg_dt_15m": 0.0,
            "dg_dt_hr": 0.0,
            "max_increase_rate_hr": 0.0,
            "max_decrease_rate_hr": 0.0,
            "min_dg_dt_hr": 0.0,
            "trend_arrow": "→",
            "trend_label": "Steady",
            "projected_30m_glucose": float("nan"),
        }

    current_g = float(valid_g.iloc[-1])
    g_interp = raw_g.ffill(limit=3)
    diffs_5m_min = g_interp.diff() / 5.0
    valid_rates_hr = (diffs_5m_min * 60.0).dropna().to_numpy(dtype=np.float64)

    dg_dt_5m = float(diffs_5m_min.dropna().iloc[-1]) if not diffs_5m_min.dropna().empty else 0.0
    if len(g_interp.dropna()) >= 4:
        g_clean = g_interp.dropna()
        dg_dt_15m = float((g_clean.iloc[-1] - g_clean.iloc[-4]) / 15.0)
        dg_dt_hr = float(dg_dt_15m * 60.0)
    else:
        dg_dt_15m = dg_dt_5m
        dg_dt_hr = float(dg_dt_5m * 60.0)

    if valid_rates_hr.size > 0:
        max_inc_hr = float(max(0.0, np.nanmax(valid_rates_hr)))
        min_rate_hr = float(min(0.0, np.nanmin(valid_rates_hr)))
        max_dec_hr = float(max(0.0, -min_rate_hr))
    else:
        max_inc_hr = max(0.0, dg_dt_hr)
        min_rate_hr = min(0.0, dg_dt_hr)
        max_dec_hr = max(0.0, -min_rate_hr)

    trend_arrow, trend_label = classify_glucose_trend(dg_dt_hr)
    projected_30m = float(np.clip(current_g + (dg_dt_hr / 60.0) * 30.0, 20.0, 600.0))

    return {
        "current_glucose_mgdl": round(current_g, 1),
        "dg_dt_5m": round(dg_dt_5m, 3),
        "dg_dt_15m": round(dg_dt_15m, 3),
        "dg_dt_hr": round(dg_dt_hr, 1),
        "max_increase_rate_hr": round(max_inc_hr, 1),
        "max_decrease_rate_hr": round(max_dec_hr, 1),
        "min_dg_dt_hr": round(min_rate_hr, 1),
        "trend_arrow": trend_arrow,
        "trend_label": trend_label,
        "projected_30m_glucose": round(projected_30m, 1),
    }


def _predict_ml_from_features(feat_df: pd.DataFrame) -> dict[str, Any]:
    """Run saved zone and scenario classifiers on the latest causal feature row."""
    zone_model, scen_model = _load_ml_models()
    if feat_df.empty:
        return {
            "predicted_zone": "TIR (70-180)",
            "zone_probabilities": {v: 0.0 for v in ZONE_LABELS.values()},
            "predicted_scenario": "normal",
            "scenario_probabilities": {v: 0.0 for v in SCENARIO_LABELS.values()},
            "ml_confidence_pct": 0.0,
        }

    X_last = feat_df.iloc[[-1]][CAUSAL_FEATURE_COLS].copy()

    if zone_model is not None:
        z_probs_raw = zone_model.predict_proba(X_last)[0]
        z_classes = getattr(zone_model, "classes_", list(range(len(z_probs_raw))))
        zone_probs = {ZONE_LABELS[int(cls)]: round(float(prob), 4) for cls, prob in zip(z_classes, z_probs_raw)}
        for lbl in ZONE_LABELS.values():
            zone_probs.setdefault(lbl, 0.0)
        predicted_zone = max(zone_probs, key=lambda k: zone_probs[k])
    else:
        g_now = float(X_last["cgm_t0"].iloc[0]) if np.isfinite(X_last["cgm_t0"].iloc[0]) else 120.0
        predicted_zone = "TBR (<70)" if g_now < 70 else ("TAR (>180)" if g_now > 180 else "TIR (70-180)")
        zone_probs = {lbl: (1.0 if lbl == predicted_zone else 0.0) for lbl in ZONE_LABELS.values()}

    if scen_model is not None:
        s_probs_raw = scen_model.predict_proba(X_last)[0]
        s_classes = getattr(scen_model, "classes_", list(range(len(s_probs_raw))))
        scen_probs = {SCENARIO_LABELS[int(cls)]: round(float(prob), 4) for cls, prob in zip(s_classes, s_probs_raw)}
        for lbl in SCENARIO_LABELS.values():
            scen_probs.setdefault(lbl, 0.0)
        predicted_scenario = max(scen_probs, key=lambda k: scen_probs[k])
    else:
        predicted_scenario = "normal"
        scen_probs = {lbl: (1.0 if lbl == "normal" else 0.0) for lbl in SCENARIO_LABELS.values()}

    ml_conf = max(zone_probs.values(), default=0.0) * 100.0
    return {
        "predicted_zone": predicted_zone,
        "zone_probabilities": zone_probs,
        "predicted_scenario": predicted_scenario,
        "scenario_probabilities": scen_probs,
        "ml_confidence_pct": round(float(ml_conf), 1),
    }


def _summarize_aligned_dataframe(
    df_5m: pd.DataFrame,
    *,
    patient_id: str,
    source_type: str,
    filename: str,
    hba1c_pct: float | None = None,
    override_dg_dt_hr: float | None = None,
    image_extraction: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute metrics, rates, IOB/COB, and ML predictions for a 5-min patient frame."""
    work = df_5m.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").reset_index(drop=True)

    metrics = compute_glycemic_metrics(work["glucose_mgdl"])
    rate_stats = compute_glucose_rate_stats(work)

    if override_dg_dt_hr is not None and np.isfinite(override_dg_dt_hr):
        rate_stats["dg_dt_hr"] = round(float(override_dg_dt_hr), 1)
        rate_stats["dg_dt_5m"] = round(float(override_dg_dt_hr) / 60.0, 3)
        rate_stats["dg_dt_15m"] = round(float(override_dg_dt_hr) / 60.0, 3)
        rate_stats["max_increase_rate_hr"] = round(max(rate_stats["max_increase_rate_hr"], float(override_dg_dt_hr)), 1)
        rate_stats["max_decrease_rate_hr"] = round(max(rate_stats["max_decrease_rate_hr"], -float(override_dg_dt_hr)), 1)
        rate_stats["min_dg_dt_hr"] = round(min(rate_stats["min_dg_dt_hr"], float(override_dg_dt_hr)), 1)
        arrow, label = classify_glucose_trend(float(override_dg_dt_hr))
        rate_stats["trend_arrow"] = arrow
        rate_stats["trend_label"] = label
        if np.isfinite(rate_stats["current_glucose_mgdl"]):
            rate_stats["projected_30m_glucose"] = round(
                float(np.clip(rate_stats["current_glucose_mgdl"] + (float(override_dg_dt_hr) / 60.0) * 30.0, 20.0, 600.0)),
                1,
            )

    feat_df = build_causal_features(work)
    ml_preds = _predict_ml_from_features(feat_df)

    # Attach trace helpers for plotting
    work["dg_dt_hr"] = (feat_df["dg_dt_15m"].fillna(feat_df["dg_dt_5m"]).fillna(0.0) * 60.0).to_numpy(dtype=float)
    work["iob_u"] = feat_df["iob_u"].fillna(0.0).to_numpy(dtype=float)
    work["cob_g"] = feat_df["cob_g"].fillna(0.0).to_numpy(dtype=float)

    last_row = feat_df.iloc[-1] if not feat_df.empty else pd.Series(dtype=float)
    basal_cur = float(last_row.get("basal_rate_cur", 0.0)) if np.isfinite(last_row.get("basal_rate_cur", np.nan)) else 0.0
    iob_cur = float(last_row.get("iob_u", 0.0)) if np.isfinite(last_row.get("iob_u", np.nan)) else 0.0
    cob_cur = float(last_row.get("cob_g", 0.0)) if np.isfinite(last_row.get("cob_g", np.nan)) else 0.0
    recent_bolus_u = float(last_row.get("bolus_sum_180m", 0.0)) if np.isfinite(last_row.get("bolus_sum_180m", np.nan)) else 0.0
    recent_carbs_g = float(last_row.get("carb_sum_180m", 0.0)) if np.isfinite(last_row.get("carb_sum_180m", np.nan)) else 0.0

    bolus_series = pd.to_numeric(work["bolus_u"], errors="coerce").fillna(0.0)
    pos_bolus = bolus_series[bolus_series > 0]
    last_bolus_u = float(pos_bolus.iloc[-1]) if not pos_bolus.empty else 0.0

    carb_series = pd.to_numeric(work["carbs_g"], errors="coerce").fillna(0.0)
    pos_carbs = carb_series[carb_series > 0]
    last_carbs_g = float(pos_carbs.iloc[-1]) if not pos_carbs.empty else 0.0

    hr_series = pd.to_numeric(work["heart_rate"], errors="coerce").dropna()
    hr_cur = round(float(hr_series.iloc[-1]), 1) if not hr_series.empty else None

    if len(work) >= 2:
        duration_hours = float((work["timestamp"].iloc[-1] - work["timestamp"].iloc[0]).total_seconds() / 3600.0)
        duration_hours = max(duration_hours, 5.0 / 60.0)
    else:
        duration_hours = 5.0 / 60.0

    return {
        "patient_id": patient_id,
        "source_type": source_type,
        "filename": filename,
        "n_readings": int(metrics["n_readings"]),
        "duration_hours": round(duration_hours, 2),
        "current_glucose_mgdl": rate_stats["current_glucose_mgdl"],
        "dg_dt_5m": rate_stats["dg_dt_5m"],
        "dg_dt_15m": rate_stats["dg_dt_15m"],
        "dg_dt_hr": rate_stats["dg_dt_hr"],
        "max_increase_rate_hr": rate_stats["max_increase_rate_hr"],
        "max_decrease_rate_hr": rate_stats["max_decrease_rate_hr"],
        "min_dg_dt_hr": rate_stats["min_dg_dt_hr"],
        "trend_arrow": rate_stats["trend_arrow"],
        "trend_label": rate_stats["trend_label"],
        "projected_30m_glucose": rate_stats["projected_30m_glucose"],
        "basal_rate_u_hr": round(basal_cur, 3),
        "basal_rate": round(basal_cur, 3),
        "recent_bolus_u": round(recent_bolus_u, 2),
        "last_bolus_u": round(last_bolus_u, 2),
        "recent_carbs_g": round(recent_carbs_g, 1),
        "last_carbs_g": round(last_carbs_g, 1),
        "iob_u": round(iob_cur, 2),
        "cob_g": round(cob_cur, 1),
        "heart_rate": hr_cur,
        "hba1c_pct": round(float(hba1c_pct), 2) if hba1c_pct is not None and np.isfinite(hba1c_pct) else None,
        "glycemic_metrics": metrics,
        "predicted_zone": ml_preds["predicted_zone"],
        "zone_probabilities": ml_preds["zone_probabilities"],
        "predicted_scenario": ml_preds["predicted_scenario"],
        "scenario_probabilities": ml_preds["scenario_probabilities"],
        "ml_confidence_pct": ml_preds["ml_confidence_pct"],
        "timeseries": work,
        "image_extraction": image_extraction,
        "notes": notes or [],
    }


def _normalize_dataframe(raw_df: pd.DataFrame, patient_id: str = "UPLOADED_PATIENT") -> tuple[pd.DataFrame, float | None, list[str]]:
    """Normalize arbitrary patient columns onto a continuous 5-minute UNIFIED_COLUMNS grid."""
    if raw_df.empty:
        raise ValueError("Uploaded file contains no rows.")

    notes: list[str] = []
    df = raw_df.copy()
    raw_cols = list(df.columns)
    cleaned_map: dict[str, str] = {}
    glucose_is_mmol = False

    for orig_col in raw_cols:
        ckey = _clean_col_key(str(orig_col))
        for canonical, aliases in _COLUMN_ALIASES.items():
            if canonical in cleaned_map.values():
                continue
            if ckey in aliases or any(ckey.startswith(a + "_") or ckey.endswith("_" + a) for a in aliases if len(a) >= 4):
                cleaned_map[orig_col] = canonical
                if canonical == "glucose_mgdl" and "mmol" in ckey:
                    glucose_is_mmol = True
                break

    df = df.rename(columns=cleaned_map)

    if "glucose_mgdl" not in df.columns:
        # Fallback: pick first numeric column with plausible glucose values
        for col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if not vals.empty and vals.median() >= 25.0 and vals.median() <= 500.0:
                df = df.rename(columns={col: "glucose_mgdl"})
                notes.append(f"Inferred glucose column from '{col}'.")
                break

    if "glucose_mgdl" not in df.columns:
        raise ValueError(
            "Could not locate a glucose/CGM column. Expected one of: glucose, cgm, bg, blood_glucose, sugar, glucose_mgdl."
        )

    glucose = pd.to_numeric(df["glucose_mgdl"], errors="coerce")
    if glucose_is_mmol or (glucose.dropna().median() < 35.0 and "unit" in {_clean_col_key(c) for c in df.columns}):
        glucose = glucose * 18.0182
        notes.append("Converted glucose readings from mmol/L to mg/dL.")
    glucose = glucose.where((glucose >= 20.0) & (glucose <= 600.0))

    hba1c_pct: float | None = None
    if "hba1c_pct" in df.columns:
        hba1c_vals = pd.to_numeric(df["hba1c_pct"], errors="coerce").dropna()
        if not hba1c_vals.empty:
            hba1c_pct = float(hba1c_vals.iloc[-1])

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        valid_ts = ts.notna()
        if valid_ts.any():
            df = df.loc[valid_ts].copy()
            glucose = glucose.loc[valid_ts]
            ts = ts.loc[valid_ts].dt.round("5min")
        else:
            ts = pd.date_range(end=pd.Timestamp.now().floor("5min"), periods=len(df), freq="5min")
            notes.append("Unparseable timestamps replaced with 5-minute sequential grid.")
    else:
        ts = pd.date_range(end=pd.Timestamp.now().floor("5min"), periods=len(df), freq="5min")
        notes.append("No timestamp column found; assigned sequential 5-minute intervals.")

    def _num_col(col_name: str, default_val: float) -> pd.Series:
        raw_s = df[col_name] if col_name in df.columns else pd.Series(default_val, index=df.index)
        return pd.to_numeric(raw_s, errors="coerce")

    basal_raw = _num_col("basal_rate", 0.9)
    # Handle mU/hr encodings
    basal_vals = np.where(basal_raw > 20.0, basal_raw / 1000.0, basal_raw)
    dev_series = df["device_mode"] if "device_mode" in df.columns else pd.Series("normal", index=df.index)

    work = pd.DataFrame(
        {
            "timestamp": ts,
            "glucose_mgdl": glucose.to_numpy(dtype=np.float64),
            "basal_rate": pd.Series(basal_vals, index=df.index, dtype=np.float64),
            "bolus_u": _num_col("bolus_u", 0.0).fillna(0.0).clip(lower=0.0),
            "correction_u": _num_col("correction_u", 0.0).fillna(0.0).clip(lower=0.0),
            "carbs_g": _num_col("carbs_g", 0.0).fillna(0.0).clip(lower=0.0),
            "heart_rate": _num_col("heart_rate", np.nan),
            "steps": _num_col("steps", np.nan),
            "calories": _num_col("calories", np.nan),
            "device_mode": dev_series.fillna("normal").astype(str).str.lower(),
            "bolus_type": "",
        }
    )

    binned = work.groupby("timestamp", sort=True).agg(
        glucose_mgdl=("glucose_mgdl", "mean"),
        basal_rate=("basal_rate", "mean"),
        bolus_u=("bolus_u", "sum"),
        correction_u=("correction_u", "sum"),
        carbs_g=("carbs_g", "sum"),
        heart_rate=("heart_rate", "mean"),
        steps=("steps", lambda s: s.sum(min_count=1)),
        calories=("calories", lambda s: s.sum(min_count=1)),
        device_mode=("device_mode", "first"),
        bolus_type=("bolus_type", "first"),
    )

    grid = pd.date_range(binned.index.min(), binned.index.max(), freq="5min")
    aligned = binned.reindex(grid)
    aligned.index.name = "timestamp"
    aligned = aligned.reset_index()

    aligned["cohort"] = "Patient_Upload"
    aligned["subject_id"] = patient_id
    aligned["basal_rate"] = aligned["basal_rate"].ffill(limit=12).bfill(limit=12).fillna(0.9)
    for col in ("bolus_u", "correction_u", "carbs_g"):
        aligned[col] = aligned[col].fillna(0.0)
    aligned["device_mode"] = aligned["device_mode"].fillna("normal")
    aligned["bolus_type"] = aligned["bolus_type"].fillna("")

    return aligned[UNIFIED_COLUMNS], hba1c_pct, notes


def _parse_key_value_text(text: str) -> dict[str, float | None]:
    """Extract numeric telemetry fields from free-form TXT or OCR text."""
    patterns = {
        "current_glucose_mgdl": r"(?:glucose|cgm|blood\s*sugar|bg|sugar)\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:mg/dl)?",
        "dg_dt_hr": r"(?:dg/dt|rate\s*of\s*change|trend\s*rate|slope)\s*[:=\-]?\s*([+\-]?\d{1,3}(?:\.\d+)?)",
        "basal_rate_u_hr": r"(?:basal(?:\s*rate)?)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)\s*(?:u/hr|u/h)?",
        "bolus_u": r"(?:bolus|insulin\s*dose)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)\s*(?:u|units?)?",
        "carbs_g": r"(?:carbs?|carbohydrates?)\s*[:=\-]?\s*(\d{1,3}(?:\.\d+)?)\s*(?:g|grams?)?",
        "hba1c_pct": r"(?:hba1c|a1c)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)\s*%?",
        "heart_rate": r"(?:heart\s*rate|hr|pulse)\s*[:=\-]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:bpm)?",
    }
    extracted: dict[str, float | None] = {}
    low = text.lower()
    for key, pat in patterns.items():
        m = re.search(pat, low, flags=re.IGNORECASE)
        if m:
            try:
                extracted[key] = float(m.group(1))
            except ValueError:
                extracted[key] = None
        else:
            extracted[key] = None
    return extracted


def _run_offline_ocr(raw_bytes: bytes, ext: str) -> tuple[str, str]:
    """Attempt fast offline OCR via tesseract CLI or macOS Vision (swift) if available."""
    tesseract_bin = shutil.which("tesseract")
    if tesseract_bin:
        try:
            with tempfile.NamedTemporaryFile(suffix=ext or ".png") as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                res = subprocess.run(
                    [tesseract_bin, tmp.name, "stdout", "--psm", "6"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                txt = (res.stdout or "").strip()
                if res.returncode == 0 and txt:
                    return txt, "tesseract_ocr"
        except Exception:
            pass

    if sys.platform == "darwin" and shutil.which("swift"):
        swift_code = (
            "import Foundation\n"
            "import Vision\n"
            "import AppKit\n"
            "let path = CommandLine.arguments[1]\n"
            "let url = URL(fileURLWithPath: path)\n"
            "if let nsImg = NSImage(contentsOf: url),\n"
            "   let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) {\n"
            "    let req = VNRecognizeTextRequest()\n"
            "    req.recognitionLevel = .fast\n"
            "    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])\n"
            "    try? handler.perform([req])\n"
            "    for obs in req.results ?? [] {\n"
            "        if let top = obs.topCandidates(1).first { print(top.string) }\n"
            "    }\n"
            "}\n"
        )
        try:
            with tempfile.NamedTemporaryFile(suffix=ext or ".png") as tmp:
                tmp.write(raw_bytes)
                tmp.flush()
                res = subprocess.run(
                    ["swift", "-e", swift_code, tmp.name],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    check=False,
                )
                txt = (res.stdout or "").strip()
                if res.returncode == 0 and txt:
                    return txt, "macos_vision_ocr"
        except Exception:
            pass

    return "", "manual_review_ready"


def parse_medical_image(
    image_bytes: bytes | bytearray | memoryview | io.IOBase | str | Path,
    filename: str = "upload.png",
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Validate and extract patient telemetry from a CGM screenshot, glucometer, or lab image.

    Uses ``google.genai`` (``from google import genai``, ``types.Part.from_bytes``)
    when ``gemini_api_key`` or ``GEMINI_API_KEY`` is configured. Otherwise attempts fast
    local OCR or returns clean image diagnostics plus an editable baseline template with
    ``extraction_mode="manual_review_ready"``.
    """
    raw_bytes, resolved_name = _coerce_bytes_and_name(image_bytes, filename=filename)
    ext = Path(resolved_name).suffix.lower() or ".png"

    # Validate image integrity with PIL
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = img.format or ext.lstrip(".").upper()
            width, height = img.size
            mode = img.mode
            gray = img.convert("L")
            mean_brightness = float(ImageStat.Stat(gray).mean[0])
    except Exception as exc:
        raise ValueError(f"Invalid medical image '{resolved_name}': {exc}") from exc

    diagnostics = {
        "width": int(width),
        "height": int(height),
        "format": str(img_format),
        "mode": str(mode),
        "mean_brightness": round(mean_brightness, 1),
        "file_size_bytes": int(len(raw_bytes)),
    }

    # Baseline template defaults for clean manual review fallback
    template: dict[str, Any] = {
        "current_glucose_mgdl": 135.0,
        "dg_dt_hr": 0.0,
        "basal_rate_u_hr": 0.9,
        "bolus_u": 0.0,
        "carbs_g": 0.0,
        "hba1c_pct": 7.0,
        "heart_rate": 74.0,
        "notes": [],
        "extracted_text": "",
        "extraction_mode": "manual_review_ready",
        "filename": resolved_name,
        "image_diagnostics": diagnostics,
    }

    api_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if api_key:
        mime_type = mimetypes.guess_type(resolved_name)[0] or f"image/{img_format.lower()}"
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = (
                "Extract diabetes/CGM/lab telemetry from this medical image. "
                "Return ONLY valid JSON with keys: "
                "current_glucose_mgdl (number or null), dg_dt_hr (number in mg/dL/hr or null), "
                "basal_rate_u_hr (number or null), bolus_u (number or null), carbs_g (number or null), "
                "hba1c_pct (number or null), heart_rate (number or null), "
                "notes (short string summary), extracted_text (raw visible text)."
            )
            response = client.models.generate_content(
                model="gemini-4-hydrogen",
                contents=[
                    types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            raw_json = (response.text or "").strip()
            parsed = json.loads(raw_json) if raw_json else {}
            if isinstance(parsed, dict):
                for num_key in (
                    "current_glucose_mgdl",
                    "dg_dt_hr",
                    "basal_rate_u_hr",
                    "bolus_u",
                    "carbs_g",
                    "hba1c_pct",
                    "heart_rate",
                ):
                    val = parsed.get(num_key)
                    if val is not None:
                        try:
                            template[num_key] = float(val)
                        except (TypeError, ValueError):
                            pass
                if parsed.get("extracted_text"):
                    template["extracted_text"] = str(parsed["extracted_text"])
                note_text = str(parsed.get("notes") or "Extracted via Gemini Vision AI.")
                template["notes"] = [note_text]
                template["extraction_mode"] = "gemini_vision"
                return template
        except Exception as exc:
            template["notes"].append(f"Gemini Vision unavailable ({exc}); fell back to offline inspection.")

    ocr_text, ocr_mode = _run_offline_ocr(raw_bytes, ext)
    if ocr_text:
        parsed_vals = _parse_key_value_text(ocr_text)
        found_any = False
        for k, v in parsed_vals.items():
            if v is not None:
                template[k] = float(v)
                found_any = True
        template["extracted_text"] = ocr_text
        if found_any:
            template["extraction_mode"] = ocr_mode
            template["notes"].append(f"Extracted telemetry fields via {ocr_mode}. Review values before confirming.")
            return template

    template["extraction_mode"] = "manual_review_ready"
    template["notes"].append(
        "Image validated offline; no API key or OCR numbers detected. "
        "Review or enter extracted readings in the Editable Patient Telemetry panel."
    )
    return template


def build_manual_patient_summary(
    current_glucose_mgdl: float = 140.0,
    dg_dt_hr: float = 0.0,
    basal_rate_u_hr: float = 0.9,
    bolus_u: float = 0.0,
    carbs_g: float = 0.0,
    hba1c_pct: float | None = None,
    heart_rate: float | None = 75.0,
    steps_last_hour: float = 0.0,
    device_mode: str = "normal",
    patient_id: str = "MANUAL_PATIENT",
    source_type: str = "manual",
    filename: str = "manual_entry",
    image_extraction: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Build a complete patient summary + causal ML predictions from single-point/manual values."""
    g_now = float(np.clip(current_glucose_mgdl, 20.0, 600.0))
    rate_hr = float(np.clip(dg_dt_hr, -300.0, 300.0))
    basal = float(max(0.0, basal_rate_u_hr))
    bolus = float(max(0.0, bolus_u))
    carbs = float(max(0.0, carbs_g))

    # Synthesize a trailing 2-hour (25 x 5-min) trajectory ending at g_now with slope rate_hr
    n_steps = 25
    end_ts = pd.Timestamp.now().floor("5min")
    ts = pd.date_range(end=end_ts, periods=n_steps, freq="5min")
    mins_before_end = np.arange(n_steps - 1, -1, -1, dtype=np.float64) * 5.0
    # Ramp slope smoothly over trailing 60 min so 2h mean remains realistic
    effective_mins = np.minimum(mins_before_end, 60.0)
    glucose_trace = np.clip(g_now - (rate_hr / 60.0) * effective_mins, 35.0, 500.0)
    glucose_trace[-1] = g_now

    bolus_arr = np.zeros(n_steps, dtype=np.float64)
    carbs_arr = np.zeros(n_steps, dtype=np.float64)
    if bolus > 0.0:
        bolus_arr[-4] = bolus  # 15 min ago so IOB is active
    if carbs > 0.0:
        carbs_arr[-4] = carbs  # 15 min ago so COB is active

    steps_arr = np.full(n_steps, max(0.0, float(steps_last_hour)) / 12.0, dtype=np.float64)
    hr_arr = (
        np.full(n_steps, float(heart_rate), dtype=np.float64)
        if heart_rate is not None and np.isfinite(heart_rate)
        else np.full(n_steps, np.nan, dtype=np.float64)
    )

    df_5m = pd.DataFrame(
        {
            "cohort": "Patient_Manual",
            "subject_id": patient_id,
            "timestamp": ts,
            "glucose_mgdl": glucose_trace,
            "basal_rate": np.full(n_steps, basal, dtype=np.float64),
            "bolus_u": bolus_arr,
            "correction_u": np.zeros(n_steps, dtype=np.float64),
            "carbs_g": carbs_arr,
            "heart_rate": hr_arr,
            "steps": steps_arr,
            "calories": np.full(n_steps, np.nan, dtype=np.float64),
            "device_mode": str(device_mode).lower(),
            "bolus_type": "",
        }
    )

    return _summarize_aligned_dataframe(
        df_5m,
        patient_id=patient_id,
        source_type=source_type,
        filename=filename,
        hba1c_pct=hba1c_pct,
        override_dg_dt_hr=rate_hr,
        image_extraction=image_extraction,
        notes=notes,
    )


def _parse_json_bytes(raw_bytes: bytes) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """Parse JSON bytes into either a DataFrame or a single-record dict."""
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded JSON file is empty.")
    payload = json.loads(text)

    if isinstance(payload, list):
        return pd.DataFrame(payload), None
    if isinstance(payload, dict):
        for list_key in ("records", "data", "readings", "cgm", "entries", "timeseries"):
            if isinstance(payload.get(list_key), list):
                return pd.DataFrame(payload[list_key]), payload
        # Single-point JSON telemetry object
        return None, payload
    raise ValueError("JSON root must be a list of readings or an object.")


def _parse_txt_bytes(raw_bytes: bytes) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """Parse TXT bytes as either delimited tabular text or key-value telemetry text."""
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded TXT file is empty.")

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and any(sep in lines[0] for sep in (",", "\t", ";", "|")):
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            if len(df.columns) >= 2:
                return df, None
        except Exception:
            pass

    # Fallback: key-value free text (lab / glucometer note)
    parsed = _parse_key_value_text(text)
    if any(v is not None for v in parsed.values()):
        return None, parsed

    # Last fallback: single column of glucose numbers
    nums = []
    for ln in lines:
        try:
            nums.append(float(ln.strip()))
        except ValueError:
            pass
    if nums:
        return pd.DataFrame({"glucose_mgdl": nums}), None

    raise ValueError("Could not parse TXT content as tabular CGM data or key-value telemetry.")


def parse_patient_upload(
    file_bytes: bytes | bytearray | memoryview | io.IOBase | str | Path,
    filename: str = "patient.csv",
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Parse a single person's uploaded medical data (CSV, XLSX, XLS, JSON, TXT, or Image).

    Normalizes columns, aligns readings to a 5-minute grid, computes consensus
    glycemic metrics, increase/decrease rates, IOB/COB, and runs causal ML models.
    """
    raw_bytes, resolved_name = _coerce_bytes_and_name(file_bytes, filename=filename)
    ext = Path(resolved_name).suffix.lower()

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        extracted = parse_medical_image(raw_bytes, filename=resolved_name, gemini_api_key=gemini_api_key)
        return build_manual_patient_summary(
            current_glucose_mgdl=float(extracted.get("current_glucose_mgdl") or 135.0),
            dg_dt_hr=float(extracted.get("dg_dt_hr") or 0.0),
            basal_rate_u_hr=float(extracted.get("basal_rate_u_hr") or 0.9),
            bolus_u=float(extracted.get("bolus_u") or 0.0),
            carbs_g=float(extracted.get("carbs_g") or 0.0),
            hba1c_pct=extracted.get("hba1c_pct"),
            heart_rate=extracted.get("heart_rate"),
            patient_id="IMAGE_PATIENT",
            source_type="image",
            filename=resolved_name,
            image_extraction=extracted,
            notes=list(extracted.get("notes") or []),
        )

    if ext == ".csv":
        df_raw = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", encoding="utf-8-sig")
        aligned, hba1c_pct, notes = _normalize_dataframe(df_raw)
        return _summarize_aligned_dataframe(
            aligned,
            patient_id="UPLOADED_PATIENT",
            source_type="tabular",
            filename=resolved_name,
            hba1c_pct=hba1c_pct,
            notes=notes,
        )

    if ext in (".xlsx", ".xls"):
        engine = "openpyxl" if ext == ".xlsx" else None
        df_raw = pd.read_excel(io.BytesIO(raw_bytes), engine=engine)
        aligned, hba1c_pct, notes = _normalize_dataframe(df_raw)
        return _summarize_aligned_dataframe(
            aligned,
            patient_id="UPLOADED_PATIENT",
            source_type="tabular",
            filename=resolved_name,
            hba1c_pct=hba1c_pct,
            notes=notes,
        )

    if ext == ".json":
        df_raw, single_obj = _parse_json_bytes(raw_bytes)
        if df_raw is not None and not df_raw.empty:
            aligned, hba1c_pct, notes = _normalize_dataframe(df_raw)
            if hba1c_pct is None and isinstance(single_obj, dict) and single_obj.get("hba1c_pct") is not None:
                hba1c_pct = float(single_obj["hba1c_pct"])
            return _summarize_aligned_dataframe(
                aligned,
                patient_id=str((single_obj or {}).get("patient_id") or "UPLOADED_PATIENT"),
                source_type="json",
                filename=resolved_name,
                hba1c_pct=hba1c_pct,
                notes=notes,
            )
        if single_obj is not None:
            g_val = None
            for k in ("current_glucose_mgdl", "glucose_mgdl", "glucose", "cgm", "bg", "blood_glucose", "sugar"):
                if single_obj.get(k) is not None:
                    g_val = float(single_obj[k])
                    break
            if g_val is None:
                raise ValueError("JSON object does not contain a recognized glucose reading.")
            return build_manual_patient_summary(
                current_glucose_mgdl=g_val,
                dg_dt_hr=float(single_obj.get("dg_dt_hr") or 0.0),
                basal_rate_u_hr=float(single_obj.get("basal_rate_u_hr") or single_obj.get("basal_rate") or single_obj.get("basal") or 0.9),
                bolus_u=float(single_obj.get("bolus_u") or single_obj.get("bolus") or 0.0),
                carbs_g=float(single_obj.get("carbs_g") or single_obj.get("carbs") or 0.0),
                hba1c_pct=float(single_obj["hba1c_pct"]) if single_obj.get("hba1c_pct") is not None else None,
                heart_rate=float(single_obj["heart_rate"]) if single_obj.get("heart_rate") is not None else 75.0,
                patient_id=str(single_obj.get("patient_id") or "UPLOADED_PATIENT"),
                source_type="json",
                filename=resolved_name,
                notes=["Parsed single-point JSON patient record."],
            )

    if ext == ".txt":
        df_raw, kv_obj = _parse_txt_bytes(raw_bytes)
        if df_raw is not None:
            aligned, hba1c_pct, notes = _normalize_dataframe(df_raw)
            return _summarize_aligned_dataframe(
                aligned,
                patient_id="UPLOADED_PATIENT",
                source_type="text",
                filename=resolved_name,
                hba1c_pct=hba1c_pct,
                notes=notes,
            )
        if kv_obj is not None:
            return build_manual_patient_summary(
                current_glucose_mgdl=float(kv_obj.get("current_glucose_mgdl") or 135.0),
                dg_dt_hr=float(kv_obj.get("dg_dt_hr") or 0.0),
                basal_rate_u_hr=float(kv_obj.get("basal_rate_u_hr") or 0.9),
                bolus_u=float(kv_obj.get("bolus_u") or 0.0),
                carbs_g=float(kv_obj.get("carbs_g") or 0.0),
                hba1c_pct=kv_obj.get("hba1c_pct"),
                heart_rate=kv_obj.get("heart_rate"),
                patient_id="UPLOADED_PATIENT",
                source_type="text",
                filename=resolved_name,
                notes=["Parsed structured telemetry from TXT note."],
            )

    raise ValueError(
        f"Unsupported file format '{ext}'. Supported formats: "
        f"{', '.join(SUPPORTED_TABULAR_EXTENSIONS + SUPPORTED_IMAGE_EXTENSIONS)}."
    )


def get_sample_patient_profiles() -> dict[str, dict[str, Any]]:
    """Return 3 realistic 24-hour demo patient telemetry presets with ML predictions."""
    n_steps = 288  # 24h at 5-min resolution
    end_ts = pd.Timestamp("2026-01-15 18:00:00")
    ts = pd.date_range(end=end_ts, periods=n_steps, freq="5min")
    t_hrs = np.arange(n_steps, dtype=np.float64) * (5.0 / 60.0)

    profiles: dict[str, dict[str, Any]] = {}

    # 1. Post-Meal Hyperglycemia (Delayed Bolus)
    rng1 = np.random.default_rng(101)
    g1 = 132.0 + 18.0 * np.sin(2.0 * np.pi * (t_hrs - 6.0) / 24.0) + rng1.normal(0.0, 3.0, n_steps)
    basal1 = np.full(n_steps, 1.05, dtype=np.float64)
    bolus1 = np.zeros(n_steps, dtype=np.float64)
    carbs1 = np.zeros(n_steps, dtype=np.float64)
    hr1 = 74.0 + 5.0 * np.sin(2.0 * np.pi * t_hrs / 24.0) + rng1.normal(0.0, 2.0, n_steps)
    steps1 = np.where((t_hrs >= 8.0) & (t_hrs <= 19.0), 35.0, 4.0)

    # Breakfast (08:00, step 168) well-bolused; Dinner (17:15, step 279) unbolused 65g carbs -> delayed_bolus spike
    carbs1[168] = 45.0
    bolus1[166] = 4.5
    for k in range(1, 24):
        if 168 + k < n_steps:
            g1[168 + k] += 36.0 * np.exp(-((k - 8.0) ** 2) / 28.0)

    meal_idx = n_steps - 9  # 45 min prior to end
    carbs1[meal_idx] = 65.0
    # Unbolused/delayed bolus rise up to ~232 mg/dL, rising ~84 mg/dL/hr at end
    rise_offsets = np.array([0.0, 4.0, 11.0, 21.0, 33.0, 47.0, 62.0, 77.0, 91.0])
    g1[meal_idx:] = 141.0 + rise_offsets
    basal1[meal_idx + 4 :] = 1.65

    df1 = pd.DataFrame(
        {
            "cohort": "Demo_Preset",
            "subject_id": "DEMO_DELAYED_BOLUS",
            "timestamp": ts,
            "glucose_mgdl": np.clip(g1, 45.0, 400.0),
            "basal_rate": basal1,
            "bolus_u": bolus1,
            "correction_u": np.zeros(n_steps),
            "carbs_g": carbs1,
            "heart_rate": hr1,
            "steps": steps1,
            "calories": np.full(n_steps, np.nan),
            "device_mode": "normal",
            "bolus_type": "",
        }
    )
    profiles["Post-Meal Hyperglycemia (Delayed Bolus)"] = _summarize_aligned_dataframe(
        df1,
        patient_id="Post-Meal Hyperglycemia (Delayed Bolus)",
        source_type="preset",
        filename="preset_delayed_bolus.csv",
        hba1c_pct=7.6,
        notes=["24h HCL demo trace showing an unbolused 65g meal spike (+84 mg/dL/hr)."],
    )

    # 2. Unannounced Exercise Hypo Risk
    rng2 = np.random.default_rng(202)
    g2 = 122.0 + 14.0 * np.sin(2.0 * np.pi * (t_hrs - 5.0) / 24.0) + rng2.normal(0.0, 2.5, n_steps)
    basal2 = np.full(n_steps, 0.90, dtype=np.float64)
    bolus2 = np.zeros(n_steps, dtype=np.float64)
    carbs2 = np.zeros(n_steps, dtype=np.float64)
    hr2 = 72.0 + rng2.normal(0.0, 2.5, n_steps)
    steps2 = np.full(n_steps, 12.0, dtype=np.float64)

    carbs2[168] = 40.0
    bolus2[168] = 3.8
    # Unannounced brisk run in last 45 min without exercise mode or carb snack
    ex_start = n_steps - 9
    hr2[ex_start:] = np.array([112, 126, 134, 138, 141, 140, 139, 137, 136], dtype=np.float64)
    steps2[ex_start:] = np.array([210, 260, 290, 310, 305, 295, 285, 280, 275], dtype=np.float64)
    g2[ex_start:] = np.array([128, 122, 114, 105, 95, 86, 78, 71, 65], dtype=np.float64)
    basal2[ex_start + 5 :] = 0.2

    df2 = pd.DataFrame(
        {
            "cohort": "Demo_Preset",
            "subject_id": "DEMO_UNANNOUNCED_EXERCISE",
            "timestamp": ts,
            "glucose_mgdl": np.clip(g2, 40.0, 400.0),
            "basal_rate": basal2,
            "bolus_u": bolus2,
            "correction_u": np.zeros(n_steps),
            "carbs_g": carbs2,
            "heart_rate": hr2,
            "steps": steps2,
            "calories": np.full(n_steps, np.nan),
            "device_mode": "normal",
            "bolus_type": "",
        }
    )
    profiles["Unannounced Exercise Hypo Risk"] = _summarize_aligned_dataframe(
        df2,
        patient_id="Unannounced Exercise Hypo Risk",
        source_type="preset",
        filename="preset_unannounced_exercise.csv",
        hba1c_pct=6.9,
        notes=["24h HCL demo trace showing unannounced aerobic exercise driving glucose down toward <70 mg/dL."],
    )

    # 3. Well-Controlled HCL Baseline
    rng3 = np.random.default_rng(303)
    g3 = 118.0 + 16.0 * np.sin(2.0 * np.pi * (t_hrs - 8.0) / 24.0) + rng3.normal(0.0, 4.0, n_steps)
    basal3 = np.full(n_steps, 0.85, dtype=np.float64)
    bolus3 = np.zeros(n_steps, dtype=np.float64)
    carbs3 = np.zeros(n_steps, dtype=np.float64)
    hr3 = 70.0 + 4.0 * np.sin(2.0 * np.pi * t_hrs / 24.0) + rng3.normal(0.0, 2.0, n_steps)
    steps3 = np.where((t_hrs >= 8.0) & (t_hrs <= 18.0), 40.0, 5.0)

    for idx_m, carb_amt, bol_amt in [(168, 40.0, 4.0), (216, 50.0, 5.0)]:
        carbs3[idx_m] = carb_amt
        bolus3[idx_m - 3] = bol_amt  # Proper 15-min pre-bolus
        for k in range(1, 20):
            if idx_m + k < n_steps:
                g3[idx_m + k] += 28.0 * np.exp(-((k - 6.0) ** 2) / 20.0)
    g3[-4:] = np.array([115.0, 116.0, 117.0, 118.0])

    df3 = pd.DataFrame(
        {
            "cohort": "Demo_Preset",
            "subject_id": "DEMO_WELL_CONTROLLED",
            "timestamp": ts,
            "glucose_mgdl": np.clip(g3, 60.0, 260.0),
            "basal_rate": basal3,
            "bolus_u": bolus3,
            "correction_u": np.zeros(n_steps),
            "carbs_g": carbs3,
            "heart_rate": hr3,
            "steps": steps3,
            "calories": np.full(n_steps, np.nan),
            "device_mode": "normal",
            "bolus_type": "",
        }
    )
    profiles["Well-Controlled HCL Baseline"] = _summarize_aligned_dataframe(
        df3,
        patient_id="Well-Controlled HCL Baseline",
        source_type="preset",
        filename="preset_well_controlled.csv",
        hba1c_pct=6.5,
        notes=["24h well-controlled HCL demo trace with timely 15-min pre-bolusing and high TIR."],
    )

    return profiles
