"""Tests for single-patient data/image intake, clinical advisor, and AI chatbot."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from aid_hcl.clinical_advisor import (
    EDUCATIONAL_DISCLAIMER,
    assess_patient_status,
    generate_chat_response,
)
from aid_hcl.features import ZONE_LABELS
from aid_hcl.patient_intake import (
    build_manual_patient_summary,
    get_sample_patient_profiles,
    parse_medical_image,
    parse_patient_upload,
)
from aid_hcl.scenarios import SCENARIO_LABELS


def _sample_patient_df(n_rows: int = 36) -> pd.DataFrame:
    """Create a realistic 5-min single-patient telemetry DataFrame."""
    ts = pd.date_range("2025-03-01 08:00:00", periods=n_rows, freq="5min")
    glucose = np.linspace(115.0, 195.0, n_rows) + np.sin(np.linspace(0, 3.0, n_rows)) * 5.0
    bolus = np.zeros(n_rows)
    bolus[12] = 3.2
    carbs = np.zeros(n_rows)
    carbs[6] = 45.0
    return pd.DataFrame(
        {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "glucose": np.round(glucose, 1),
            "basal": np.full(n_rows, 0.85),
            "bolus": bolus,
            "carbs": carbs,
            "hr": np.full(n_rows, 76.0),
        }
    )


def test_parse_patient_upload_csv_xlsx_json():
    """Verify parse_patient_upload across CSV, XLSX, and JSON inputs with ML predictions."""
    df = _sample_patient_df()

    # 1. CSV upload
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    res_csv = parse_patient_upload(csv_bytes, filename="my_patient.csv")

    # 2. XLSX upload
    xlsx_buf = io.BytesIO()
    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    res_xlsx = parse_patient_upload(xlsx_buf.getvalue(), filename="my_patient.xlsx")

    # 3. JSON upload
    json_bytes = json.dumps(df.to_dict(orient="records")).encode("utf-8")
    res_json = parse_patient_upload(json_bytes, filename="my_patient.json")

    valid_zones = set(ZONE_LABELS.values())
    valid_scenarios = set(SCENARIO_LABELS.values())

    for res, expected_source in ((res_csv, "tabular"), (res_xlsx, "tabular"), (res_json, "json")):
        assert res["source_type"] == expected_source
        assert res["n_readings"] >= 30
        assert np.isfinite(res["current_glucose_mgdl"])
        assert np.isfinite(res["dg_dt_hr"])
        assert np.isfinite(res["max_increase_rate_hr"])
        assert np.isfinite(res["max_decrease_rate_hr"])
        assert res["trend_arrow"] in {"↑↑", "↑", "↗", "→", "↘", "↓", "↓↓"}
        assert res["predicted_zone"] in valid_zones
        assert res["predicted_scenario"] in valid_scenarios
        assert pytest.approx(sum(res["zone_probabilities"].values()), abs=1e-2) == 1.0
        assert pytest.approx(sum(res["scenario_probabilities"].values()), abs=1e-2) == 1.0
        assert isinstance(res["timeseries"], pd.DataFrame)
        assert {"glucose_mgdl", "dg_dt_hr", "iob_u", "cob_g"}.issubset(res["timeseries"].columns)


def test_sample_patient_profiles():
    """Verify built-in sample patient presets return complete summaries and ML forecasts."""
    profiles = get_sample_patient_profiles()
    expected_keys = {
        "Post-Meal Hyperglycemia (Delayed Bolus)",
        "Unannounced Exercise Hypo Risk",
        "Well-Controlled HCL Baseline",
    }
    assert set(profiles.keys()) == expected_keys
    for name, summary in profiles.items():
        assert summary["n_readings"] == 288, f"Expected 24h (288 rows) for {name}"
        assert summary["predicted_zone"] in set(ZONE_LABELS.values())
        assert summary["predicted_scenario"] in set(SCENARIO_LABELS.values())
        assert summary["glycemic_metrics"]["tir_70_180_pct"] + summary["glycemic_metrics"]["tar_gt180_pct"] + summary["glycemic_metrics"]["tbr_lt70_pct"] == pytest.approx(100.0)


def test_parse_medical_image_offline_fallback():
    """Verify parse_medical_image on synthetic PNG without Gemini API key never crashes."""
    img = Image.new("RGB", (320, 180), color=(240, 245, 250))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "CGM 164 mg/dL +90 mg/dL/hr Basal 0.9 U/hr", fill=(20, 30, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    img_res = parse_medical_image(png_bytes, filename="cgm_shot.png", gemini_api_key=None)
    assert img_res["filename"] == "cgm_shot.png"
    assert img_res["extraction_mode"] in {
        "tesseract_ocr",
        "macos_vision_ocr",
        "manual_review_ready",
    }
    assert img_res["image_diagnostics"]["width"] == 320
    assert img_res["image_diagnostics"]["height"] == 180
    assert img_res["image_diagnostics"]["format"] == "PNG"

    # Also verify upload dispatcher handles PNG seamlessly
    full_summary = parse_patient_upload(png_bytes, filename="cgm_shot.png", gemini_api_key=None)
    assert full_summary["source_type"] == "image"
    assert full_summary["image_extraction"] is not None
    assert full_summary["predicted_zone"] in set(ZONE_LABELS.values())


def test_assess_patient_status_urgency_levels():
    """Verify EMERGENCY (<54 and >260 rising), CLINICAL_REVIEW, and ON_TRACK assessments."""
    required_keys = {
        "urgency_level",
        "urgency_badge",
        "summary_headline",
        "risk_flags",
        "treatment_escalation",
        "rate_analysis",
        "insulin_guidance",
        "food_suggestions",
        "activity_suggestions",
        "next_checks",
        "disclaimer",
    }

    # 1. Emergency: Severe hypoglycemia <54 mg/dL
    low_emg = build_manual_patient_summary(
        current_glucose_mgdl=48.0,
        dg_dt_hr=-90.0,
        basal_rate_u_hr=0.8,
        bolus_u=2.0,
    )
    a_low = assess_patient_status(low_emg)
    assert required_keys.issubset(a_low.keys())
    assert a_low["urgency_level"] == "EMERGENCY"
    assert a_low["treatment_escalation"]["action_level"] == "IMMEDIATE_ER_OR_URGENT_CARE"
    assert a_low["next_checks"]["next_glucose_check_min"] == 15
    assert a_low["disclaimer"] == EDUCATIONAL_DISCLAIMER

    # 1b. Emergency: Rapidly falling Level 1 hypo (65 mg/dL, -84 mg/dL/hr -> proj <54)
    # Must show hypoglycemia copy, NEVER hyperglycemia/ketone copy
    falling_hypo_emg = build_manual_patient_summary(
        current_glucose_mgdl=65.0,
        dg_dt_hr=-84.0,
        basal_rate_u_hr=0.2,
        bolus_u=0.0,
    )
    a_falling = assess_patient_status(falling_hypo_emg)
    assert a_falling["urgency_level"] == "EMERGENCY"
    assert "hypoglycemia" in a_falling["summary_headline"].lower()
    assert "ketone" not in a_falling["summary_headline"].lower()
    assert "fast-acting glucose" in a_falling["treatment_escalation"]["immediate_next_step"].lower()
    assert "ketone" not in a_falling["treatment_escalation"]["immediate_next_step"].lower()

    # 2. Emergency: Severe hyperglycemia >260 mg/dL rising
    high_emg = build_manual_patient_summary(
        current_glucose_mgdl=275.0,
        dg_dt_hr=75.0,
        basal_rate_u_hr=1.0,
        bolus_u=0.0,
    )
    a_high = assess_patient_status(high_emg)
    assert required_keys.issubset(a_high.keys())
    assert a_high["urgency_level"] == "EMERGENCY"
    assert a_high["next_checks"]["ketone_check_needed"] is True
    assert "ketone" in a_high["treatment_escalation"]["immediate_next_step"].lower()

    # 3. Clinical Review: Moderate hyperglycemia 205 mg/dL
    review = build_manual_patient_summary(
        current_glucose_mgdl=205.0,
        dg_dt_hr=25.0,
        basal_rate_u_hr=0.95,
        bolus_u=1.0,
    )
    a_rev = assess_patient_status(review)
    assert a_rev["urgency_level"] == "CLINICAL_REVIEW"
    assert a_rev["treatment_escalation"]["action_level"] == "ENDOCRINOLOGIST_REVIEW"

    # 4. On Track: In-range stable baseline
    on_track = build_manual_patient_summary(
        current_glucose_mgdl=118.0,
        dg_dt_hr=5.0,
        basal_rate_u_hr=0.85,
        bolus_u=0.0,
        hba1c_pct=6.5,
    )
    # Force benign ML fields for deterministic single-point on-track test
    on_track["predicted_zone"] = "TIR (70-180)"
    on_track["predicted_scenario"] = "normal"
    a_ok = assess_patient_status(on_track)
    assert a_ok["urgency_level"] == "ON_TRACK"
    assert a_ok["treatment_escalation"]["action_level"] == "ROUTINE_MONITORING"


def test_generate_chat_response_all_intents():
    """Verify local clinical AI chatbot answers all 6 clinical intents accurately."""
    summary = build_manual_patient_summary(
        current_glucose_mgdl=198.0,
        dg_dt_hr=65.0,
        basal_rate_u_hr=0.95,
        bolus_u=2.5,
        carbs_g=40.0,
        hba1c_pct=7.4,
    )
    assessment = assess_patient_status(summary)

    queries_and_keywords = [
        ("When should I take insulin and what is my basal rate?", ("insulin", "iob", "basal")),
        ("What is my glucose increase rate and decrease rate?", ("rate", "mg/dl/hr")),
        ("When should I go for emergency treatment or call my doctor?", ("emergency", "doctor")),
        ("What food should I eat right now?", ("food", "carb")),
        ("What exercise or activity is safe right now?", ("activity", "exercise")),
        ("When is my next blood test or glucose check?", ("check", "ketone", "hba1c")),
    ]

    for prompt, expected_tokens in queries_and_keywords:
        resp = generate_chat_response(
            user_message=prompt,
            patient_summary=summary,
            assessment=assessment,
            chat_history=[{"role": "user", "content": "Hello"}],
            gemini_api_key=None,
        )
        assert resp["mode"] == "clinical_rule_ai"
        assert isinstance(resp["reply"], str) and len(resp["reply"]) > 40
        low_reply = resp["reply"].lower()
        assert any(tok in low_reply for tok in expected_tokens), (
            f"Prompt '{prompt}' missing expected keywords {expected_tokens} in reply: {resp['reply']}"
        )
        assert isinstance(resp["suggested_followups"], list) and len(resp["suggested_followups"]) > 0


def test_upgraded_app_patient_tab_and_interactions():
    """Verify upgraded 6-tab app.py: sample patient, manual edit, quick prompt, chat input, cohort filters."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception, f"Initial run exception: {at.exception}"
    assert not at.error, f"Initial run error: {at.error}"
    assert len(at.tabs) == 6

    # 1. Select sample patient & click Load Selected Demo Patient
    at.selectbox[0].select("Unannounced Exercise Hypo Risk").run()
    assert not at.exception and not at.error
    at.button[0].click().run()
    assert not at.exception and not at.error

    # 2. Manual telemetry edit & recalculate care plan (test emergency <54 path)
    at.number_input[0].set_value(50.0).run()
    at.button[1].click().run()
    assert not at.exception and not at.error

    # 3. Quick-prompt button ("When to take insulin?") & chat_input submission
    at.button[3].click().run()
    assert not at.exception and not at.error
    assert len(at.chat_message) >= 2

    at.chat_input[0].set_value("When is my next blood test?").run()
    assert not at.exception and not at.error
    assert len(at.chat_message) >= 4

    # 4. Sidebar cohort filters
    for opt in ("AZT1D", "HUPA-UCM", "All"):
        at.sidebar.selectbox[0].select(opt).run()
        assert not at.exception and not at.error
