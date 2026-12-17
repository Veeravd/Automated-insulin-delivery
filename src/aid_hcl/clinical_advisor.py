"""Clinical decision-support assessment engine and AI advisor chatbot.

Provides rule-grounded glycemic urgency triage, increase/decrease rate analysis,
insulin timing & stacking safeguards, nutrition/activity recommendations, lab/CGM
monitoring schedules, and multi-turn chat via Google Gemini (`google-genai`) or
a zero-config deterministic clinical AI fallback.

All outputs are educational decision-support guidance and never constitute an
autonomous medical prescription.
"""

from __future__ import annotations

import os
from typing import Any

from aid_hcl.patient_intake import classify_glucose_trend

EDUCATIONAL_DISCLAIMER = (
    "Educational Clinical Decision Support Only: This guidance does not replace professional "
    "medical advice or prescribe autonomous insulin dose changes. Always confirm basal rate, "
    "insulin-to-carb ratio (ICR), or correction factor adjustments with your endocrinologist "
    "or diabetes care team, and seek emergency care for severe symptoms."
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if out == out else default  # guard NaN
    except (TypeError, ValueError):
        return default


def assess_patient_status(patient_summary: dict[str, Any]) -> dict[str, Any]:
    """Generate a structured clinical decision-support assessment from a patient summary."""
    g_now = _safe_float(patient_summary.get("current_glucose_mgdl"), 120.0)
    dg_dt_hr = _safe_float(patient_summary.get("dg_dt_hr"), 0.0)
    max_inc_hr = _safe_float(patient_summary.get("max_increase_rate_hr"), max(0.0, dg_dt_hr))
    max_dec_hr = _safe_float(patient_summary.get("max_decrease_rate_hr"), max(0.0, -dg_dt_hr))
    default_arrow, default_label = classify_glucose_trend(dg_dt_hr)
    trend_arrow = str(patient_summary.get("trend_arrow") or default_arrow)
    trend_label = str(patient_summary.get("trend_label") or default_label)
    proj_30m = _safe_float(
        patient_summary.get("projected_30m_glucose"),
        max(20.0, min(600.0, g_now + (dg_dt_hr / 60.0) * 30.0)),
    )

    basal_rate = _safe_float(
        patient_summary.get("basal_rate_u_hr", patient_summary.get("basal_rate")),
        0.9,
    )
    iob_u = _safe_float(patient_summary.get("iob_u"), 0.0)
    cob_g = _safe_float(patient_summary.get("cob_g"), 0.0)
    recent_bolus_u = _safe_float(
        patient_summary.get("recent_bolus_u", patient_summary.get("last_bolus_u")),
        0.0,
    )
    heart_rate = patient_summary.get("heart_rate")
    hba1c_pct = patient_summary.get("hba1c_pct")

    gm = patient_summary.get("glycemic_metrics") or {}
    tir = _safe_float(gm.get("tir_70_180_pct"), 100.0 if 70.0 <= g_now <= 180.0 else 0.0)
    tar = _safe_float(gm.get("tar_gt180_pct"), 100.0 if g_now > 180.0 else 0.0)
    tbr = _safe_float(gm.get("tbr_lt70_pct"), 100.0 if g_now < 70.0 else 0.0)
    tbr_lt54 = _safe_float(gm.get("tbr_lt54_pct"), 100.0 if g_now < 54.0 else 0.0)
    tar_gt250 = _safe_float(gm.get("tar_gt250_pct"), 100.0 if g_now > 250.0 else 0.0)
    cv = _safe_float(gm.get("cv_pct"), 0.0)
    gmi = _safe_float(gm.get("gmi_pct"), 3.31 + 0.02392 * g_now)
    gri = _safe_float(gm.get("gri"), 0.0)

    pred_zone = str(patient_summary.get("predicted_zone") or "TIR (70-180)")
    pred_scenario = str(patient_summary.get("predicted_scenario") or "normal")
    ml_conf = _safe_float(patient_summary.get("ml_confidence_pct"), 0.0)

    # 1. Urgency Classification & Risk Flags
    risk_flags: list[str] = []
    if g_now < 54.0:
        risk_flags.append(f"Level 2 Severe Hypoglycemia ({g_now:.0f} mg/dL < 54 mg/dL)")
    elif g_now < 70.0:
        risk_flags.append(f"Level 1 Hypoglycemia ({g_now:.0f} mg/dL < 70 mg/dL)")

    if g_now >= 250.0:
        risk_flags.append(f"Level 2 Hyperglycemia ({g_now:.0f} mg/dL >= 250 mg/dL)")
    elif g_now > 180.0:
        risk_flags.append(f"Level 1 Hyperglycemia ({g_now:.0f} mg/dL > 180 mg/dL)")

    if dg_dt_hr >= 60.0:
        risk_flags.append(f"Rapid Glucose Rise (+{dg_dt_hr:.0f} mg/dL/hr)")
    elif dg_dt_hr <= -60.0:
        risk_flags.append(f"Rapid Glucose Drop ({dg_dt_hr:.0f} mg/dL/hr)")

    if tir < 70.0:
        risk_flags.append(f"Sub-target Time in Range (TIR {tir:.1f}% < 70%)")
    if tbr > 4.0 or tbr_lt54 > 1.0:
        risk_flags.append(f"Excess Hypoglycemia Exposure (TBR {tbr:.1f}% > 4%)")
    if cv > 36.0:
        risk_flags.append(f"High Glycemic Variability (CV {cv:.1f}% > 36%)")
    if gri > 40.0:
        risk_flags.append(f"Elevated Glycemia Risk Index (GRI {gri:.1f} > 40)")
    if pred_scenario != "normal":
        risk_flags.append(f"ML Risk Pattern Detected: {pred_scenario.replace('_', ' ').title()}")

    is_emergency = (
        g_now < 54.0
        or (g_now >= 250.0 and dg_dt_hr >= 30.0)
        or g_now >= 300.0
        or (g_now < 70.0 and dg_dt_hr <= -60.0 and proj_30m < 54.0)
    )
    is_clinical_review = (
        not is_emergency
        and (
            g_now < 70.0
            or g_now > 180.0
            or proj_30m < 70.0
            or proj_30m > 220.0
            or tir < 70.0
            or tbr > 4.0
            or tar_gt250 > 5.0
            or cv > 36.0
            or gri > 40.0
            or pred_zone in ("TBR (<70)", "TAR (>180)")
            or pred_scenario != "normal"
        )
    )

    if is_emergency:
        urgency_level = "EMERGENCY"
        urgency_badge = "🚨 EMERGENCY — Immediate Action Required"
        if g_now < 70.0 or proj_30m < 54.0:
            summary_headline = (
                f"Critical hypoglycemia risk ({g_now:.0f} mg/dL {trend_arrow}, {dg_dt_hr:+.0f} mg/dL/hr, "
                f"projected {proj_30m:.0f} mg/dL in 30 min): treat immediately with fast-acting glucose "
                "and seek emergency help if unresponsive or unable to swallow."
            )
        else:
            summary_headline = (
                f"Severe hyperglycemia ({g_now:.0f} mg/dL {trend_arrow}, {dg_dt_hr:+.0f} mg/dL/hr): "
                "check blood/urine ketones immediately and evaluate for DKA or urgent medical care."
            )
    elif is_clinical_review:
        urgency_level = "CLINICAL_REVIEW"
        urgency_badge = "⚠️ CLINICAL REVIEW — Active Adjustment & Monitoring"
        summary_headline = (
            f"Glucose {g_now:.0f} mg/dL ({trend_arrow} {dg_dt_hr:+.0f} mg/dL/hr), TIR {tir:.1f}%, "
            f"ML 30-min forecast {pred_zone} ({ml_conf:.0f}%): follow targeted food/insulin timing and schedule clinician review."
        )
    else:
        urgency_level = "ON_TRACK"
        urgency_badge = "✅ ON TRACK — Stable Glycemic Control"
        summary_headline = (
            f"Glucose {g_now:.0f} mg/dL ({trend_arrow} {dg_dt_hr:+.0f} mg/dL/hr) is well within target "
            f"with TIR {tir:.1f}% and CV {cv:.1f}%. Continue routine HCL monitoring."
        )

    # 2. Treatment Escalation Guidance
    when_to_seek_emergency = [
        "Blood glucose <54 mg/dL that fails to rise above 70 mg/dL after two 15g fast-carb cycles (30 min).",
        "Neuroglycopenic symptoms: confusion, slurred speech, severe dizziness, seizure, or loss of consciousness (use glucagon & call 911).",
        "Blood glucose >=250 mg/dL accompanied by moderate/large blood or urine ketones (>=1.5 mmol/L blood ketones).",
        "DKA warning symptoms: persistent nausea/vomiting, abdominal pain, fruity breath, rapid deep breathing, or extreme lethargy.",
    ]
    when_to_contact_doctor = [
        "Time Below Range (<70 mg/dL) exceeds 4% or Time Below 54 mg/dL exceeds 1% over multiple days.",
        "Time in Range (70–180 mg/dL) remains below 70% or Glycemic Variability (CV) stays above 36%.",
        "Repeated post-meal spikes >220 mg/dL despite pre-bolusing, indicating ICR or basal profile review is needed.",
        "Any persistent unexplained hyperglycemia (>250 mg/dL for >2 hours) that could signal infusion-set/pod occlusion.",
    ]
    if urgency_level == "EMERGENCY":
        action_level = "IMMEDIATE_ER_OR_URGENT_CARE"
        if g_now < 70.0 or proj_30m < 54.0:
            immediate_next_step = (
                "Consume 15–20 g fast-acting glucose immediately (if alert and able to swallow) and recheck in 15 min; "
                "administer glucagon and seek emergency medical care if symptoms worsen or BG drops below 54 mg/dL."
            )
        else:
            immediate_next_step = (
                "Check blood/urine ketones immediately, inspect pump infusion site for occlusion, hydrate with water, "
                "and go to urgent care / ER if ketones are moderate-to-large or nausea/vomiting develops."
            )
    elif urgency_level == "CLINICAL_REVIEW":
        action_level = "ENDOCRINOLOGIST_REVIEW"
        immediate_next_step = (
            "Apply the immediate food/activity/monitoring steps below and share this telemetry log with your "
            "endocrinologist or CDCES within 24–72 hours (sooner if values cross <54 or >=250 mg/dL)."
        )
    else:
        action_level = "ROUTINE_MONITORING"
        immediate_next_step = (
            "No urgent escalation needed. Continue current Hybrid Closed-Loop routine and review AGP trends at your regular visit."
        )

    treatment_escalation = {
        "action_level": action_level,
        "immediate_next_step": immediate_next_step,
        "when_to_seek_emergency": when_to_seek_emergency,
        "when_to_contact_doctor": when_to_contact_doctor,
    }

    # 3. Increase Rate vs Decrease Rate Analysis
    if dg_dt_hr >= 120.0:
        stability_status = "Rapidly Rising"
    elif dg_dt_hr >= 35.0:
        stability_status = "Rising"
    elif dg_dt_hr <= -120.0:
        stability_status = "Rapidly Falling"
    elif dg_dt_hr <= -35.0:
        stability_status = "Falling"
    else:
        stability_status = "Stable"

    rate_interpretation = (
        f"Current rate of change is {dg_dt_hr:+.1f} mg/dL/hr ({trend_arrow} {trend_label}), projecting "
        f"~{proj_30m:.0f} mg/dL in 30 minutes. Across this trace, peak glucose increase rate reached "
        f"+{max_inc_hr:.1f} mg/dL/hr and peak decrease rate reached -{max_dec_hr:.1f} mg/dL/hr."
    )
    rate_analysis = {
        "dg_dt_hr": round(dg_dt_hr, 1),
        "trend_arrow": trend_arrow,
        "trend_label": trend_label,
        "max_increase_rate_hr": round(max_inc_hr, 1),
        "max_decrease_rate_hr": round(max_dec_hr, 1),
        "projected_30m_glucose": round(proj_30m, 1),
        "stability_status": stability_status,
        "interpretation": rate_interpretation,
    }

    # 4. Insulin Timing & Rate Guidance
    insulin_recs: list[str] = []
    if g_now < 70.0 or (proj_30m < 75.0 and dg_dt_hr <= -30.0):
        when_to_take_insulin = (
            "HOLD meal or correction boluses right now while glucose is low or falling rapidly. "
            "Wait until glucose recovers >=80–90 mg/dL and is steady/rising before dosing meal insulin."
        )
        insulin_recs.append("Pause/suspend manual bolusing; allow HCL automated basal suspension to protect against hypoglycemia.")
    elif g_now > 180.0 and iob_u < 1.5 and dg_dt_hr >= 0.0:
        when_to_take_insulin = (
            "If preparing for a meal, pre-bolus 15–20 minutes before eating (per your prescribed ICR/correction plan) "
            "so peak insulin action matches carb absorption. Avoid extra uncalculated boluses if HCL auto-correction is active."
        )
        insulin_recs.append(f"Low active IOB ({iob_u:.2f} U) with elevated glucose ({g_now:.0f} mg/dL): check infusion site & missed meal bolus.")
    elif g_now > 180.0 and iob_u >= 2.0:
        when_to_take_insulin = (
            f"Wait before giving another manual correction bolus: active IOB is already {iob_u:.2f} U. "
            "Allow 2–3 hours for active insulin to clear to prevent delayed insulin stacking."
        )
        insulin_recs.append("Insulin stacking alert: let current IOB act before re-dosing.")
    else:
        when_to_take_insulin = (
            "Standard pre-bolus window: administer meal boluses 15–20 minutes prior to carbohydrate intake "
            "(or 10 min prior if glucose is 70–95 mg/dL and drifting downward)."
        )
        insulin_recs.append("Pre-bolusing 15–20 min before meals blunts post-prandial spikes without extra total insulin.")

    if iob_u >= 2.5 or (iob_u >= 1.2 and dg_dt_hr <= -45.0):
        stacking_warning = (
            f"High stacking risk: {iob_u:.2f} U IOB remains active while rate is {dg_dt_hr:+.0f} mg/dL/hr. "
            "Do NOT override pump IOB deductions."
        )
    else:
        stacking_warning = f"Current IOB is {iob_u:.2f} U; verify active IOB on pump before any manual correction."

    if pred_scenario == "unannounced_exercise" or (g_now < 100.0 and dg_dt_hr < -30.0):
        pump_hcl_guidance = (
            f"Current basal is {basal_rate:.2f} U/hr. Enable HCL Exercise / Temp-Target mode (140–160 mg/dL target) "
            "to attenuate basal delivery during activity or downward trends."
        )
    elif pred_scenario == "delayed_bolus" or g_now > 200.0:
        pump_hcl_guidance = (
            f"Current basal is {basal_rate:.2f} U/hr. Confirm HCL Control/Auto mode is active; if glucose >250 mg/dL "
            "for >2h despite auto-boluses, inspect cannula/tubing."
        )
    else:
        pump_hcl_guidance = (
            f"Current basal rate is {basal_rate:.2f} U/hr; keep HCL closed-loop active with Sleep mode overnight if appropriate."
        )

    clinician_note = "Confirm any basal rate, ICR, or insulin sensitivity factor (ISF) changes with your prescribing clinician."
    insulin_recs.extend([stacking_warning, pump_hcl_guidance, clinician_note])

    insulin_guidance = {
        "current_basal_rate_u_hr": round(basal_rate, 3),
        "iob_u": round(iob_u, 2),
        "recent_bolus_u": round(recent_bolus_u, 2),
        "when_to_take_insulin": when_to_take_insulin,
        "stacking_warning": stacking_warning,
        "pump_hcl_guidance": pump_hcl_guidance,
        "clinician_note": clinician_note,
        "recommendations": insulin_recs,
    }

    # 5. Food & Carb Intake Suggestions
    if g_now < 70.0:
        priority_food = "Immediate Hypoglycemia Rescue (Rule of 15)"
        rec_carbs = "15 g fast-acting simple carbohydrates immediately (20 g if <54 mg/dL)."
        meal_examples = [
            "3–4 glucose tablets (15 g) or 1 glucose gel tube",
            "4 oz (120 mL) regular fruit juice or regular soda",
            "1 tablespoon honey or sugar dissolved in water",
        ]
        avoid_food = [
            "Avoid chocolate, pastries, ice cream, or high-fat/protein snacks for acute rescue (fat delays glucose absorption).",
            "Do not over-treat beyond 15–20 g per 15-min cycle to prevent rebound hyperglycemia.",
        ]
    elif g_now < 100.0 and (dg_dt_hr <= -30.0 or iob_u >= 1.5):
        priority_food = "Preventive Carb Buffer (Downward Trend / Active IOB)"
        rec_carbs = "15–20 g complex carb + protein/healthy fat snack to stabilize downward trajectory."
        meal_examples = [
            "1 small apple or banana with 1 tbsp peanut butter",
            "Whole-grain crackers (15 g carbs) with cheese or hummus",
            "Half a turkey/whole-wheat sandwich before activity",
        ]
        avoid_food = ["Avoid skipping snacks if exercising or if IOB remains >1.5 U while dropping."]
    elif g_now > 180.0:
        priority_food = "Glycemic-Sparing Meal & Hydration"
        rec_carbs = "Prefer low-GI, high-fiber, <20–30 g net carbs until glucose returns <160 mg/dL; prioritize water."
        meal_examples = [
            "Grilled chicken/tofu salad with leafy greens, avocado, olive oil, and chickpeas",
            "Greek yogurt (unsweetened) with chia seeds, walnuts, and a few berries",
            "Non-starchy roasted vegetables + salmon or eggs",
        ]
        avoid_food = [
            "Avoid sugary drinks, refined white bread/rice, pastries, and fruit juices while >180 mg/dL.",
            "Avoid unbolused high-carb snacks while glucose is still rising.",
        ]
    else:
        priority_food = "Balanced Low-to-Moderate GI Nutrition"
        rec_carbs = "30–45 g complex carbohydrates paired with lean protein and fiber (with 15–20 min pre-bolus)."
        meal_examples = [
            "Quinoa or brown rice bowl with grilled vegetables, legumes, and lean protein",
            "Steel-cut oats with nuts, seeds, and cinnamon",
            "Whole-grain wrap with lean protein, veggies, and avocado",
        ]
        avoid_food = ["Limit ultra-processed simple sugars that spike faster than subcutaneous insulin absorption."]

    food_suggestions = {
        "priority_action": priority_food,
        "recommended_carbs_g": rec_carbs,
        "meal_examples": meal_examples,
        "avoid_or_caution": avoid_food,
        "recommendations": [priority_food + ": " + rec_carbs] + meal_examples[:2] + avoid_food[:1],
    }

    # 6. Activity & Exercise Suggestions
    hr_note = f" (current HR {heart_rate:.0f} bpm)" if heart_rate is not None else ""
    if g_now < 70.0 or (g_now < 90.0 and dg_dt_hr <= -30.0):
        safety_status = "CONTRAINDICATED_REST"
        act_guidance = (
            f"REST now — avoid physical exercise while glucose is {g_now:.0f} mg/dL ({trend_arrow}){hr_note}. "
            "Wait until glucose is >=100 mg/dL and stable for at least 30–45 minutes before resuming activity."
        )
        rec_activities = ["Seated rest until hypoglycemia resolves and 15-min rechecks confirm >=100 mg/dL."]
    elif g_now >= 250.0:
        safety_status = "CONTRAINDICATED_REST"
        act_guidance = (
            f"HOLD vigorous exercise at {g_now:.0f} mg/dL{hr_note}: verify ketones are negative first. "
            "Vigorous exercise with insulin deficiency/ketones can worsen hyperglycemia and trigger DKA."
        )
        rec_activities = ["Check ketones & hydrate first; only gentle walking if ketones are negative and clinician approves."]
    elif pred_scenario == "unannounced_exercise" or (70.0 <= g_now <= 125.0 and dg_dt_hr < -20.0):
        safety_status = "CAUTION_PRE_FUEL"
        act_guidance = (
            f"Exercise caution{hr_note}: activate HCL Exercise/Temp-Target mode 60–90 minutes before aerobic workouts, "
            "carry 15–30 g fast carbs, and monitor for delayed post-exercise hypoglycemia for 6–12 hours."
        )
        rec_activities = [
            "Light-to-moderate walking (15–30 min) after taking 15 g preventive carbs if <110 mg/dL",
            "Resistance or mixed-interval training (tends to cause less acute drop than sustained cardio)",
        ]
    else:
        safety_status = "SAFE_WITH_MONITORING"
        act_guidance = (
            f"Safe to exercise with standard HCL precautions{hr_note}: set Temp-Target/Exercise mode 60–90 min before "
            "moderate-to-vigorous cardio, and review overnight low alerts after evening workouts."
        )
        rec_activities = [
            "20–45 min brisk walking, cycling, or swimming (with Exercise Mode enabled)",
            "15–20 min post-meal walk (especially helpful after meals when glucose is 140–220 mg/dL and ketones negative)",
            "Strength training 2–3x/week to support long-term insulin sensitivity",
        ]

    activity_suggestions = {
        "safety_status": safety_status,
        "guidance": act_guidance,
        "recommended_activities": rec_activities,
        "recommendations": [act_guidance] + rec_activities,
    }

    # 7. Next Blood Glucose Check & Lab Test Schedule
    ketone_needed = g_now >= 250.0
    if g_now < 70.0:
        next_min = 15
        next_label = "Recheck blood glucose in 15 minutes (fingerstick confirmatory check recommended during rapid swings)"
    elif g_now >= 250.0 or abs(dg_dt_hr) >= 90.0:
        next_min = 30
        next_label = "Recheck CGM/fingerstick in 30 minutes (and check blood/urine ketones if >=250 mg/dL)"
    elif g_now > 180.0 or cob_g > 15.0:
        next_min = 60
        next_label = "Recheck in 60 minutes (and 1–2 hours post-meal to assess bolus efficacy)"
    else:
        next_min = 120
        next_label = "Routine monitoring: review CGM trend in 2 hours or 1–2 hours after next meal"

    if ketone_needed:
        ketone_guidance = (
            "KETONE CHECK REQUIRED NOW: glucose >=250 mg/dL — test blood beta-hydroxybutyrate (target <0.6 mmol/L) "
            "or urine ketones immediately."
        )
    else:
        ketone_guidance = "Ketone test only needed if glucose rises >=250 mg/dL for >2 hours or nausea/vomiting occurs."

    hba1c_ref = f"Latest uploaded HbA1c: {hba1c_pct:.1f}% (estimated GMI: {gmi:.1f}%)." if hba1c_pct is not None else f"Estimated GMI from CGM: {gmi:.1f}%."
    lab_schedule = [
        f"HbA1c lab blood test every 3 months (general ADA target <7.0% if safe; {hba1c_ref})",
        "Annual comprehensive metabolic panel (eGFR/kidney function), urine albumin-to-creatinine ratio (UACR), and lipid panel.",
        "Annual dilated eye exam and comprehensive foot exam; TSH/thyroid screening per endocrinologist schedule.",
    ]
    next_checks = {
        "next_glucose_check_min": next_min,
        "next_glucose_check_label": next_label,
        "ketone_check_needed": ketone_needed,
        "ketone_guidance": ketone_guidance,
        "lab_schedule": lab_schedule,
        "recommendations": [next_label, ketone_guidance] + lab_schedule[:2],
    }

    return {
        "urgency_level": urgency_level,
        "urgency_badge": urgency_badge,
        "summary_headline": summary_headline,
        "risk_flags": risk_flags,
        "treatment_escalation": treatment_escalation,
        "rate_analysis": rate_analysis,
        "insulin_guidance": insulin_guidance,
        "food_suggestions": food_suggestions,
        "activity_suggestions": activity_suggestions,
        "next_checks": next_checks,
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }


def _suggested_followups_for_intent(asked_intents: set[str], urgency_level: str) -> list[str]:
    pool = [
        ("summary", "What should I do right now?"),
        ("rate", "Explain my glucose increase vs decrease rate."),
        ("insulin", "When should I take insulin and is my basal rate okay?"),
        ("treatment", "When should I go for urgent medical treatment?"),
        ("food", "What food and carbs should I eat right now?"),
        ("activity", "What physical activity is safe right now?"),
        ("checks", "When is my next blood glucose and HbA1c test?"),
    ]
    if urgency_level == "EMERGENCY" and "treatment" not in asked_intents:
        return [
            "When should I go for urgent medical treatment?",
            "What should I do right now?",
            "When is my next blood glucose and HbA1c test?",
        ]
    suggestions = [q for key, q in pool if key not in asked_intents]
    if not suggestions:
        suggestions = [q for _, q in pool[:3]]
    return suggestions[:4]


def _generate_rule_based_chat_response(
    user_message: str,
    patient_summary: dict[str, Any],
    assessment: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic multi-intent clinical chatbot grounded in live patient telemetry."""
    q = (user_message or "").strip().lower()
    g_now = _safe_float(patient_summary.get("current_glucose_mgdl"), 120.0)
    dg_dt_hr = _safe_float(patient_summary.get("dg_dt_hr"), 0.0)
    arrow = str(patient_summary.get("trend_arrow") or "→")
    iob = _safe_float(patient_summary.get("iob_u"), 0.0)
    cob = _safe_float(patient_summary.get("cob_g"), 0.0)
    basal = _safe_float(patient_summary.get("basal_rate_u_hr"), 0.9)
    gm = patient_summary.get("glycemic_metrics") or {}
    tir = _safe_float(gm.get("tir_70_180_pct"), 0.0)
    pred_zone = str(patient_summary.get("predicted_zone") or "TIR (70-180)")
    pred_scen = str(patient_summary.get("predicted_scenario") or "normal").replace("_", " ")
    ml_conf = _safe_float(patient_summary.get("ml_confidence_pct"), 0.0)

    intents: set[str] = set()
    if any(w in q for w in ("treat", "er", "hospital", "emergency", "urgent", "doctor", "endo", "clinic", "danger", "911")):
        intents.add("treatment")
    if any(w in q for w in ("rate", "increase", "decrease", "drop", "rise", "rising", "falling", "trend", "arrow", "slope", "velocity", "dg/dt", "project", "speed")):
        intents.add("rate")
    if any(w in q for w in ("insulin", "bolus", "basal", "iob", "dose", "dosing", "pump", "hcl", "stack", "pre-bolus", "prebolus")):
        intents.add("insulin")
    if any(w in q for w in ("food", "eat", "meal", "carb", "snack", "hungry", "breakfast", "lunch", "dinner", "sugar", "juice", "diet", "drink")):
        intents.add("food")
    if any(w in q for w in ("exercise", "activity", "walk", "run", "gym", "workout", "sport", "rest", "sleep", "steps", "heart")):
        intents.add("activity")
    if any(w in q for w in ("test", "check", "blood", "ketone", "hba1c", "a1c", "lab", "monitor", "interval", "recheck")):
        intents.add("checks")
    if any(w in q for w in ("now", "summary", "status", "overall", "overview", "do", "ml", "predict", "scenario", "risk")):
        intents.add("summary")

    if not intents:
        intents.add("summary")

    sections: list[str] = []
    sections.append(
        f"**Live Telemetry Snapshot:** Glucose **{g_now:.0f} mg/dL** ({arrow} {dg_dt_hr:+.1f} mg/dL/hr) | "
        f"Basal **{basal:.2f} U/hr** | IOB **{iob:.2f} U** | COB **{cob:.0f} g** | TIR **{tir:.1f}%** | "
        f"ML 30m Forecast: **{pred_zone}** ({ml_conf:.0f}%), Scenario: **{pred_scen}**."
    )

    if "summary" in intents:
        sections.append(
            f"**Clinical Status ({assessment['urgency_level']}):** {assessment['summary_headline']}\n"
            f"- **Immediate Next Step:** {assessment['treatment_escalation']['immediate_next_step']}"
        )

    if "treatment" in intents:
        te = assessment["treatment_escalation"]
        er_list = "\n".join(f"  - {item}" for item in te["when_to_seek_emergency"][:3])
        dr_list = "\n".join(f"  - {item}" for item in te["when_to_contact_doctor"][:2])
        sections.append(
            f"**When to Seek Treatment ({te['action_level'].replace('_', ' ')}):**\n"
            f"- **Immediate Action:** {te['immediate_next_step']}\n"
            f"- **Seek Emergency / ER Care Immediately if:**\n{er_list}\n"
            f"- **Contact Your Endocrinologist if:**\n{dr_list}"
        )

    if "rate" in intents:
        ra = assessment["rate_analysis"]
        sections.append(
            f"**Glucose Increase vs Decrease Rate Analysis ({ra['stability_status']}):**\n"
            f"- **Current Rate:** `{ra['dg_dt_hr']:+.1f} mg/dL/hr` ({ra['trend_arrow']} {ra['trend_label']}) → "
            f"Projected 30-min glucose: **~{ra['projected_30m_glucose']:.0f} mg/dL**\n"
            f"- **Peak Increase Rate:** `+{ra['max_increase_rate_hr']:.1f} mg/dL/hr` | "
            f"**Peak Decrease Rate:** `-{ra['max_decrease_rate_hr']:.1f} mg/dL/hr`\n"
            f"- {ra['interpretation']}"
        )

    if "insulin" in intents:
        ig = assessment["insulin_guidance"]
        sections.append(
            f"**Insulin Timing & Rate Guidance:**\n"
            f"- **Current Delivery:** Basal **{ig['current_basal_rate_u_hr']:.2f} U/hr** | Active IOB **{ig['iob_u']:.2f} U** | Recent Bolus **{ig['recent_bolus_u']:.2f} U**\n"
            f"- **When to Take Insulin:** {ig['when_to_take_insulin']}\n"
            f"- **Stacking Safeguard:** {ig['stacking_warning']}\n"
            f"- **HCL / Pump Note:** {ig['pump_hcl_guidance']}\n"
            f"- *{ig['clinician_note']}*"
        )

    if "food" in intents:
        fs = assessment["food_suggestions"]
        examples = ", ".join(fs["meal_examples"][:2])
        sections.append(
            f"**Food & Carbohydrate Suggestions ({fs['priority_action']}):**\n"
            f"- **Recommended Intake:** {fs['recommended_carbs_g']}\n"
            f"- **Good Options:** {examples}\n"
            f"- **Caution:** {fs['avoid_or_caution'][0]}"
        )

    if "activity" in intents:
        ac = assessment["activity_suggestions"]
        sections.append(
            f"**Activity & Exercise Safety ({ac['safety_status'].replace('_', ' ')}):**\n"
            f"- {ac['guidance']}\n"
            f"- **Suggested:** {ac['recommended_activities'][0]}"
        )

    if "checks" in intents:
        nc = assessment["next_checks"]
        sections.append(
            f"**Next Blood Glucose Check & Lab Schedule:**\n"
            f"- **Next Glucose Check:** {nc['next_glucose_check_label']} (interval: **{nc['next_glucose_check_min']} min**)\n"
            f"- **Ketone Check:** {nc['ketone_guidance']}\n"
            f"- **Lab Schedule:** {nc['lab_schedule'][0]}"
        )

    sections.append(f"*{assessment['disclaimer']}*")
    return {
        "reply": "\n\n".join(sections),
        "mode": "clinical_rule_ai",
        "suggested_followups": _suggested_followups_for_intent(intents, assessment["urgency_level"]),
    }


def generate_chat_response(
    user_message: str,
    patient_summary: dict[str, Any],
    assessment: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Answer a patient/clinician question grounded in live patient telemetry and ML predictions.

    Uses Google Gemini (`from google import genai`, `client.interactions.create` with
    `gemini-4-hydrogen`) when `gemini_api_key` or `GEMINI_API_KEY` is provided, falling
    back cleanly to the deterministic local `clinical_rule_ai` engine on error or when
    no key is present.
    """
    resolved_assessment = assessment if assessment is not None else assess_patient_status(patient_summary)
    fallback_res = _generate_rule_based_chat_response(user_message, patient_summary, resolved_assessment)

    api_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return fallback_res

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        compact_context = {
            "patient_id": patient_summary.get("patient_id"),
            "current_glucose_mgdl": patient_summary.get("current_glucose_mgdl"),
            "dg_dt_hr": patient_summary.get("dg_dt_hr"),
            "max_increase_rate_hr": patient_summary.get("max_increase_rate_hr"),
            "max_decrease_rate_hr": patient_summary.get("max_decrease_rate_hr"),
            "trend_arrow": patient_summary.get("trend_arrow"),
            "projected_30m_glucose": patient_summary.get("projected_30m_glucose"),
            "basal_rate_u_hr": patient_summary.get("basal_rate_u_hr"),
            "iob_u": patient_summary.get("iob_u"),
            "cob_g": patient_summary.get("cob_g"),
            "recent_bolus_u": patient_summary.get("recent_bolus_u"),
            "heart_rate": patient_summary.get("heart_rate"),
            "hba1c_pct": patient_summary.get("hba1c_pct"),
            "glycemic_metrics": patient_summary.get("glycemic_metrics"),
            "predicted_zone": patient_summary.get("predicted_zone"),
            "zone_probabilities": patient_summary.get("zone_probabilities"),
            "predicted_scenario": patient_summary.get("predicted_scenario"),
            "scenario_probabilities": patient_summary.get("scenario_probabilities"),
            "clinical_assessment_urgency": resolved_assessment.get("urgency_level"),
            "clinical_assessment_summary": resolved_assessment.get("summary_headline"),
        }
        history_snippet = ""
        if chat_history:
            recent = chat_history[-6:]
            history_snippet = "\n".join(
                f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in recent if m.get("content")
            )

        system_instruction = (
            "You are an educational diabetes & Automated Insulin Delivery (AID/HCL) clinical decision-support assistant. "
            "Ground every answer strictly in the provided patient telemetry, rates, IOB/COB, and ML predictions. "
            "Always state exact numbers from the patient context, explain increase/decrease rate trends, include "
            "safety/stacking/ER warning thresholds where relevant, and end with an educational disclaimer stating "
            "not to change insulin dosing without clinician confirmation."
        )
        prompt = (
            f"PATIENT TELEMETRY & ML CONTEXT:\n{compact_context}\n\n"
            + (f"RECENT CHAT HISTORY:\n{history_snippet}\n\n" if history_snippet else "")
            + f"USER QUESTION:\n{user_message}"
        )

        interaction = client.interactions.create(
            model="gemini-4-hydrogen",
            input=prompt,
            system_instruction=system_instruction,
            timeout=25,
        )
        reply_text = (interaction.output_text or "").strip()
        if reply_text:
            return {
                "reply": reply_text,
                "mode": "gemini_ai",
                "suggested_followups": fallback_res["suggested_followups"],
            }
    except Exception as exc:
        fallback_res["reply"] = (
            f"*(Live Gemini API unavailable: {exc} — answered using Built-in Clinical AI)*\n\n"
            + fallback_res["reply"]
        )
        return fallback_res

    return fallback_res
