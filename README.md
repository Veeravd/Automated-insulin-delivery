# Automated Insulin Delivery (AID) / Hybrid Closed-Loop Clinical AI Platform

An end-to-end clinical telemetry, physiological simulation, leak-free machine learning, and patient-facing **Clinical Decision-Support & AI Advisor** platform built across **50 real-world Type 1 Diabetes (T1D) subjects** (`AZT1D` + `HUPA-UCM`, **614,860** 5-minute intervals) and a **24-subject multicenter inpatient HCL stress-test simulator**.

---

## System Architecture

```mermaid
flowchart LR
    A["Kaggle Real-World Cohorts (AZT1D + HUPA-UCM)"] --> B["ETL & 5-Min Grid Alignment (data_loader.py)"]
    B --> C["Unified Telemetry (614,860 rows, 50 subjects)"]
    C --> D["Consensus CGM Metrics & AGP (clinical_metrics.py)"]
    C --> E["Real-World Scenario Extraction (scenarios.py)"]
    F["Physiological HCL Stress Simulator (simulator.py)"] --> G["24-Subject Paired Crossover (4 Centers)"]
    E --> H["Causal 66-Feature Engine (features.py)"]
    G --> H
    H --> I["GroupShuffleSplit & GroupKFold ML (models.py)"]
    I --> J["Saved Models (>91% Unseen-Subject Acc)"]
    P["Single-Patient Upload (CSV/XLSX/JSON/TXT/Image)"] --> Q["Patient Intake & Vision OCR (patient_intake.py)"]
    J --> Q
    Q --> R["Care Plan & AI Clinical Advisor (clinical_advisor.py)"]
    D --> L["6-Tab Streamlit Clinical AI Dashboard (app.py)"]
    F --> L
    J --> L
    R --> L
```

---

## Datasets & Citations

1. **AZT1D — Real-World Automated Insulin Delivery Dataset**  
   - **Kaggle**: [`egoluxyz/azt1d-a-real-world-dataset-for-type-1-diabetes`](https://www.kaggle.com/datasets/egoluxyz/azt1d-a-real-world-dataset-for-type-1-diabetes) (CC BY-SA 4.0)  
   - **Coverage**: 25 AID/HCL subjects (`AZT1D_01`–`AZT1D_25`), 305,468 5-min rows (299,932 valid CGM readings), pump device modes (`normal`, `sleep`, `exercise`), basal/bolus/correction insulin, and meal carbs.
2. **HUPA-UCM Diabetes Dataset**  
   - **Kaggle**: [`beyzanurzsnan/hupa-ucm-diabetes-dataset`](https://www.kaggle.com/datasets/beyzanurzsnan/hupa-ucm-diabetes-dataset) (CC BY-SA 4.0)  
   - **Coverage**: 25 free-living T1D subjects (`HUPA_01`–`HUPA_28`), 309,392 5-min CGM intervals with wearable `heart_rate`, `steps`, `calories`, basal rate, bolus delivery, and carb intake.

---

## Patient Upload, Care Plan & AI Clinical Assistant (Tab 1)

The primary tab in [`app.py`](app.py) provides an interactive single-patient clinical workflow powered by [`src/aid_hcl/patient_intake.py`](src/aid_hcl/patient_intake.py) and [`src/aid_hcl/clinical_advisor.py`](src/aid_hcl/clinical_advisor.py):

- **Multi-Format Patient Intake**: Upload a single patient's telemetry in **CSV**, **Excel (`.xlsx` / `.xls`)**, **JSON**, or **TXT**, upload a **CGM screenshot / glucometer / lab report image (`.png`, `.jpg`, `.jpeg`, `.webp`)**, load one of 3 built-in **24-hour demo patient scenarios**, or interactively edit single-point telemetry values (`current_glucose_mgdl`, `dg_dt_hr`, `basal_rate_u_hr`, `bolus_u`, `carbs_g`, `hba1c_pct`, `heart_rate`).
- **Glucose Rate & Live ML Risk Panels**: Computes **glucose increase rate vs. decrease rate** (`dg_dt_hr` in mg/dL/hr, trend arrow `↑↑`–`↓↓`, max rise/drop rates, 30-min linear projection), active **IOB/COB**, and live predictions from the saved **>91% unseen-subject ML models** (`glycemic_zone_model.pkl` and `scenario_classifier.pkl`).
- **Urgency Triage & 4-Card Structured Care Plan**:
  - Color-coded `EMERGENCY` / `CLINICAL_REVIEW` / `ON_TRACK` banner detailing when to seek emergency care vs. contact an endocrinologist.
  - 4 structured guidance cards: **When to Take Insulin & Rate Guidance**, **Food & Carbohydrate Intake Suggestions**, **Activity & Exercise Safety**, and **Next Blood Test & Monitoring Checks** (educational clinical decision support only).
- **Interactive AI Clinical Chatbot & Optional `GEMINI_API_KEY`**:
  - **Zero-Config Offline Mode (Default)**: Deterministic `clinical_rule_ai` answers multi-turn questions on insulin timing, increase/decrease rates, emergency treatment thresholds, food, exercise, and next blood tests grounded in the patient's live telemetry.
  - **Optional Live Gemini AI + Vision Mode**: Enter a `GEMINI_API_KEY` in the sidebar (or set `export GEMINI_API_KEY=...`) to enable multimodal Gemini Vision extraction on uploaded medical images and Gemini-powered clinical Q&A via the `google-genai` SDK (with automatic fallback to local clinical AI on API errors).

---

## Verified Clinical & ML Results

All numbers below are observed directly from [`reports/summary_metrics.json`](reports/summary_metrics.json), [`reports/clinical_summary.md`](reports/clinical_summary.md), and [`models/model_metrics.json`](models/model_metrics.json).

### 1. Real-World International Consensus CGM Metrics (N = 50 Subjects)

| Cohort | Valid Readings | Mean Glucose (mg/dL) | CV (%) | GMI (%) | TIR 70–180 (%) | TAR >180 (%) | TBR <70 (%) | GRI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AZT1D (Real HCL)** | 299,932 | 146.4 | 32.5 | 6.81 | 78.27 | 20.23 | 1.50 | 22.85 |
| **HUPA-UCM (Free-Living)** | 309,392 | 141.4 | 40.4 | 6.69 | 71.72 | 21.70 | 6.59 | 38.17 |
| **Combined** | 609,324 | 143.9 | 36.6 | 6.75 | 74.95 | 20.97 | 4.08 | 30.63 |

### 2. Extracted Real-World Challenge Episodes (2,114 Episodes Across 50 Subjects)

Non-parametric omnibus Kruskal–Wallis tests across `normal`, `unannounced_exercise`, `delayed_bolus`, and `overbolus` episodes showed statistically significant separation across TIR ($p = 2.03 \times 10^{-18}$), TAR >180 ($p = 5.23 \times 10^{-14}$), TBR <70 ($p = 2.77 \times 10^{-16}$), and GRI ($p = 1.25 \times 10^{-18}$):

- **AZT1D Announced `exercise` Mode vs. Unannounced Exercise**: Announced `exercise` mode ($n = 2,434$ readings) achieved **2.51%** TBR <70 (0.37% <54 mg/dL, GRI = 24.45) compared with **4.15%** TBR <70 (1.10% <54 mg/dL, GRI = 28.15) across unannounced exercise episodes ($n = 9,916$ readings).
- **Delayed Bolus (`delayed_bolus`, 28 subjects)**: Subject-mean TIR dropped to **32.84%** with **67.16%** TAR >180 (GRI = 66.15) vs. **95.14%** TIR on matched `normal` windows (Holm-adjusted Mann–Whitney $p = 2.00 \times 10^{-12}$).
- **Overbolus (`overbolus`, 30 subjects)**: Subject-mean TBR <70 rose to **9.75%** (GRI = 48.72) vs. **0.00%** on matched `normal` windows (Holm-adjusted Mann–Whitney $p = 1.04 \times 10^{-9}$).

### 3. Inpatient Multicenter HCL Stress-Test Suite (24 Virtual Adults × 4 Centers, 27,648 Rows)

| Scenario | TIR 70–180 (%) | TAR >180 (%) | TBR <70 (%) | CV (%) | GRI |
|---|---:|---:|---:|---:|---:|
| `baseline` | 86.50 | 10.08 | 3.41 | 25.42 | 16.32 |
| `unannounced_exercise` | 83.98 | 7.93 | 8.09 | 27.01 | 27.26 |
| `delayed_bolus` | 69.84 | 20.10 | 10.07 | 36.61 | 44.42 |
| `overbolus` | 82.97 | 0.74 | 16.29 | 30.03 | 43.67 |

### 4. Leak-Free Machine Learning Evaluation (Zero Future Leakage, Unseen Subjects)

Features are strictly causal (**66** past-only 5-minute features: lagged CGM, velocity/acceleration, bilinear IOB/COB kinetics, rolling activity load, and cyclical time-of-day) with `verify_no_future_leakage()` and `GroupShuffleSplit` / `GroupKFold` grouped by `subject_id` (**0 subject overlap**).

| Task | Best Model | Unseen-Subject Test Acc | Macro-F1 | Weighted-F1 | ROC-AUC (OvR) | 5-Fold GroupKFold Acc |
|---|---|---:|---:|---:|---:|---:|
| **30-Min Glycemic Zone** (`TBR`/`TIR`/`TAR`, $n=606,479$, 50 subjects) | **RandomForest** | **91.50%** | 0.8057 | 0.9120 | 0.9712 | 90.84% ± 0.61% |
| **Scenario Risk Classifier** (`normal`/`unannounced_exercise`/`delayed_bolus`/`overbolus`, $n=34,053$, 74 subjects) | **XGBoost** | **91.73%** | 0.8898 | 0.9178 | 0.9883 | 89.29% ± 2.10% |

Additional unseen-subject test accuracies — Task 1: XGBoost **91.34%**, LightGBM **91.27%**, LogisticRegression **90.72%**; Task 2: LightGBM **91.00%**, RandomForest **90.16%**, LogisticRegression **83.61%**.

---

## Project Structure

- [`run_pipeline.py`](run_pipeline.py) — End-to-end ETL, clinical analytics, stress-test simulation, ML training, and report generation
- [`app.py`](app.py) — 6-tab interactive Streamlit + Plotly Clinical AI & ML Dashboard (Patient Upload + Care Plan + AI Chatbot, Consensus Metrics, Scenarios, Live Simulator, ML Predictor, Subject Explorer)
- [`notebooks/01_aid_hcl_analysis.ipynb`](notebooks/01_aid_hcl_analysis.ipynb) — Executed end-to-end analysis notebook with inline charts
- [`src/aid_hcl/`](src/aid_hcl/) — Core modules (`data_loader.py`, `clinical_metrics.py`, `simulator.py`, `scenarios.py`, `features.py`, `models.py`, `reporting.py`, `patient_intake.py`, `clinical_advisor.py`)
- [`tests/`](tests/) — Automated `pytest` suite covering consensus metrics, simulator physics, zero-leakage checks, model artifacts, and patient AI workflows
- [`reports/`](reports/) & [`models/`](models/) — Generated metrics JSON/MD, publication figures, and trained `.pkl` models

---

## How to Run

> **Repository Artifacts Note:** Raw/processed datasets (`data/`) and trained binary model files (`models/*.pkl`) are **not** stored in this Git repository. Running `python run_pipeline.py` automatically downloads the public Kaggle cohorts (`AZT1D` + `HUPA-UCM`), builds the unified dataset, runs the stress-test simulator, trains all models, and generates the `.pkl` artifacts, metrics, and figures locally.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download data from Kaggle, run analytics & simulation, and train/save .pkl models
python run_pipeline.py

# 3. Launch the interactive Streamlit Clinical AI & ML dashboard
# (Optional: export GEMINI_API_KEY="your-key" for live Vision OCR & Gemini chat)
streamlit run app.py

# 4. Run automated verification tests
pytest -v

# 5. Re-execute the analysis notebook in place
jupyter nbconvert --to notebook --execute notebooks/01_aid_hcl_analysis.ipynb --inplace
```

> **Disclaimer:** This project is an **educational decision-support prototype, not a medical device**. It is not intended for clinical diagnosis, treatment, or autonomous insulin dosing. Always consult a qualified endocrinologist or healthcare provider before making any diabetes management or insulin delivery changes.

---

## Resume Highlights

- Engineered a dual-cohort Automated Insulin Delivery (AID/HCL) telemetry pipeline unifying **614,860** 5-minute CGM, basal/bolus insulin, meal, and wearable activity intervals across **50 T1D subjects** (`AZT1D` + `HUPA-UCM`), quantifying international consensus metrics (TIR 78.27% HCL vs. 71.72% free-living; TBR <70 1.50% vs. 6.59%).
- Built a discrete-time physiological inpatient HCL stress-test simulator (24 virtual adults × 4 centers) and extracted **2,114** real-world perturbation episodes, validating statistically significant glycemic degradation under unannounced exercise, delayed boluses, and overboluses (Kruskal–Wallis $p < 10^{-13}$).
- Developed leak-free, strictly causal 66-feature ML classifiers (`RandomForest`, `XGBoost`, `LightGBM`) evaluated via unseen-subject `GroupShuffleSplit` and `GroupKFold`, achieving **91.50%** test accuracy (ROC-AUC **0.971**) for 30-min glycemic zone prediction and **91.73%** test accuracy (ROC-AUC **0.988**) for scenario risk detection.
- Deployed a 6-tab Streamlit + Plotly Clinical AI platform supporting multi-format single-patient data & medical image upload (`CSV`/`XLSX`/`JSON`/`TXT`/`PNG`/`JPG`), glucose rate-of-change triage, structured 4-card care plans, and an interactive clinical advisor chatbot (with optional `google-genai` Vision/AI + zero-config offline fallback).
