# Automated Insulin Delivery (AID/HCL) Clinical & ML Summary

## 1. Real-World Cohort Consensus Metrics (N = 50 Subjects)
| Cohort | Readings | Mean Glucose (mg/dL) | CV (%) | GMI (%) | TIR 70–180 (%) | TAR >180 (%) | TBR <70 (%) | GRI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AZT1D (Real HCL)** | 299,932 | 146.4 | 32.5 | 6.81 | 78.27 | 20.23 | 1.50 | 22.85 |
| **HUPA-UCM (Free-Living)** | 309,392 | 141.4 | 40.4 | 6.69 | 71.72 | 21.70 | 6.59 | 38.17 |
| **Combined** | 609,324 | 143.9 | 36.6 | 6.75 | 74.95 | 20.97 | 4.08 | 30.63 |

## 2. Multicenter Inpatient HCL Stress-Test Suite (24 Subjects x 4 Centers)
| Scenario | TIR 70–180 (%) | TAR >180 (%) | TBR <70 (%) | CV (%) | GRI |
|---|---:|---:|---:|---:|---:|
| `baseline` | 86.50 | 10.08 | 3.41 | 25.42 | 16.32 |
| `delayed_bolus` | 69.84 | 20.10 | 10.07 | 36.61 | 44.42 |
| `overbolus` | 82.97 | 0.74 | 16.29 | 30.03 | 43.67 |
| `unannounced_exercise` | 83.98 | 7.93 | 8.09 | 27.01 | 27.26 |

## 3. Leak-Free Machine Learning Evaluation (Unseen Subjects via GroupShuffleSplit & GroupKFold)
- **Task 1 (30-min Glycemic Zone)**: Best = **RandomForest** | Test Accuracy = **91.50%** | Macro-F1 = **0.8057** | Weighted-F1 = **0.9120** | ROC-AUC (OvR) = **0.9711** | 5-fold GroupKFold Acc = **90.84% ± 0.61%**
- **Task 2 (Causal Scenario Risk Classifier)**: Best = **XGBoost** | Test Accuracy = **91.73%** | Macro-F1 = **0.8898** | Weighted-F1 = **0.9178** | ROC-AUC (OvR) = **0.9883** | 5-fold GroupKFold Acc = **89.29% ± 2.10%**

## 4. Generated Figures
- `tir_tar_tbr_comparison`: `/Users/veerathusanth/Downloads/Automated Insulin Delivery System/reports/figures/tir_tar_tbr_comparison.png`
- `agp_profile`: `/Users/veerathusanth/Downloads/Automated Insulin Delivery System/reports/figures/agp_profile.png`
- `scenario_glucose_traces`: `/Users/veerathusanth/Downloads/Automated Insulin Delivery System/reports/figures/scenario_glucose_traces.png`
- `confusion_matrices`: `/Users/veerathusanth/Downloads/Automated Insulin Delivery System/reports/figures/confusion_matrices.png`
- `feature_importance`: `/Users/veerathusanth/Downloads/Automated Insulin Delivery System/reports/figures/feature_importance.png`
