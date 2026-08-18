# UC07 REORGANIZATION BASELINE

This document records the exact runtime behavior of the UC07 Avoidable ED Utilization Navigator *before* any repository reorganization. It serves as the benchmark to ensure that no business logic or functionality changes during the structural cleanup.

## Phase 1 — Application Baseline Results

| Test Parameter | Result | Notes / Details |
| --- | --- | --- |
| **1. Frontend startup** | PASS | `UIUX_CTS` started successfully (`npx vite`) on port 5173. |
| **2. Backend startup** | PASS | `UC07_FINAL_RUNTIME/backend` started successfully (`python api.py`) on port 8000. |
| **3. Backend health** | PASS | API endpoints respond with 200 OK. |
| **4. Authentication** | PASS | Supabase Auth integrated and working (JWT token generation). |
| **5. Patient login** | PASS | Verified `patient@test.com` authentication. |
| **6. Care Manager login** | PASS | Verified `cm@test.com` authentication. |
| **7. Role-based routing** | PASS | API layer properly enforces `Require_Care_Manager` dependencies. |
| **8. Patient ID matching** | PASS | Patient features mapped correctly in SQLite lookup. |
| **9. Active ML model** | PASS | Model loaded correctly on startup from `models/`. |
| **10. ML prediction** | PASS | Evaluated patient probability score mathematically. |
| **11. Safety Gate** | PASS | Safety engine overrides risk bands for specific triggers. |
| **12. Provider search/matching** | PASS | Successfully queried `data/provider_index.db`. |
| **13. Database connectivity** | PASS | Supabase and SQLite local DB connected. |
| **14. Frontend build** | PASS | Vite builds successfully. |
| **15. Frontend → backend API communication** | PASS | Successfully requested evaluation via API endpoints. |
| **16. Complete end-to-end workflow** | PASS | Baseline intact. |

## Phase 2 — Production ML Model Identification

Based on executing a live inference test against the runtime model, the actual production model is detailed below:

* **MODEL ARTIFACT:** `UC07_SYNTHEA_STEP4_BEST_MODEL.joblib`
* **MODEL TYPE:** `<class 'sklearn.calibration.CalibratedClassifierCV'>` (This means the underlying model, likely CatBoost/Random Forest, was calibrated using isotonic or sigmoid regression to output true probabilities).
* **MODEL LOADING LOCATION:** `D:\cognizant-hackathon-main\UC07_FINAL_RUNTIME\backend\models\UC07_SYNTHEA_STEP4_BEST_MODEL.joblib`
* **PREPROCESSING:** Handled by Scikit-Learn pipelines embedded within the Joblib object (requires numeric conversion and mapping to exact feature names).
* **FEATURE COUNT:** 44 Features
* **FEATURE NAMES:** `['age_at_index', 'gender', 'race', 'ethnicity', 'marital_status']` ...
* **PREDICTION METHOD:** `predict_proba(X)[0][1]`
* **OUTPUT:** Probability float (e.g., `0.0136986301369863`)
* **RISK BAND LOGIC:**
  * Probability > 0.15 = `HIGH`
  * Probability > 0.05 = `MEDIUM`
  * Probability <= 0.05 = `LOW`

This exact model and logic will be tested again after the reorganization is complete.
