# Presentation Slides Outline — Data Mining 3-Task Production System

> Structured 8-slide deck aligned with the course rubric (16 Project Marks + 4 Individual Oral Defense Marks).

---

## Slide 1: Title & Engineering Team
**Title:** Data Mining 3-Task Production System  
**Subtitle:** End-to-End Machine Learning, Forecasting & Pattern Mining Suite  

**Team Roster (7 Members):**
- **Mostafa** — Project Leader, Integration Lead & Streamlit App
- **Febronia** — Classification Data Engineer (EDA & Preprocessing)
- **Rovan** — Classification Modeling & Evaluation Engineer
- **Monzer** — Regression Data Engineer (Temporal EDA & Chronological Split)
- **Ebrahim** — Regression Modeling, Tuning & Residual Diagnostics
- **Basmala** — Association Data Engineer (Cleaning & Basket Encoding)
- **Marwa** — Association Rule Mining & Product Recommender Engine

---

## Slide 2: System Architecture & Engineering Standards
- **3 Core Tasks Integrated Under One Roof:**
  1. **Classification:** Customer Churn Prediction (IBM Telco — 7,043 rows)
  2. **Regression:** Energy Consumption Forecasting (UCI Appliances — 19,735 rows)
  3. **Association Rules:** Product Recommendation Engine (UCI Online Retail)
- **Production Engineering Practices:**
  - Modular Python package (`src/`), strict I/O contracts (`src/contracts.py`)
  - Automated GitHub Actions CI + 30 automated tests (`pytest`)
  - **Zero Data Leakage Policy** across every preprocessing & cross-validation step
  - Unified Multi-Page **Streamlit Web Application** for real-time predictions

---

## Slide 3: Task 1 — Customer Churn Prediction (Classification)
- **Problem:** Binary classification of telecom subscribers (`Churn: Yes/No`, ~26.5% positive class imbalance).
- **Preprocessing (Zero Leakage):**
  - Deduplication, `TotalCharges` numeric coercion, median/mode imputation, `OneHotEncoder`, `StandardScaler` fit strictly on `X_train`.
  - **SMOTE** applied **only on training fold** to preserve true test distribution.
  - Feature Selection via `mutual_info_classif` & `SelectFromModel` (top drivers: `Contract`, `tenure`, `MonthlyCharges`, `InternetService`).
- **Results (20% Stratified Test Set):**
  - **Champion: Random Forest** — **ROC-AUC = 0.8432**, **F1 = 0.6276**, **Recall = 72.99%**, **Accuracy = 77.00%**.
- **Visuals to Show:** `results/classification/confusion_matrix.png` & `results/classification/roc_curve.png`.

---

## Slide 4: Task 2 — Appliances Energy Forecasting (Regression)
- **Problem:** Predict continuous 10-minute appliance energy usage (`Appliances` in Watt-hours, Wh).
- **Temporal Preprocessing & Anti-Leakage:**
  - Extracted cyclical temporal features: `hour` (top MI predictor: `0.2884`) & `day_of_week`.
  - **Strict Chronological 80/20 Split** (past Jan–Apr train -> future May test; **no random shuffling**).
  - IQR Outlier analysis: 2,138 peak events (10.83%) documented and retained as genuine high-load behavior; verified UCI noise columns `rv1`/`rv2` have `0.0000` Mutual Information.
- **Results (`TimeSeriesSplit` Tuning):**
  - **Champion: Linear Regression** — **RMSE = 86.12 Wh**, **MSE = 7,417.31**, **$R^2$ = 0.1051**.
  - Tree models (`XGBoost`, `Random Forest`) suffered negative $R^2$ under winter-to-spring distribution shift because decision trees cannot extrapolate smoothly outside training temperature ranges.
- **Visuals to Show:** `results/regression/actual_vs_predicted.png` & `results/regression/residual_plot.png`.

---

## Slide 5: Task 3 — Product Recommendation System (Association Rules)
- **Problem:** Discover co-purchasing patterns from UK e-commerce transactions and build a live cart recommender.
- **Transaction Cleaning & Encoding:**
  - Removed missing descriptions, cancelled invoices (`C*`), bad debt (`A*`), negative quantities/prices, and non-product codes (`POST`, `DOT`, `BANK CHARGES`).
  - Built boolean One-Hot Basket Matrix (`Invoices × Items`) keeping frequent items (`≥ 15`) and multi-item invoices (`≥ 2` items).
- **Algorithm Benchmark & Rules:**
  - **FP-Growth (3.53s)** outperformed **Apriori (18.09s)** by **5.1×** while extracting identical **478 frequent itemsets**.
  - Exported **264 rules** (`Lift > 1.2`) with Support, Confidence, and Lift.
  - **Recommender Engine:** Subsets cart against antecedents, excludes items already in cart, ranks by `(Lift, Confidence)`, and applies **Top Popularity Fallback** for unseen/rare items.
- **Visuals to Show:** `results/association/rules_scatter_plot.png` & `results/association/algorithm_comparison.png`.

---

## Slide 6: Live Demo — Unified Streamlit Dashboard
- Run live: `streamlit run app/app.py` (`http://localhost:8501`).
- **Demo Flow (3 Minutes):**
  1. **Page 1 (Churn):** Enter a Month-to-month Fiber-optic customer -> show instant high-risk probability + Confusion Matrix & ROC curve.
  2. **Page 2 (Energy):** Adjust kitchen temperature & evening hour (`18:00`) -> show non-negative Wh forecast + Actual vs. Predicted & Residuals.
  3. **Page 3 (Recommender):** Pick `WHITE HANGING HEART T-LIGHT HOLDER` -> show high-lift rule recommendation; then type `RARE CUSTOM ITEM` -> show live **Top Popularity Fallback**!

---

## Slide 7: Zero Data Leakage & Software Quality Assurance
- **3 Anti-Leakage Pillars Verified Automatically (`pytest`):**
  1. **Classification:** `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `SMOTE` fit exclusively on `X_train`.
  2. **Regression:** Strict chronological split (`train_last_date < test_first_date`) + `TimeSeriesSplit` CV; zero look-ahead leakage.
  3. **Association:** Cancelled/returned invoices stripped prior to basket encoding to avoid distorted Support/Lift.
- **Automated Quality Gates:** 30 passing tests covering contracts, preprocessing, anti-leakage assertions, notebook execution validity, and live E2E inference.

---

## Slide 8: Conclusion & Q&A
- Delivered all **3 Data Mining tasks** with full rubric coverage (Datasets, 7-step Preprocessing, Split/CV, Live New Predictions, Predicted vs. Actual plots, all required Metrics, and Supporting Visualizations).
- Production-ready codebase on `main` (`v1.0.0`) with CI/CD, Docker support, and interactive Streamlit UI.
- **Thank you — Ready for Individual & Technical Questions!**
