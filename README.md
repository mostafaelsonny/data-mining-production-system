# Data Mining 3-Task Production System

[![Data Mining CI Pipeline](https://github.com/mostafaelsonny/data-mining-production-system/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafaelsonny/data-mining-production-system/actions/workflows/ci.yml)

## 1. Project Overview
This repository delivers an end-to-end, production-grade **Data Mining 3-Task System** unifying three distinct machine learning and pattern discovery pipelines inside a single interactive **Multi-Page Streamlit Application**:

1. **Classification (Task #4):** Customer Churn Prediction (*IBM Telco Customer Churn*)
2. **Regression (Task #4):** Appliances Energy Consumption Forecasting (*UCI Appliances Energy Prediction*)
3. **Association Rules (Task #2):** Product Recommendation System (*UCI Online Retail Market Basket*)

Every pipeline enforces **strict Zero Data Leakage**, inter-module contract validation (`src/contracts.py`), automated unit & integration testing (`pytest`), reproducible serialized artifacts (`models/`), and publication-grade visualizations (`results/`).

---

## 2. Engineering Team & Roles (7 Members)

| Member | Role | Assigned Deliverables |
| :--- | :--- | :--- |
| **Mostafa** | Project Leader, PM & Integration Lead | System architecture, Git governance, integration contracts, PR reviews, multi-page Streamlit dashboard, E2E testing & final delivery |
| **Febronia** | Classification Data Engineer | Telco Churn EDA, duplicate & missing-value handling, IQR outlier profiling, encoding, scaling, SMOTE imbalance handling |
| **Rovan** | Classification Modeling Engineer | 5-Fold Stratified CV & comparison (Logistic Regression, Random Forest, XGBoost), 6 evaluation metrics, ROC-AUC, feature selection & serialization |
| **Monzer** | Regression Data Engineer | UCI Energy temporal EDA, IQR outlier analysis, temporal feature engineering (`hour`, `day_of_week`), strict 80/20 chronological split |
| **Ebrahim** | Regression Modeling Engineer | TimeSeriesSplit tuning & comparison (Linear Regression, Random Forest, XGBoost), MSE/RMSE/$R^2$, residual diagnostics, non-negative inference & Docker |
| **Basmala** | Association Data Engineer | Online Retail transaction cleaning (cancellations, returns, non-products), frequency filtering & one-hot binary basket matrix |
| **Marwa** | Association Mining Engineer | Apriori vs. FP-Growth benchmarking, Support/Confidence/Lift rule mining, ranked recommender engine & Top Popularity fallback |

---

## 3. Rubric Compliance & Preprocessing Matrix

| Preprocessing Step | Classification (Churn) | Regression (Energy) | Association Rules (Retail) |
| :--- | :--- | :--- | :--- |
| **Remove Duplicates** | `drop_duplicates()` in `src/classification/preprocessing.py` | `drop_duplicates()` in `src/regression/preprocessing.py` (0 found) | `drop_duplicates()` in `src/association/preprocessing.py` |
| **Missing Values** | `TotalCharges` numeric coercion + `SimpleImputer` (median / most_frequent) | `SimpleImputer(strategy='median')` fit on `X_train` only | `dropna(subset=['InvoiceNo', 'Description'])` |
| **Encoding (X & y)** | `OneHotEncoder(drop='first')` for categorical X; `Yes/No -> 1/0` for `Churn` | Temporal extraction (`date -> hour, day_of_week`); continuous Wh target | One-Hot Binary Transaction Matrix (`Invoices x Items`, boolean) |
| **Feature Scaling** | `StandardScaler` fit strictly on `X_train` | `StandardScaler` fit strictly on `X_train` | N/A (binary transaction presence/absence) |
| **Handle Imbalance** | `SMOTE` applied **strictly on `X_train`** after splitting | N/A (continuous regression target) | Minimum support threshold (`min_support=0.02`) |
| **Feature Selection** | Dropped `customerID`; `mutual_info_classif` & `SelectFromModel` analysis | Dropped `date` & `lights`; `mutual_info_regression` & Pearson analysis on `X_train` (verified `rv1`, `rv2` = `0.0000` MI noise) | Removed non-product codes (`POST`, `DOT`, `BANK CHARGES`, etc.) & rare items (`min_item_frequency=15`) |
| **Outlier Detection** | `detect_outliers_iqr()` (1.5 × IQR) in `src/classification/preprocessing.py` | IQR analysis documented in `docs/REGRESSION_PREPROCESSING.md` (2,138 / 10.83% retained as true peak usage) | Removed cancelled invoices (`C*`), bad-debt (`A*`), `Quantity <= 0`, and `UnitPrice <= 0` |
| **Split / CV Strategy** | Stratified 80/20 Split + 5-Fold Stratified CV | Strict Chronological 80/20 Split (No Shuffling) + `TimeSeriesSplit(n_splits=3)` | Unsupervised frequent pattern mining across filtered multi-item baskets |

---

## 4. Datasets Summary

| Task | Dataset | Location / Source | Dimensions |
| :--- | :--- | :--- | :--- |
| **Classification** | IBM Telco Customer Churn | `datasets/classification/raw_telco_churn.csv` | 7,043 customers × 21 columns |
| **Regression** | UCI Appliances Energy Prediction | `datasets/regression/raw_energy_data.csv` | 19,735 timestamps × 29 columns (10-min intervals) |
| **Association Rules** | UCI Online Retail (UK Transactions) | `datasets/association/basket_matrix.pkl` *(Raw CSV downloadable via [UCI ML Repository #352](https://archive.ics.uci.edu/dataset/352/online+retail) or `scripts/download_datasets.py`)* | Cleaned one-hot binary basket matrix (≥2 items/invoice) |

---

## 5. Experimental Results & Evaluation Metrics

### Task 1: Customer Churn Prediction (Classification)
*Evaluation on 20% Stratified Held-Out Test Set (`models/classification/churn_pipeline.pkl`):*

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Champion)** | **0.8443** | **0.7700** | **0.5504** | **0.7299** | **0.6276** | **0.8432** |
| Logistic Regression | 0.8447 | 0.7395 | 0.5059 | 0.7968 | 0.6189 | 0.8400 |
| XGBoost | 0.8459 | 0.7722 | 0.5580 | 0.6818 | 0.6137 | 0.8430 |

*Champion Confusion Matrix:* `TN = 812`, `FP = 223`, `FN = 101`, `TP = 273`.

| Confusion Matrix | ROC-AUC Curve |
| :---: | :---: |
| ![Confusion Matrix](results/classification/confusion_matrix.png) | ![ROC Curve](results/classification/roc_curve.png) |

---

### Task 2: Appliances Energy Consumption Forecasting (Regression)
*Evaluation on 20% Strict Chronological Future Holdout (`models/regression/energy_pipeline.pkl`):*

| Model | MSE | RMSE (Wh) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Linear Regression (Champion)** | **7,417.31** | **86.12** | **0.1051** |
| XGBoost Regressor (`TimeSeriesSplit` tuned) | 19,309.31 | 138.96 | -1.3298 |
| Random Forest Regressor (`TimeSeriesSplit` tuned) | 34,599.73 | 186.01 | -3.1747 |

> **Zero-Leakage Insight:** Under strict chronological evaluation (training on Jan–Apr winter/early-spring months and testing on warmer May observations), tree ensembles cannot extrapolate smoothly beyond training temperature boundaries, whereas **Linear Regression** generalizes smoothly across seasonal drift and achieves the lowest future RMSE (`86.12 Wh`).

| Actual vs. Predicted | Residual Analysis |
| :---: | :---: |
| ![Actual vs Predicted](results/regression/actual_vs_predicted.png) | ![Residual Plot](results/regression/residual_plot.png) |

---

### Task 3: Product Recommendation System (Association Rules)
*Frequent Itemset Mining Benchmark (`min_support=0.02`, `min_confidence=0.30`, filtered for `Lift > 1.2`):*

| Algorithm | Execution Time (s) | Frequent Itemsets Found | Speedup |
| :--- | :---: | :---: | :---: |
| Apriori | 18.09 s | 478 | 1.0× (Baseline) |
| **FP-Growth (Champion)** | **3.53 s** | **478** | **5.1× Faster** |

* **Mined Rules Exported:** **264** positive-lift association rules saved to `models/association/association_rules.csv`.
* **Recommendation Engine (`src/association/recommendations.py`):** Matches cart item subsets against rule antecedents, excludes items already in the cart, ranks candidates by `(Lift, Confidence)`, and gracefully falls back to **Top Popularity Fallback** from `basket_matrix.pkl` for rare or unseen items.

| Rules Scatter (Support vs. Confidence by Lift) | Apriori vs. FP-Growth Benchmark |
| :---: | :---: |
| ![Rules Scatter Plot](results/association/rules_scatter_plot.png) | ![Algorithm Comparison](results/association/algorithm_comparison.png) |

---

## 6. Repository Architecture
```text
DM Project/
├── app/
│   ├── app.py                                # Multi-page Streamlit Home Portal
│   └── pages/
│       ├── 1_Classification_Churn.py         # Live Churn Inference + 6 Metrics & Plots
│       ├── 2_Regression_Energy.py            # Live Energy Forecasting + Residuals & EDA
│       └── 3_Association_Recommendation.py   # Live Cart Recommender + Rules & Benchmarks
├── datasets/
│   ├── classification/raw_telco_churn.csv
│   ├── regression/raw_energy_data.csv
│   └── association/basket_matrix.pkl
├── notebooks/
│   ├── 01_classification_eda.ipynb           # Executed EDA (Febronia)
│   ├── 02_classification_models.ipynb        # Executed Modeling & Feature Selection (Rovan)
│   ├── 03_regression_eda.ipynb               # Executed Temporal EDA & Outliers (Monzer)
│   ├── 04_regression_models.ipynb            # Executed Tuning, Feature Selection & Eval (Ebrahim)
│   ├── 05_association_eda.ipynb              # Executed Cleaning & Basket Matrix (Basmala)
│   └── 06_association_rules.ipynb            # Executed Apriori vs FP-Growth Mining (Marwa)
├── src/
│   ├── contracts.py                          # Strict I/O Integration Contracts
│   ├── classification/                       # preprocessing.py, model.py, evaluation.py, predict.py
│   ├── regression/                           # preprocessing.py, model.py, evaluation.py, predict.py
│   ├── association/                          # preprocessing.py, model.py, recommendations.py
│   └── utils/                                # metrics.py, visualization.py
├── models/                                   # Serialized .pkl pipelines & association_rules.csv
├── results/                                  # Evaluation CSVs & 12 publication-ready plots
├── tests/                                    # Unit, Contract & End-to-End Integration tests
├── docs/                                     # Architecture, Contracts, Slides & Defense Prep
├── Dockerfile & .dockerignore                # Reproducible containerized execution
└── requirements.txt
```

---

## 7. Quick Start & Execution

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/mostafaelsonny/data-mining-production-system.git
cd data-mining-production-system
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Unified Streamlit Dashboard
```bash
streamlit run app/app.py
```
Open `http://localhost:8501` in your browser to interact with live predictions, metrics tables, and all visualizations across all 3 tasks.

### 3. Run the Full Automated Verification Suite (Unit + Contract + E2E Integration)
```bash
pytest tests/ -v
```

---

## 8. Documentation & Defense Materials
- [System Architecture](docs/architecture.md)
- [Integration Contracts](docs/contracts.md)
- [Regression Outlier & Preprocessing Report](docs/REGRESSION_PREPROCESSING.md)
- [Presentation Slides Deck (8 Slides)](docs/PRESENTATION_SLIDES.md)
- [Oral Defense Individual Q&A Guide (4 Marks Prep)](docs/DEFENSE_PREP.md)
