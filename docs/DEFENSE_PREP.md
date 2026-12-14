# Oral Defense Preparation Guide (4 Marks — Individual Questions)

> Every team member should master their own section in depth AND understand the high-level workflow of the other two tasks.

---

## 1. Mostafa — Project Leader, Integration & Streamlit Dashboard
- **Q: Why did you build a Multi-Page Streamlit App instead of keeping everything inside Jupyter Notebooks?**
  - **A:** To apply real MLOps and Software Engineering practices: notebooks are for exploration, while `src/` modular pipelines and Streamlit move serialized `.pkl` models into an interactive production interface where evaluators can test live new inputs without touching code.
- **Q: How did you prevent integration failures across 7 developers working in parallel?**
  - **A:** By defining strict I/O contracts in `src/contracts.py`, Git branch isolation (`feature/* -> develop -> main`), mandatory PR reviews checking for Data Leakage, and automated GitHub Actions CI running `pytest` on every push.
- **Q: How did you verify Zero Data Leakage end-to-end?**
  - **A:** Through dedicated automated unit and integration tests (`test_prepare_churn_data_zero_leakage`, `test_scaler_fitted_on_training_data_only`, `test_chronological_train_test_split`, and `tests/test_integration.py`).

---

## 2. Febronia — Classification Preprocessing (Telco Churn)
- **Q: Why must SMOTE be applied ONLY after Train/Test split and ONLY on `X_train`?**
  - **A:** Applying SMOTE before splitting creates synthetic minority samples interpolated from test observations, leaking test information into training and inflating evaluation metrics unrealistically. The test set must reflect real-world class proportions (~26.5% churn).
- **Q: What hidden missing-value issue existed in the Telco Churn dataset?**
  - **A:** `TotalCharges` was stored as strings containing blank spaces (`" "`) for customers with `tenure == 0`. Stripping whitespace and coercing to numeric (`pd.to_numeric(..., errors='coerce')`) exposed 11 missing values, which were imputed with the training median.
- **Q: Why use `OneHotEncoder(drop='first', handle_unknown='ignore')` instead of `LabelEncoder` for categorical inputs?**
  - **A:** `LabelEncoder` introduces an artificial ordinal order (e.g., `Fiber optic > DSL > No`) that misleads linear models. `OneHotEncoder` creates unbiased binary indicators, `drop='first'` avoids multicollinearity, and `handle_unknown='ignore'` prevents production crashes on unseen categories.

---

## 3. Rovan — Classification Modeling & Evaluation (Telco Churn)
- **Q: Why is Accuracy alone misleading for Customer Churn, and which metrics matter most?**
  - **A:** Because ~73.5% of customers stay, a naive model predicting "Stay" for everyone achieves 73.5% accuracy while catching 0% of churners. **Recall** (catching actual churners before they leave), **F1-Score**, and **ROC-AUC (0.8432)** are far better indicators of business value.
- **Q: What does an ROC-AUC score of 0.8432 mean practically?**
  - **A:** If you pick one random churned customer and one random retained customer, our Random Forest model assigns a higher churn risk score to the actual churner **84.32% of the time**, independent of classification threshold.
- **Q: How did you perform Feature Selection in Classification?**
  - **A:** We dropped the non-predictive `customerID`, evaluated `mutual_info_classif` and `SelectFromModel` on `X_train` in `02_classification_models.ipynb`, and confirmed that `Contract`, `tenure`, `MonthlyCharges`, and `InternetService` are the dominant churn drivers.

---

## 4. Monzer — Regression Preprocessing (UCI Appliances Energy)
- **Q: Why did you use a Chronological 80/20 Split instead of random `train_test_split` or standard K-Fold CV?**
  - **A:** Energy readings are recorded every 10 minutes as a time series. Random shuffling puts 10:00 AM in training and 9:50 AM in testing, allowing the model to memorize near-identical weather conditions (look-ahead leakage). Chronological splitting evaluates true future forecasting ability.
- **Q: Why did you retain the 2,138 IQR outliers (10.83%) in `Appliances` instead of deleting them?**
  - **A:** Temporal analysis showed peaks concentrate around 18:00 (33.66% outlier rate), reflecting real household dinner/appliance load rather than sensor corruption. Deleting genuine peaks would bias the model to under-predict peak demand.
- **Q: Why extract `hour` and `day_of_week` from `date`?**
  - **A:** Raw timestamps cannot be fed directly into regression models, yet household energy follows strong diurnal and weekly human-activity cycles. In fact, `hour` ranked **#1 in Mutual Information (`0.2884`)** among all 28 features.

---

## 5. Ebrahim — Regression Modeling & Evaluation (UCI Appliances Energy)
- **Q: Why did Linear Regression (`RMSE = 86.12 Wh`, `R² = 0.1051`) outperform Random Forest and XGBoost on the chronological test set?**
  - **A:** Because the chronological split trains on winter/early-spring months (Jan–Apr) and tests on warmer May weather. Tree-based models make axis-aligned step predictions and cannot extrapolate smoothly outside their training temperature domain, causing negative $R^2$ under seasonal shift. Linear Regression extrapolates smoothly.
- **Q: Why do we prefer RMSE over MSE when communicating with stakeholders?**
  - **A:** MSE is in squared units ($\text{Wh}^2$), which is hard to interpret intuitively. RMSE (`86.12 Wh`) is in the exact physical unit of the target (Watt-hours per 10-minute interval).
- **Q: What does the Residual Plot diagnose, and why clamp predictions with `max(0.0, pred)`?**
  - **A:** The residual plot (`Actual - Predicted` vs. `Predicted`) checks for bias and heteroscedasticity (higher variance during rare high-load spikes). Clamping at `0.0` enforces the physical domain constraint that energy consumption can never be negative.

---

## 6. Basmala — Association Data Cleaning & Basket Matrix (Online Retail)
- **Q: Why was it mandatory to remove cancelled invoices (`InvoiceNo` starting with `'C'`), negative quantities, and non-product rows (`POST`, `DOT`, `BANK CHARGES`)?**
  - **A:** Returns and postage fees are not customer product preferences. Leaving them in artificially inflates item co-occurrence and produces meaningless recommendations like recommending "POSTAGE" with every purchase.
- **Q: Why filter out single-item invoices (`sum >= 2`) and rare items (`min_item_frequency = 15`)?**
  - **A:** Association rules (`A -> B`) require at least two distinct items in a transaction; single-item baskets cannot form pairs and only dilute support calculations. Filtering ultra-rare items reduces matrix sparsity and noise.
- **Q: Why must the basket matrix be strictly boolean (`True`/`False`) rather than raw quantities?**
  - **A:** Apriori and FP-Growth evaluate item presence per transaction (`Support = count(A ∪ B) / total_invoices`), not unit quantity. Boolean encoding also cuts memory overhead and ensures clean MLxtend execution.

---

## 7. Marwa — Association Rule Mining & Product Recommender
- **Q: Why is `Lift` superior to `Confidence` when judging rule quality?**
  - **A:** A rule `A -> B` can have high Confidence simply because `B` is already a bestseller bought by almost everyone. `Lift = Confidence(A -> B) / Support(B)` normalizes by `B`'s baseline popularity; `Lift > 1` proves a genuine positive association beyond random chance.
- **Q: Why was FP-Growth 5.1× faster than Apriori (3.53s vs. 18.09s) while finding the exact same 478 itemsets?**
  - **A:** Apriori generates exponential candidate itemsets and scans the database repeatedly at each level. FP-Growth scans the dataset only twice, compresses transactions into an FP-Tree, and mines patterns recursively without candidate generation.
- **Q: How does your Recommender handle a customer cart containing a rare/unseen item with no matching rules?**
  - **A:** It executes a **Top Popularity Fallback** (`_popular_fallback`), querying the top-N most frequently purchased items from `basket_matrix.pkl` (excluding items already in the cart) so the production system never returns an unhelpful empty result or crashes.
