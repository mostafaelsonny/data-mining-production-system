# Regression Preprocessing & Outlier Analysis

## 1. Overview

This document describes the preprocessing decisions and outlier analysis performed for the Appliances Energy Prediction regression task.

The purpose is to provide a consistent preprocessing reference for the regression modeling stage (REG-03).

**Dataset:** UCI Appliances Energy Prediction  
**Target Variable:** `Appliances`  
**Preprocessing Owner:** Monzer  
**Modeling Owner:** Ebrahim

---

## 2. Outlier Analysis

### 2.1 Objective

The target variable `Appliances` was analyzed to identify potential outliers before regression model training.

The Interquartile Range (IQR) method was used to detect observations outside the statistical boundaries.

### 2.2 Statistical Results

| Metric | Value |
|---|---:|
| Total valid records | 19,735 |
| Minimum | 10 |
| Maximum | 1,080 |
| Mean | 97.69 |
| Median | 60 |
| Q1 | 50 |
| Q3 | 100 |
| IQR | 50 |
| Lower Bound | -25 |
| Upper Bound | 175 |
| Detected Outliers | 2,138 |
| Outlier Percentage | 10.83% |

The IQR boundaries were calculated using:

- Lower Bound = Q1 - 1.5 × IQR
- Upper Bound = Q3 + 1.5 × IQR

Observations outside these boundaries were classified as potential statistical outliers.

### 2.3 Temporal Observations

The detected outliers were examined across different hours and days.

The analysis showed that:
- Outliers occur across multiple dates.
- Their frequency varies throughout the day.
- The highest hourly outlier percentage was observed at 18:00 (33.66%).
- Higher concentrations were also observed during several daytime and evening hours.

These patterns suggest that high consumption values may be associated with temporal consumption patterns. However, they do not independently prove that every observation is physically valid.

### 2.4 Decision: Retain Outliers

**All detected outliers were retained. No observations were removed or clipped.**

The decision was based on the following considerations:

1. IQR identifies statistically unusual observations but does not prove that they are recording errors.
2. The detected values occur across multiple dates and hours.
3. Removing these observations without further evidence could discard useful information about high energy consumption.

Individual extreme observations would require verification against the original measurement records to establish their physical validity.

---

## 3. Implications for REG-03 Model Training

The following decisions should be considered during regression model development:

- Use the original target values without automatic outlier removal or clipping.
- Keep the same dataset observations when comparing regression models.
- Consider the influence of extreme target values when interpreting model evaluation metrics.
- Document any future decision to remove or transform observations, including its justification.

The current preprocessing stage does not apply an outlier-removal strategy.

---

## 4. Preprocessing Pipeline

The preprocessing implementation is available in:

`src/regression/preprocessing.py`

The pipeline includes:

1. Extracting `hour` and `day_of_week` from the `date` column.
2. Sorting observations chronologically.
3. Removing the original `date` column after temporal feature extraction.
4. Excluding the unused `lights` column.
5. Selecting the 28 required numerical regression features.
6. Splitting the dataset chronologically into 80% training and 20% testing.
7. Applying median imputation using `SimpleImputer`.
8. Applying `StandardScaler`.

### Leakage Prevention

The preprocessing pipeline is fitted using training data only.

- `fit_transform()` is applied to training features.
- `transform()` is applied to testing features.

This ensures that imputation statistics and scaling parameters are not learned from the test set.

---

## 5. Integration Notes

For REG-03 integration:

- The target variable is `Appliances`.
- The regression input consists of the 28 features defined in `src/contracts.py`.
- The chronological train/test split must be preserved.
- The preprocessing transformation must not be applied twice.

**Important:** The inference implementation in `src/regression/model.py` expects raw feature dictionaries and loads a model pipeline that can process raw input features.

Therefore, the final exported `energy_pipeline.pkl` should contain the preprocessing steps together with the selected regression estimator, so inference applies preprocessing exactly once.

The preprocessing implementation and model pipeline must remain consistent with the project input contract.

---

## 6. Testing

The regression preprocessing tests are available in:

`tests/test_regression.py`

The tests cover:

- Temporal feature extraction.
- Missing and invalid date handling.
- Required feature validation.
- Train/test split dimensions.
- Scaling behavior.
- Training-only preprocessing fitting.
- Invalid split ratios.
- Missing target and feature handling.
- Chronological train/test separation.

