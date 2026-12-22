# Telco Customer Churn Prediction

## Objective

Predict whether a customer will leave a telecom service. Compare Random Forest and XGBoost using ROC-AUC and examine the trade-off between churn recall and precision.

## Files and data

- [churn_prediction.ipynb](churn_prediction.ipynb) contains the modeling workflow.
- `Telco-Customer-Churn.csv` is required in the same folder and is not included here. The notebook expects columns including `customerID`, `Churn`, `tenure`, `MonthlyCharges`, `TotalCharges` and categorical service information.
- The [IBM sample repository](https://github.com/IBM/telco-customer-churn-on-icp4d) provides telecom churn data. Check column names against the notebook before running.

## Method

1. Convert TotalCharges to numeric and inspect missing values and class balance.
2. Make a stratified 80/20 split with seed 42.
3. One-hot encode categorical features in a pipeline.
4. Compare SMOTE and class weighting for Random Forest and XGBoost using stratified five-fold cross-validation.
5. Select by cross-validation ROC-AUC and report held-out performance.
6. Plot ROC curves and a confusion matrix, then examine feature and permutation importance.

## Results

The notebook's saved output reports XGBoost with scale_pos_weight as the selected model.

| Metric | Reported value |
|---|---:|
| Cross-validation ROC-AUC | 0.850 |
| Test ROC-AUC | 0.844 |
| Churn recall | 0.799 |
| Churn precision | 0.506 |

The reported test AUC exceeds the 0.80 target. Precision indicates that some flagged customers did not churn.

## Run

```bash
python -m pip install numpy pandas matplotlib scikit-learn imbalanced-learn xgboost notebook
jupyter notebook
```

Place the CSV here and run all cells. Cross-validation and permutation importance may take substantial time.
