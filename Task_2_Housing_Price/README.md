# California House Value Regression

## Objective

Predict `median_house_value` and compare ordinary least squares (OLS), Ridge and Lasso regression using RMSE, MAE and R².

## Files and data

- [house_price_regression.ipynb](house_price_regression.ipynb) contains the analysis.
- `housing.csv` is required in the same folder and is not included here. The notebook expects California housing data with columns such as `median_income`, `total_rooms`, `total_bedrooms`, `households`, `population`, `housing_median_age`, `ocean_proximity` and `median_house_value`.

## Method

1. Inspect missing values and correlations.
2. Create room and population ratios plus income interaction features.
3. Split into training and test sets using seed 42.
4. Impute numeric missing values, scale numeric features and encode ocean proximity.
5. Inspect variance inflation factors (VIF) for multicollinearity.
6. Fit OLS and tune Ridge and Lasso alpha with five-fold cross-validation using RMSE.
7. Compare held-out RMSE, MAE and R². Inspect coefficients, predicted versus actual values and residual plots.

## Results

The notebook reports the following test scores.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| OLS | 68,845 | 49,459 | 0.6383 |
| Ridge | 68,935 | 49,437 | 0.6374 |
| Lasso | 68,933 | 49,435 | 0.6374 |

The reported differences are small. The notebook discusses the effect of capped target values and suggests exploring transformations and tree models.

## Run

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn notebook
jupyter notebook
```

Place `housing.csv` here and run all cells. Grid search can take time.
