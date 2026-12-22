# Datheon Machine Learning & Data Science Internship

Three educational projects covering multiclass classification, regularized regression and binary classification.

## Projects

| Folder | Notebook | Methods |
|---|---|---|
| Task_1_Classification | iris.ipynb | Logistic regression, decision tree |
| Task_2_Housing_Price | california.ipynb | OLS, Ridge, Lasso |
| Task_3_Customer_Churn | churn.ipynb | Random Forest, XGBoost |

## Run locally

Use Python 3.12. Create and activate a virtual environment, then run:

    python -m pip install -r requirements.txt
    jupyter notebook

Open each notebook and run all cells in order. Housing and churn require internet on first run. Iris is bundled with scikit-learn.

## Architecture

Each notebook loads data, splits training and test sets, fits preprocessing and models on training data, and evaluates held-out predictions. Charts and metric tables document results.

## Data sources

- Iris and California Housing via scikit-learn datasets.
- Telecom churn: https://github.com/IBM/telco-customer-churn-on-icp4d
