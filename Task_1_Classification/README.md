# Iris Flower Classification

## Objective

Predict one of three Iris species from sepal and petal measurements. Compare Logistic Regression and a Decision Tree on a held-out test set.

## Files and data

- [iris_classification.ipynb](iris_classification.ipynb) contains the analysis and visualizations.
- `iris.csv` is required in the same folder. It is not included in this repository. Use the matching Iris CSV with a `species` column and numeric measurement columns including `petal_length` and `petal_width`. Species labels should be `setosa`, `versicolor` and `virginica`.

## Method

1. Inspect dimensions, missing values, class counts and feature distributions.
2. Explore relationships with a Seaborn pairplot.
3. Split 80/20 with stratification and random seed 42.
4. Fit StandardScaler on training data and transform the test data with the fitted scaler.
5. Train Logistic Regression and a Decision Tree.
6. Compare accuracy, macro precision, recall and F1, then plot confusion matrices.
7. Train separate two-feature models to visualize decision boundaries using petal length and width.

## Results

The notebook reports 28 of 30 correct predictions for both models, or 93.33% accuracy. Review the notebook's classification reports for per-class metrics. The small test set limits conclusions about differences between models. The boundary plots use separate two-feature models.

## Run

From this folder, install dependencies and launch Jupyter.

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn notebook
jupyter notebook
```

Place `iris.csv` here and run the notebook from top to bottom.
