# Online Shoppers Purchase Prediction

A small supervised machine learning project that predicts whether an online shopping session results in a purchase (`Revenue`) using a decision tree classifier.

## Project contents

- `solution.ipynb` — data inspection, preprocessing, decision tree training, hyperparameter search, and evaluation.
- `shop_smart_ecommerce.csv` — dataset used by the notebook.

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- pandas
- scikit-learn
- matplotlib

Install the Python packages with:

```bash
pip install pandas scikit-learn matplotlib jupyter
```

## Run the notebook

1. Clone or download this repository.
2. Start Jupyter in the project directory:
   ```bash
   jupyter notebook
   ```
3. Open `solution.ipynb` and run the cells from top to bottom.

The notebook expects `shop_smart_ecommerce.csv` to be in the same directory as the notebook.

## Workflow

1. Inspect the data and check for missing values.
2. Convert `Weekend` and the `Revenue` target to integers.
3. One-hot encode `Month` and `VisitorType` with `pandas.get_dummies`.
4. Split the data into training and test sets.
5. Train a decision tree and use `GridSearchCV` with 5-fold cross-validation to tune `max_depth` and `min_samples_split` using F1 as the selection metric.
6. Evaluate the selected model using F1, a classification report, and a confusion matrix.

The F1 score can vary if the data split, estimator settings, or search grid changes. Use the final test set for evaluation after selecting settings through cross-validation.

## Notes

Before publishing the CSV, verify its source and license allow redistribution. Do not include course assignment PDFs, unrelated notebooks, or other files that are not needed to run this project.
