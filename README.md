# Credit Scoring Model

A machine learning classification project that predicts an individual's creditworthiness using past financial history. Built in Python with Scikit-learn on the UCI German Credit dataset.

## Objective
Predict whether a borrower is **Creditworthy (`1`)** or **Default Risk (`0`)** by comparing three classification algorithms:
- **Logistic Regression**
- **Decision Tree**
- **Random Forest**

## Dataset
- **Source:** [UCI Statlog (German Credit Data)](https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data)
- **Size:** 1,000 samples, 20 original features (expanded to 51 after feature engineering and one-hot encoding)
- **Target Balance:** 700 Creditworthy (`1`) / 300 Default Risk (`0`)

## Feature Engineering & Preprocessing
To capture stronger financial signals than raw columns alone, three engineered features were added:
- `credit_per_month` — `credit_amount / (duration_months + 1)`
- `credit_per_dependent` — `credit_amount / (num_dependents + 1)`
- `duration_to_age_ratio` — `duration_months / (age + 1)`

Categorical features were converted using one-hot encoding, split using a stratified 80/20 train-test split (`800` train / `200` test), and standardized with `StandardScaler` for Logistic Regression.

## Model Evaluation

| Model | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.XXXX | 0.XXXX | 0.XXXX | 0.XXXX |
| Decision Tree | 0.XXXX | 0.XXXX | 0.XXXX | 0.XXXX |
| Random Forest | 0.XXXX | 0.XXXX | 0.XXXX | 0.XXXX |

*Update the values above with your printed table from Step 4 in Colab.*

## Visualizations
The notebook generates:
- **ROC Curve Comparison** across all three models
- **Top 10 Most Important Features** (Random Forest)
- **Confusion Matrix** (Random Forest)

## How to Run
1. Open `credit_scoring_model.ipynb` in **Google Colab** or **Jupyter Notebook**.
2. Run all cells from top to bottom. No manual dataset download is required—the data loads directly from the UCI repository URL.

### Tech Stack
- Python, NumPy, Pandas, Matplotlib, Scikit-learn
