# Customer Churn Prediction

Supervised classification project that predicts whether a telecom customer will leave the company
(`Churn = Yes`) using the Telco Customer Churn dataset from Kaggle.
Three models are built, tuned with cross-validation and compared:
Logistic Regression, Support Vector Machine (SVM) and Decision Tree.

Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Project structure

```text
Customer-Churn-Prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   ├── 01_Data_Inspection_EDA.ipynb      # inspection, cleaning checks, EDA plots
│   └── 02_Data_Preprocessing.ipynb       # cleaning, split, outliers, pipelines, models, evaluation
├── outputs/                              # saved figures
├── requirements.txt
└── README.md
```

## How to run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Open the notebooks in VS Code (select the `.venv` kernel) and run the cells from top to bottom.
`02_Data_Preprocessing.ipynb` loads the raw CSV by itself and can be run independently.

## Method

1. **Cleaning:** `TotalCharges` converted to numeric; its 11 missing values belong to customers with
   `tenure = 0` and are set to 0; 22 duplicate rows (ignoring `customerID`) removed (7043 to 7021 rows).
2. **Split:** 80/20 train-test, `random_state=42`, `stratify=y` (churn rate about 26.4% in both sets).
3. **Outliers:** IQR rule on the training data only; none found in `tenure`, `MonthlyCharges`,
   `TotalCharges`, so all values are kept.
4. **Preprocessing:** `ColumnTransformer` inside each model pipeline. Numeric: median imputation and
   `StandardScaler`. Categorical (including `SeniorCitizen`): most-frequent imputation and
   `OneHotEncoder(handle_unknown="ignore")`. Fitted on training data only (inside each CV fold).
5. **Models:** Dummy baseline, Logistic Regression, SVM (RBF) and Decision Tree, each with and without
   `class_weight="balanced"`.
6. **Validation and tuning:** `StratifiedKFold(5, shuffle=True, random_state=42)`; `GridSearchCV`
   selecting by F1. The test set was used once, at the end.

## Results (test set, positive class = Churn)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (C=10, balanced) | 0.7381 | 0.5035 | 0.7823 | 0.6126 | 0.8398 | 0.6345 |
| SVM (RBF, C=1, balanced) | 0.7601 | 0.5325 | 0.7715 | 0.6301 | 0.8248 | 0.6105 |
| Decision Tree (depth 5, balanced) | 0.7445 | 0.5119 | 0.7527 | 0.6094 | 0.8270 | 0.6089 |

Differences in F1 and Precision between the models are within the noise of the 372 test churners.

## Recommendation

**Logistic Regression** is recommended: highest Recall, ROC-AUC and PR-AUC, the smallest gap between
training and test performance, and the most interpretable model. About half of its churn alerts are
false positives, so the decision threshold should be chosen from the cost of a retention action.
The most influential factors (month-to-month contract, fiber optic internet, short tenure) agree with the
EDA and with the Decision Tree. These are associations, not proof of causation.
