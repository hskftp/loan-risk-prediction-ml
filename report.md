# Loan Approval Prediction Using Machine Learning
### A Complete Supervised Classification Project

**Dataset:** `loan_dataset_20000.csv` (20,000 records, 22 attributes)
**Task type:** Binary Classification
**Tools:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, SciPy

---

## 1. Introduction

Credit risk assessment is one of the most consequential decisions a financial institution makes: approving a loan to a borrower who later defaults causes direct financial loss, while rejecting a creditworthy applicant causes lost business and reduces financial inclusion. This project builds, evaluates, and compares several supervised machine learning classifiers that predict whether a loan applicant will repay a loan in full, using a dataset of 20,000 historical loan records. The project follows the standard applied machine learning workflow: problem framing, data understanding, preprocessing, model training, evaluation, and result interpretation, and is structured so that every reported number is reproducible from the accompanying Python script (`loan_approval_ml_pipeline.py`).

## 2. Problem Understanding

### 2.1 Business Problem

A lending company wants to automate part of its underwriting process by predicting, **before** a loan is disbursed, whether the applicant is likely to fully repay it. A reliable predictive model allows the company to:

- Flag high-risk applications for manual review or rejection, reducing default losses.
- Approve low-risk applications faster, improving customer experience.
- Support fair, consistent, and data-driven lending decisions rather than relying purely on manual judgment.

### 2.2 Target Variable

The target (label) is **`loan_paid_back`**, a binary variable:

| Value | Meaning |
|---|---|
| `1` | The loan was fully paid back |
| `0` | The loan was **not** paid back (default) |

The dataset is **imbalanced**: 79.99% of loans were repaid (`1`) and 20.01% defaulted (`0`). This imbalance is taken into account when interpreting evaluation metrics (accuracy alone can be misleading on imbalanced data).

### 2.3 Input Features

The remaining 21 columns are used as predictors, grouped conceptually as follows:

| Category | Features |
|---|---|
| Demographic | `age`, `gender`, `marital_status`, `education_level` |
| Income / Affordability | `annual_income`, `monthly_income`, `debt_to_income_ratio`, `employment_status` |
| Credit Profile | `credit_score`, `num_of_open_accounts`, `total_credit_limit`, `current_balance`, `delinquency_history`, `public_records`, `num_of_delinquencies` |
| Loan-Specific | `loan_amount`, `loan_purpose`, `interest_rate`, `loan_term`, `installment`, `grade_subgrade` |

## 3. Data Understanding

The dataset was loaded with pandas and inspected before any modification.

**Shape:** 20,000 rows × 22 columns.

**Data types:** 16 numerical columns (`int64`/`float64`) and 6 categorical (text) columns: `gender`, `marital_status`, `education_level`, `employment_status`, `loan_purpose`, and `grade_subgrade` (a 30-level credit-grade code such as `A1`…`G5`).

**Missing values:** A full null-value scan across all 22 columns found **zero missing values**. The dataset is complete as delivered.

**Descriptive statistics** (selected highlights from the full statistics table, `outputs/03_descriptive_statistics.csv`):

| Feature | Mean | Std | Min | Max |
|---|---|---|---|---|
| age | 48.0 | ~14 | 18 | 75 |
| annual_income | 43,549.6 | wide spread | low | 400,000 |
| credit_score | 679.3 | ~88 | ~350 | 850 |
| debt_to_income_ratio | 0.177 | ~0.09 | ~0 | 0.667 |
| loan_amount | 15,129.3 | wide spread | 500 | 49,039.7 |
| interest_rate | 12.40% | ~3.5 | low | 22.51% |

**Class distribution:**

| Class | Count | Percentage |
|---|---|---|
| 1 — Paid Back | 15,998 | 79.99% |
| 0 — Default | 4,002 | 20.01% |

![Class Distribution](plots/01_class_distribution.png)

The roughly 4:1 imbalance means a naive model that always predicts "paid back" would already score ~80% accuracy — this is why **Precision, Recall, and F1-score** (not accuracy alone) are emphasized in the evaluation stage.

A correlation heatmap of the numerical features was also produced to inspect linear relationships and multicollinearity risk before modeling:

![Correlation Heatmap](plots/02_correlation_heatmap.png)

No pair of features showed extreme (|r| > 0.9) correlation, so no features were dropped purely on collinearity grounds.

## 4. Data Preprocessing

### 4.1 Missing Value Handling

Although this dataset contained no missing values, the pipeline implements a general-purpose imputation step for robustness on future/dirtier data: numerical columns are filled with the **column median** (robust to skew/outliers) and categorical columns with the **column mode**. This step ran with zero effect here but documents best practice and keeps the pipeline reusable.

### 4.2 Feature Type Detection

Features were automatically split into:

- **15 numerical features:** `age`, `annual_income`, `monthly_income`, `debt_to_income_ratio`, `credit_score`, `loan_amount`, `interest_rate`, `loan_term`, `installment`, `num_of_open_accounts`, `total_credit_limit`, `current_balance`, `delinquency_history`, `public_records`, `num_of_delinquencies`.
- **6 categorical features:** `gender`, `marital_status`, `education_level`, `employment_status`, `loan_purpose`, `grade_subgrade`.

### 4.3 Outlier Detection (IQR and Z-Score)

Both the **IQR method** (1.5×IQR fences) and the **Z-score method** (|z| > 3) were applied to every numerical feature. The full results are below:

| Feature | IQR Outliers | IQR % | Z-Score Outliers | Z-Score % |
|---|---|---|---|---|
| current_balance | 1,015 | 5.08% | 362 | 1.81% |
| public_records | 1,003 | 5.01% | 1,003 | 5.01% |
| total_credit_limit | 950 | 4.75% | 346 | 1.73% |
| monthly_income | 924 | 4.62% | 326 | 1.63% |
| annual_income | 924 | 4.62% | 326 | 1.63% |
| num_of_delinquencies | 364 | 1.82% | 121 | 0.60% |
| num_of_open_accounts | 283 | 1.42% | 126 | 0.63% |
| debt_to_income_ratio | 262 | 1.31% | 121 | 0.60% |
| installment | 150 | 0.75% | 80 | 0.40% |
| delinquency_history | 142 | 0.71% | 142 | 0.71% |
| interest_rate | 141 | 0.70% | 48 | 0.24% |
| loan_amount | 76 | 0.38% | 38 | 0.19% |
| credit_score | 74 | 0.37% | 34 | 0.17% |
| age | 0 | 0.00% | 0 | 0.00% |
| loan_term | 0 | 0.00% | 0 | 0.00% |

![Outlier Boxplots](plots/03_outlier_boxplots.png)

**Findings:** The IQR method consistently flags more points than the Z-score method because IQR is based on quartiles and is more sensitive on right-skewed financial variables (income, balances), while Z-score assumes a roughly normal distribution and only flags the most extreme tail. The two methods agree on which features are most affected: `current_balance`, `public_records`, `total_credit_limit`, and the income variables. `age` and `loan_term` have no detected outliers in either method, indicating well-bounded, evenly distributed values.

**Decision:** These "outliers" are realistic values (a small share of genuinely high-income, high-balance, or high-public-record applicants), not data-entry errors, so rows were **not deleted** — doing so would shrink the training set and could bias the model against legitimate high-value applicants. Instead, extreme values were **winsorized** (capped at the 1st and 99th percentiles) for every numerical column. This limits the leverage of extreme values on scale-sensitive models (Logistic Regression, SVM) while keeping all 20,000 records and the original class balance intact.

### 4.4 One-Hot Encoding

The 6 categorical columns were converted to numerical dummy variables using **One-Hot Encoding** (`pd.get_dummies`, `drop_first=True` to avoid the dummy-variable trap / perfect multicollinearity). This expanded the feature space from 21 raw predictors to **64 model-ready features** (the large jump is mainly due to `grade_subgrade`, which has 30 unique levels).

### 4.5 Feature Scaling: StandardScaler vs. MinMaxScaler

Both scalers were fitted on the numerical features, and compared **empirically** rather than just by definition: a 5-fold cross-validated Logistic Regression (a model that is sensitive to feature scale) was trained on each scaled version of the data and judged by mean F1-score.

| Scaler | Mean CV F1-Score | Std Dev |
|---|---|---|
| StandardScaler | 0.9322 | 0.0018 |
| **MinMaxScaler** | **0.9323** | 0.0016 |

![Scaling Comparison](plots/04_scaling_comparison.png)

**Choice:** The two scalers performed almost identically on this dataset (the difference, 0.0001 F1, is within noise), which is expected since both are monotonic linear transformations of the same underlying values. **MinMaxScaler** was selected for the main pipeline because it produced a marginally higher mean F1 and bounds every feature to a fixed `[0, 1]` range, which is convenient given several already-bounded variables in this dataset (e.g., `credit_score`, `debt_to_income_ratio`) and works well with the wide variety of model types used later (tree-based models are scale-invariant, but Logistic Regression and SVM both benefit from bounded, comparable feature ranges).

## 5. Train/Test Split

The fully preprocessed feature matrix (64 columns) and target vector were split using:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_all,
    test_size=0.20,
    random_state=42,
    shuffle=True,
    stratify=y_all,
)
```

- **80% training / 20% testing** as required.
- `random_state=42` for full reproducibility.
- `shuffle=True` to remove any ordering bias in the raw file.
- `stratify=y_all` was added (a standard best practice on imbalanced data) so that the 80/20 class ratio is preserved in *both* the training set (16,000 rows) and the test set (4,000 rows), preventing the test set from accidentally over- or under-representing defaults.

## 6. Model Training

Four classifiers, representing different learning paradigms (linear, single-tree, ensemble-of-trees, and margin-based), were trained on the identical training set:

| Model | Algorithm Family | Key Configuration |
|---|---|---|
| Logistic Regression | Linear model | `max_iter=1000` |
| Decision Tree | Single tree | default scikit-learn settings |
| Random Forest | Bagged tree ensemble | `n_estimators=200` |
| SVM (Support Vector Machine) | Margin-based / kernel | RBF kernel, `probability=True` |

All models used `random_state=42` for reproducibility.

## 7. Model Evaluation

Each model was evaluated on the same held-out 4,000-row test set using **Accuracy, Precision, Recall, F1-score**, and the **Confusion Matrix**. Precision/Recall/F1 are reported for the positive class (`1` = loan paid back).

### 7.1 Per-Model Results

**Logistic Regression**
- Accuracy: 0.8878 | Precision: 0.9007 | Recall: 0.9663 | F1: 0.9323
- Confusion Matrix: `[[459, 341], [108, 3092]]`

**Decision Tree**
- Accuracy: 0.8353 | Precision: 0.8999 | Recall: 0.8934 | F1: 0.8967
- Confusion Matrix: `[[482, 318], [341, 2859]]`

**Random Forest**
- Accuracy: 0.8998 | Precision: 0.8943 | Recall: 0.9919 | F1: 0.9406
- Confusion Matrix: `[[425, 375], [26, 3174]]`

**SVM**
- Accuracy: 0.8913 | Precision: 0.8940 | Recall: 0.9803 | F1: 0.9352
- Confusion Matrix: `[[428, 372], [63, 3137]]`

*(Confusion matrix layout: rows = actual [Default, PaidBack], columns = predicted [Default, PaidBack])*

![Confusion Matrices](plots/06_confusion_matrices.png)

### 7.2 Comparison Table

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Random Forest** | **0.8998** | 0.8943 | **0.9919** | **0.9406** |
| SVM | 0.8913 | 0.8940 | 0.9803 | 0.9352 |
| Logistic Regression | 0.8878 | **0.9007** | 0.9663 | 0.9323 |
| Decision Tree | 0.8353 | 0.8999 | 0.8934 | 0.8967 |

![Model Metrics Comparison](plots/05_model_metrics_comparison.png)

### 7.3 ROC Curves

ROC curves were generated for all four models to visualize the trade-off between true-positive rate and false-positive rate across thresholds:

![ROC Curves](plots/07_roc_curves.png)

### 7.4 Feature Importance (Random Forest)

The Random Forest's built-in feature importances highlight which inputs the best model relies on most:

![Feature Importance](plots/08_feature_importance_rf.png)

`employment_status_Unemployed` is by far the strongest single predictor, followed by `debt_to_income_ratio` and `credit_score` — consistent with real-world lending intuition: unemployed applicants, high debt burdens, and low credit scores all elevate default risk.

## 8. Result Analysis

### 8.1 Ranking

Ranked by **F1-score** (the most informative single metric on this imbalanced, positive-class-majority dataset):

1. **Random Forest — F1 = 0.9406 (best)**
2. SVM — F1 = 0.9352
3. Logistic Regression — F1 = 0.9323
4. Decision Tree — F1 = 0.8967 (worst)

### 8.2 Why Random Forest Performed Best

- **Ensemble averaging reduces variance.** A single Decision Tree easily overfits the training data (it had the *lowest* test accuracy and F1 of all four models, despite being the most flexible single model), because it memorizes noise in individual splits. Random Forest trains 200 such trees on bootstrapped samples and random feature subsets, then averages their votes — this cancels out individual trees' overfitting and yields a much more stable, generalizable model.
- **Captures non-linear relationships and interactions** between features (e.g., the interaction between `debt_to_income_ratio` and `employment_status`) that Logistic Regression, being a linear model, cannot represent directly.
- **Robust to the remaining outliers and feature scale** — tree-based splits depend only on feature *order*, not magnitude, so the winsorization/scaling choices made earlier have little effect on Random Forest, unlike SVM and Logistic Regression which are scale-sensitive.
- **Highest recall on the positive class (0.9919)** combined with competitive precision (0.8943) gives it the best balance, which is reflected directly in its top F1-score.

### 8.3 Why the Other Models Trailed

- **SVM** performed close to Random Forest (F1 = 0.9352) because the RBF kernel can also model non-linear decision boundaries, but it is more sensitive to the class imbalance and to the chosen scaling, and is computationally more expensive to tune.
- **Logistic Regression** is a strong, interpretable baseline (highest single-class precision at 0.9007) but, being linear, cannot capture interaction effects between features — it essentially draws one smooth boundary through a 64-dimensional space.
- **Decision Tree** had the weakest, most variable performance: a single unpruned tree fits the training data almost perfectly but generalizes the worst, which is the textbook bias-variance trade-off that motivates ensemble methods like Random Forest in the first place.

### 8.4 Business Implication

All models recover the *majority* class (paid-back loans) very well (recall ≥ 0.89 for all), but recall on the *minority* class (actual defaults) is comparatively weaker for every model (e.g., Random Forest only catches 425 of 800 actual defaults, ≈53%). For a real deployment, the company would likely want to: (a) use class-weighting or resampling (e.g., SMOTE) to push recall on defaults higher, and/or (b) tune the classification threshold instead of using the default 0.5 cutoff, accepting more false positives (loans flagged as risky that would have actually been repaid) in exchange for catching more true defaults — a business decision that should be made jointly with the risk team based on the relative cost of a missed default versus a lost good customer.

## 9. Conclusion

This project implemented a complete, reproducible machine learning pipeline to predict loan repayment outcomes from 20,000 historical loan applications. After thorough data understanding (confirming a clean dataset with no missing values but a 4:1 class imbalance), preprocessing (outlier detection via IQR and Z-score with winsorization, one-hot encoding of 6 categorical features, and an empirical comparison of StandardScaler versus MinMaxScaler), and training four distinct classifiers on an 80/20 stratified split, **Random Forest emerged as the best-performing model** with an F1-score of 0.9406 and accuracy of 89.98%, outperforming SVM, Logistic Regression, and a single Decision Tree. The result is consistent with machine learning theory: ensemble methods that average many high-variance learners typically generalize better than any single learner. Future work could explore hyperparameter tuning (e.g., `GridSearchCV` on Random Forest depth/estimators), class-imbalance techniques (SMOTE, class weighting), and gradient-boosted models (XGBoost/LightGBM) to further close the gap on default-class recall.

## 10. Reproducibility

All code, the exact dataset used, generated plots, and result tables are included alongside this report:

```
loan_approval_project/
├── loan_dataset_20000.csv          # original dataset
├── loan_approval_ml_pipeline.py    # full, commented pipeline (run this to reproduce)
├── report.md                       # this report
├── plots/                          # all 8 generated figures (PNG)
└── outputs/                        # all 8 generated result tables (CSV)
```

Run with: `python loan_approval_ml_pipeline.py` (requires `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `scipy`).