# 0. IMPORTS
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

#-------------------------------------------------------------------------------------------------------------

# Folder setup 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "loan_dataset_20000.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
OUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

TARGET = "loan_paid_back"
RANDOM_STATE = 42


def savefig(name):
    path = os.path.join(PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [saved plot] {path}")


#-------------------------------------------------------------------------------------------------------------
# 1. PROBLEM UNDERSTANDING
# 2. DATA UNDERSTANDING
print("\n")
print("2. DATA UNDERSTANDING")
print("\n")

df = pd.read_csv(DATA_PATH)

print(f"Shape of dataset: {df.shape[0]} rows x {df.shape[1]} columns\n")

print("Columns and data types:")

dtypes_df = df.dtypes.astype(str).reset_index()
dtypes_df.columns = ["column", "dtype"]
print(dtypes_df.to_string(index=False))




print("\nMissing values per column:")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
print(missing_df[missing_df["missing_count"] > 0] if missing.sum() > 0
      else "  -> No missing values found in any column.")




print("\nDescriptive statistics (numerical columns):")
desc = df.describe().T
print(desc.to_string())



print("\nClass distribution (target variable):")
class_counts = df[TARGET].value_counts()
class_pct = df[TARGET].value_counts(normalize=True).round(4) * 100
class_dist = pd.DataFrame({"count": class_counts, "percentage": class_pct})
print(class_dist)
print()





# 3. DATA PREPROCESSING
print()
print("3. DATA PREPROCESSING")
print()

df_proc = df.copy()


#3.1 Handle missing values
num_cols = df_proc.select_dtypes(include="number").columns.tolist()
num_cols.remove(TARGET)
cat_cols = [c for c in df_proc.columns if c not in num_cols + [TARGET]]

n_missing_before = df_proc.isnull().sum().sum()

for c in num_cols:
    if df_proc[c].isnull().any():
        df_proc[c] = df_proc[c].fillna(df_proc[c].median())

for c in cat_cols:
    if df_proc[c].isnull().any():
        df_proc[c] = df_proc[c].fillna(df_proc[c].mode()[0])

print(f"Missing values before imputation: {n_missing_before}")
print(f"Missing values after imputation : {df_proc.isnull().sum().sum()}")



#  3.2 Detect categorical and numerical features
print(f"\nNumerical features   ({len(num_cols)}): {num_cols}")
print()
print(f"Categorical features ({len(cat_cols)}): {cat_cols}")



# ---- 3.3 Outlier detection: IQR method + Z-score method -------------------
print("\nOutlier detection (numerical features):")
outlier_report = []
for c in num_cols:
    # IQR method
    q1, q3 = df_proc[c].quantile(0.25), df_proc[c].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_outliers = df_proc[(df_proc[c] < lower) | (df_proc[c] > upper)].shape[0]

    # Z-score method (|z| > 3)
    z_scores = np.abs(stats.zscore(df_proc[c]))
    z_outliers = int((z_scores > 3).sum())

    outlier_report.append({
        "feature": c, "iqr_outliers": iqr_outliers,
        "iqr_pct": round(iqr_outliers / len(df_proc) * 100, 2),
        "zscore_outliers": z_outliers,
        "zscore_pct": round(z_outliers / len(df_proc) * 100, 2),
    })

outlier_df = pd.DataFrame(outlier_report).sort_values("iqr_outliers", ascending=False)
print(outlier_df.to_string(index=False))
outlier_df.to_csv(os.path.join(OUT_DIR, "05_outlier_report.csv"), index=False)



print("\nApplying winsorization (capping at 1st/99th percentile) to numerical features...")
for c in num_cols:
    lower_cap = df_proc[c].quantile(0.01)
    upper_cap = df_proc[c].quantile(0.99)
    df_proc[c] = df_proc[c].clip(lower=lower_cap, upper=upper_cap)
print("Outlier capping complete.")

# ---- 3.4 One-Hot Encoding of categorical variables ------------------------
print(f"\nApplying One-Hot Encoding to categorical features: {cat_cols}")
df_encoded = pd.get_dummies(df_proc, columns=cat_cols, drop_first=True)
print(f"Shape after One-Hot Encoding: {df_encoded.shape}")

# Re-identify numerical columns to scale (categorical dummies are 0/1, left as-is)
features_to_scale = num_cols  # original numerical columns only



# ---- 3.5 Normalize numerical features: StandardScaler vs MinMaxScaler -----
print("\nComparing StandardScaler vs MinMaxScaler...")

X_all = df_encoded.drop(columns=[TARGET])
y_all = df_encoded[TARGET]

X_std = X_all.copy()
X_mm = X_all.copy()

std_scaler = StandardScaler()
mm_scaler = MinMaxScaler()

X_std[features_to_scale] = std_scaler.fit_transform(X_all[features_to_scale])
X_mm[features_to_scale] = mm_scaler.fit_transform(X_all[features_to_scale])

# Empirical comparison: quick 5-fold cross-validated Logistic Regression
# (a scale-sensitive model) using each scaling method, judged by F1-score.
lr_probe = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

cv_std = cross_val_score(lr_probe, X_std, y_all, cv=5, scoring="f1")
cv_mm = cross_val_score(lr_probe, X_mm, y_all, cv=5, scoring="f1")

print(f"  StandardScaler  -> mean CV F1 = {cv_std.mean():.4f} (+/- {cv_std.std():.4f})")
print(f"  MinMaxScaler    -> mean CV F1 = {cv_mm.mean():.4f} (+/- {cv_mm.std():.4f})")

scaler_comparison = pd.DataFrame({
    "scaler": ["StandardScaler", "MinMaxScaler"],
    "mean_cv_f1": [cv_std.mean(), cv_mm.mean()],
    "std_cv_f1": [cv_std.std(), cv_mm.std()],
})
scaler_comparison.to_csv(os.path.join(OUT_DIR, "06_scaler_comparison.csv"), index=False)

best_scaler_name = "StandardScaler" if cv_std.mean() >= cv_mm.mean() else "MinMaxScaler"
print(f"  -> Selected scaler for the main pipeline: {best_scaler_name}")

X_final = X_std if best_scaler_name == "StandardScaler" else X_mm


print()


# 4. TRAIN/TEST SPLIT
print()
print("4. TRAIN/TEST SPLIT")
print()

X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_all,
    test_size=0.20,
    random_state=RANDOM_STATE,
    shuffle=True,
    stratify=y_all,  
)
print(f"Training set: {X_train.shape[0]} rows, Test set: {X_test.shape[0]} rows")
print(f"Training class balance:\n{y_train.value_counts(normalize=True).round(3)}")
print()




# 5. MODEL TRAINING
print()
print("5. MODEL TRAINING")
print()

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
}

trained_models = {}
predictions = {}

for name, model in models.items():
    print(f"Training {name} ...")
    model.fit(X_train, y_train)
    trained_models[name] = model
    predictions[name] = model.predict(X_test)
print("All models trained.\n")




# 6. MODEL EVALUATION
print()
print("6. MODEL EVALUATION")
print()

results = []
conf_matrices = {}

for name, y_pred in predictions.items():
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    conf_matrices[name] = cm

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1 Score": f1,
    })

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(classification_report(y_test, y_pred, target_names=["Default(0)", "PaidBack(1)"]))

results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False).reset_index(drop=True)
print("\n=== MODEL COMPARISON TABLE (sorted by F1 Score) ===")
print(results_df.to_string(index=False))



# ==========================================================================
# 7. RESULT ANALYSIS
# ==========================================================================
print()
print("7. RESULT ANALYSIS")
print()

best_model_name = results_df.iloc[0]["Model"]
best_f1 = results_df.iloc[0]["F1 Score"]
print(f"Best performing model (by F1 Score): {best_model_name} (F1 = {best_f1:.4f})")
print(results_df.to_string(index=False))

print("\nPipeline complete. All tables saved to ./outputs and all plots saved to ./plots")

