import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def savefig(name):
    path = os.path.join(PLOTS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("saved:", path)


# ---- 1) Class distribution ----
labels = ["Default (0)", "Paid Back (1)"]
counts = [4002, 15998]

plt.figure(figsize=(5, 4))
bars = plt.bar(labels, counts, color=["#E76F51", "#2A9D8F"])
plt.title("Class Distribution of Target Variable")
for b in bars:
    plt.text(b.get_x() + b.get_width() / 2, b.get_height(), str(int(b.get_height())),
              ha="center", va="bottom")
savefig("01_class_distribution.png")


# ---- 2) Outlier percentage per feature (IQR method) ----
outlier_data = {
    "feature": ["current_balance", "public_records", "total_credit_limit", "monthly_income",
                "annual_income", "num_of_delinquencies", "num_of_open_accounts",
                "debt_to_income_ratio", "installment", "delinquency_history",
                "interest_rate", "loan_amount", "credit_score", "age", "loan_term"],
    "iqr_pct": [5.08, 5.01, 4.75, 4.62, 4.62, 1.82, 1.42, 1.31, 0.75, 0.71,
                0.70, 0.38, 0.37, 0.00, 0.00],
}
df_out = pd.DataFrame(outlier_data).sort_values("iqr_pct", ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(df_out["feature"], df_out["iqr_pct"], color="#457B9D")
plt.xlabel("Outlier percentage (IQR method)")
plt.title("Outliers per Feature (IQR Method)")
savefig("02_outlier_percentage.png")


# ---- 3) Scaler comparison (StandardScaler vs MinMaxScaler) ----
scalers = ["StandardScaler", "MinMaxScaler"]
f1_scores = [0.9322, 0.9323]

plt.figure(figsize=(5, 4))
bars = plt.bar(scalers, f1_scores, color=["#6C757D", "#E9C46A"])
plt.ylim(0.90, 0.94)
plt.title("Scaler Comparison (mean CV F1 Score)")
for b, v in zip(bars, f1_scores):
    plt.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom")
savefig("03_scaler_comparison.png")


# ---- 4) Model comparison across metrics ----
models_metrics = {
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest", "SVM"],
    "Accuracy": [0.8878, 0.8353, 0.8998, 0.8912],
    "Precision": [0.9007, 0.8999, 0.8943, 0.8940],
    "Recall": [0.9663, 0.8934, 0.9919, 0.9803],
    "F1 Score": [0.9323, 0.8967, 0.9406, 0.9352],
}
df_m = pd.DataFrame(models_metrics)
df_melt = df_m.melt(id_vars="Model", var_name="Metric", value_name="Score")

plt.figure(figsize=(10, 6))
sns.barplot(data=df_melt, x="Model", y="Score", hue="Metric")
plt.ylim(0, 1.05)
plt.title("Model Comparison Across Evaluation Metrics")
plt.legend(loc="lower right")
savefig("04_model_metrics_comparison.png")


# ---- 5) Confusion matrices for all models ----
cms = {
    "Logistic Regression": np.array([[459, 341], [108, 3092]]),
    "Decision Tree": np.array([[482, 318], [341, 2859]]),
    "Random Forest": np.array([[425, 375], [26, 3174]]),
    "SVM": np.array([[428, 372], [63, 3137]]),
}

fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (name, cm) in zip(axes.flatten(), cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Default", "PaidBack"], yticklabels=["Default", "PaidBack"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices - All Models")
savefig("05_confusion_matrices.png")


# ---- 6) Best model highlight (F1 Score ranking) ----
df_rank = df_m.sort_values("F1 Score", ascending=True)
colors = ["#2A9D8F" if m == "Random Forest" else "#A8DADC" for m in df_rank["Model"]]

plt.figure(figsize=(7, 4))
bars = plt.barh(df_rank["Model"], df_rank["F1 Score"], color=colors)
plt.xlim(0.85, 0.96)
plt.title("Models Ranked by F1 Score (Best: Random Forest)")
for b, v in zip(bars, df_rank["F1 Score"]):
    plt.text(v, b.get_y() + b.get_height() / 2, f" {v:.4f}", va="center")
savefig("06_best_model_ranking.png")

print("All plots created in ./plots")