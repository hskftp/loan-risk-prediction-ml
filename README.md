# Loan Risk Prediction - AI Project

This project uses Machine Learning to predict whether a customer will pay back their loan (`loan_paid_back`) or default, based on historical and financial data.

## 📊 Dataset Overview
- **Size:** 20,000 rows x 22 columns
- **Target Variable:** `loan_paid_back` (1 = Paid Back, 0 = Default)
- **Class Balance:** ~80% Paid Back, ~20% Default

## 🛠️ Project Pipeline
1. **Data Understanding:** Checking shapes, data types, missing values, and descriptive statistics.
2. **Preprocessing:**
   - Handling missing values using **Median** (numerical) and **Mode** (categorical).
   - Outlier detection via **IQR** and **Z-score** methods.
   - Outlier capping using **Winsorization** (1st and 99th percentiles).
   - Category encoding using **One-Hot Encoding** (with `drop_first=True`).
   - Feature Scaling comparison between `StandardScaler` and `MinMaxScaler` using 5-Fold Cross Validation.
3. **Model Training:** Training 4 baseline models:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Support Vector Machine (SVM)
4. **Evaluation:** Comparing models based on Accuracy, Precision, Recall, and **F1-Score**.

## 🚀 How to Run the Project

### 1. Install Dependencies
Open your terminal in the project directory and run:
```bash
py -m pip install -r requirements.txt

Execute the python script using:
py p.py