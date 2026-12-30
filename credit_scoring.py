# Credit Scoring Model (Task 1)

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Load the data from the same folder as this script
data = pd.read_csv(Path(__file__).parent / "cs-training.csv", index_col=0)

# Separate the inputs (X) and the answer (y)
X = data.drop(columns="SeriousDlqin2yrs")
y = data["SeriousDlqin2yrs"]          # 1 = risky, 0 = safe

# Split the data: 80% to learn from, 20% to test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Clean the data
middle_values = X_train.median()          # used to fill blank cells
upper_limits = X_train.quantile(0.99)     # used to cap extreme values

def clean(df):
    df = df.fillna(middle_values)
    return df.clip(upper=upper_limits, axis=1)

# Feature engineering (create more useful columns)
late_30 = "NumberOfTime30-59DaysPastDueNotWorse"
late_60 = "NumberOfTime60-89DaysPastDueNotWorse"
late_90 = "NumberOfTimes90DaysLate"

def add_features(original):
    df = clean(original)

    # A) Payment history
    df["TotalLatePayments"] = df[late_30] + df[late_60] + df[late_90]
    df["LateScore"] = df[late_30] + 2 * df[late_60] + 3 * df[late_90]  # longer delay, more points
    df["EverLate"] = (df["TotalLatePayments"] > 0).astype(int)
    df["LatePerCreditLine"] = df["TotalLatePayments"] / (df["NumberOfOpenCreditLinesAndLoans"] + 1)

    # B) Income and debt
    # When income is missing or 0, "DebtRatio" holds the debt amount, not a ratio
    no_income = original["MonthlyIncome"].isna() | (original["MonthlyIncome"] == 0)
    debt = original["DebtRatio"] * original["MonthlyIncome"]
    debt = debt.mask(no_income, original["DebtRatio"])

    df["IncomeMissing"] = no_income.astype(int)
    df["MonthlyDebt"] = debt.clip(upper=upper_limits["MonthlyIncome"])
    df["MoneyLeft"] = (df["MonthlyIncome"] - df["MonthlyDebt"]).mask(no_income, 0)
    df["IncomePerPerson"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    df["DebtRatio"] = df["DebtRatio"].mask(no_income, 0)

    # C) Credit card use
    df["HighCreditUse"] = (df["RevolvingUtilizationOfUnsecuredLines"] > 0.9).astype(int)
    return df

X_train_old, X_test_old = clean(X_train), clean(X_test)                # original columns
X_train_new, X_test_new = add_features(X_train), add_features(X_test)  # with new features

# Create three models
# "balanced" gives more importance to risky people, because they are rare
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        max_depth=8, class_weight="balanced", random_state=42),
}

# Train and test each model, before and after feature engineering
results = []
for name, model in models.items():
    model.fit(X_train_old, y_train)
    auc_before = roc_auc_score(y_test, model.predict_proba(X_test_old)[:, 1])

    model.fit(X_train_new, y_train)
    predicted = model.predict(X_test_new)             # answer: 0 or 1
    risk_score = model.predict_proba(X_test_new)[:, 1]  # score: 0 to 1

    results.append({
        "Model": name,
        "Precision": precision_score(y_test, predicted),
        "Recall": recall_score(y_test, predicted),
        "F1-Score": f1_score(y_test, predicted),
        "AUC before": auc_before,
        "AUC after": roc_auc_score(y_test, risk_score),
    })

print(pd.DataFrame(results).round(3).to_string(index=False))

# See which columns the Random Forest used the most
importance = pd.Series(models["Random Forest"].feature_importances_, index=X_train_new.columns)
print("\nTop 8 most useful columns:")
print(importance.sort_values(ascending=False).head(8).round(3).to_string())

# Check a new person
new_person = pd.DataFrame([{
    "RevolvingUtilizationOfUnsecuredLines": 0.9,   # 90% of credit limit used
    "age": 30,
    "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.6,                              # debt is 60% of income
    "MonthlyIncome": 3000,
    "NumberOfOpenCreditLinesAndLoans": 5,
    "NumberOfTimes90DaysLate": 1,
    "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2,
}])

score = models["Random Forest"].predict_proba(add_features(new_person))[0, 1]
print("\nNew person's risk score:", round(score, 2))
print("Decision:", "High risk" if score >= 0.5 else "Low risk")