# Credit Scoring Model (CodeAlpha Task 1)
# Goal: predict if a person will be 90+ days late on a payment in the next 2 years.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Step 1: Load the data from the same folder as this script
from pathlib import Path
data = pd.read_csv(Path(__file__).parent / "cs-training.csv", index_col=0)

# Step 2: Separate the inputs (X) and the answer (y)
X = data.drop(columns="SeriousDlqin2yrs")
y = data["SeriousDlqin2yrs"]          # 1 = risky, 0 = safe

# Step 3: Split the data: 80% to learn from, 20% to test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Step 4: Clean the data and create new features
middle_values = X_train.median()          # used to fill blank cells
upper_limits = X_train.quantile(0.99)     # used to cap extreme values

def prepare(df):
    df = df.fillna(middle_values)
    df = df.clip(upper=upper_limits, axis=1)

    # Feature engineering: two new, more useful columns
    df["TotalLatePayments"] = (df["NumberOfTime30-59DaysPastDueNotWorse"]
                               + df["NumberOfTime60-89DaysPastDueNotWorse"]
                               + df["NumberOfTimes90DaysLate"])
    df["IncomePerPerson"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    return df

X_train = prepare(X_train)
X_test = prepare(X_test)

# Step 5: Create three models
# "balanced" gives more importance to risky people, because they are rare
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced")),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        max_depth=8, class_weight="balanced", random_state=42),
}

# Step 6: Train and test each model
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)             # answer: 0 or 1
    risk_score = model.predict_proba(X_test)[:, 1]  # score: 0 to 1

    results.append({
        "Model": name,
        "Precision": precision_score(y_test, predicted),
        "Recall": recall_score(y_test, predicted),
        "F1-Score": f1_score(y_test, predicted),
        "ROC-AUC": roc_auc_score(y_test, risk_score),
    })

print(pd.DataFrame(results).round(3).to_string(index=False))

# Step 7: Check a new person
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

score = models["Random Forest"].predict_proba(prepare(new_person))[0, 1]
print("\nNew person's risk score:", round(score, 2))
print("Decision:", "High risk" if score >= 0.5 else "Low risk")

# Dataset: "Give Me Some Credit" (Kaggle)
# https://www.kaggle.com/competitions/GiveMeSomeCredit
