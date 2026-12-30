# Credit Scoring Model (CodeAlpha Task 1)

Predicts whether a person is likely to be 90+ days late on a payment in the next 2 years, using their financial history.

## Steps
1. Load the data (150,000 people)
2. Split into 80% training and 20% testing
3. Fill blank values with the median and cap extreme values
4. Create two new features: total late payments and income per person
5. Train Logistic Regression, Decision Tree and Random Forest
6. Compare them using Precision, Recall, F1-Score and ROC-AUC

## Results (test data)
| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.220 | 0.750 | 0.340 | 0.861 |
| Decision Tree | 0.192 | 0.799 | 0.309 | 0.854 |
| Random Forest | 0.223 | 0.770 | 0.346 | 0.866 |

Random Forest has the best ROC-AUC. Precision is low because only about 7% of people are risky, and the models are set to catch as many of them as possible.

## How to run
Download `cs-training.csv` from the dataset page and keep it in the same folder.

    pip install pandas scikit-learn
    python credit_scoring.py

## Dataset
"Give Me Some Credit", Kaggle: https://www.kaggle.com/competitions/GiveMeSomeCredit
