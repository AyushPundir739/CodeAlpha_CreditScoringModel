# Credit Scoring Model (CodeAlpha Task 1)

Predicts whether a person is likely to be 90+ days late on a payment in the next 2 years, using their financial history.

## Steps
1. Load the data (150,000 people)
2. Split into 80% training and 20% testing
3. Fill blank values with the median and cap extreme values
4. Feature engineering
5. Train Logistic Regression, Decision Tree and Random Forest
6. Compare them using Precision, Recall, F1-Score and ROC-AUC

## Feature engineering
- **Payment history:** total late payments, a late score (longer delays count more), ever late, late payments per credit line
- **Income and debt:** income-missing flag, monthly debt, money left after debt, income per person
- **Credit use:** flag for using more than 90% of the credit limit
- **Data fix:** when income is missing or 0, the DebtRatio column holds a debt amount, so it is moved to monthly debt

## Results (test data)
| Model | Precision | Recall | F1-Score | ROC-AUC before | ROC-AUC after |
|---|---|---|---|---|---|
| Logistic Regression | 0.219 | 0.766 | 0.341 | 0.861 | 0.864 |
| Decision Tree | 0.202 | 0.779 | 0.321 | 0.848 | 0.856 |
| Random Forest | 0.230 | 0.763 | 0.353 | 0.866 | 0.866 |

"Before" uses only the cleaned original columns. The gain is small for Random Forest, but the new late-payment features are among the columns it uses most. Precision is low because only about 7% of people are risky, and the models are set to catch as many of them as possible.

## How to run
Download `cs-training.csv` from the dataset page and keep it in the same folder.

    pip install pandas scikit-learn
    python credit_scoring.py

## Dataset
"Give Me Some Credit", Kaggle: https://www.kaggle.com/competitions/GiveMeSomeCredit
