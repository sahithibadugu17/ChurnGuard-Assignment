# ChurnGuard – Customer Churn Prediction

## Overview
ChurnGuard is a Python machine learning project that analyzes customer data and predicts whether a customer is likely to stay or leave a service.

## Technologies Used
- Python 3.14
- Pandas 2.3.3
- Scikit-learn 1.9.0
- Logistic Regression

## Dataset
The project uses `churnguard_data.csv` containing customer information such as tenure, contract type, internet service, monthly charges, total charges, and churn status.

## Project Tasks

### Task 1 – Data Loading and Exploration
- Load the dataset using Pandas.
- Examine its structure, data types, and records.
- Identify missing values and duplicates.
- Explore churn distribution and contract categories.

### Task 2 – Data Cleaning
- Remove customerID and duplicate records.
- Standardize categorical values.
- Normalize Contract and InternetService categories.
- Convert TotalCharges to numeric.
- Filter invalid values and handle missing data.
- Replace missing InternetService values with Unknown.

Cleaned dataset: **980 rows and 11 columns**, with zero missing values.

### Task 3 – Model Training and Evaluation
- Algorithm: Logistic Regression
- Train-test split: 80:20
- Random state: 42
- Training records: 784
- Testing records: 196

| Metric | Result |
|---|---:|
| Accuracy | 69.39% |
| Stay Precision | 0.72 |
| Stay Recall | 0.88 |
| Churn Precision | 0.56 |
| Churn Recall | 0.31 |
| Churn F1-score | 0.40 |

The model identifies customers who stay better than customers who churn. Improving churn detection is a future improvement area.

### Task 4 – Interactive Prediction
The program accepts five customer details:
- Tenure
- MonthlyCharges
- TotalCharges
- SeniorCitizen
- Contract

Contract encoding:
- 0 = Month-to-month
- 1 = One year
- 2 = Two year

Example prediction:
- Tenure: 24 months
- MonthlyCharges: 70.50
- TotalCharges: 1692
- SeniorCitizen: 0
- Contract: 1

Result: **This customer is likely to STAY.**

## Project Structure

```text
ChurnGuard-Assignment/
├── churnguard_data.csv
├── task1_load_explore.py
├── task2_clean_data.py
├── task3_train_model.py
├── task4_predict.py
├── README.md
└── requirements.txt






```

## Installation

Clone the repository:

```bash
git clone https://github.com/sahithibadugu17/ChurnGuard-Assignment.git
cd ChurnGuard-Assignment
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## How to Run

```bash
python task1_load_explore.py
python task2_clean_data.py
python task3_train_model.py
python task4_predict.py
```

## Future Improvements

- Improve churn prediction recall.
- Experiment with Random Forest and other algorithms.
- Perform hyperparameter tuning.
- Build a web interface for customer predictions.

## Conclusion

ChurnGuard demonstrates a customer churn prediction workflow using Python and machine learning, covering data exploration, preprocessing, model training, evaluation, and interactive prediction.


