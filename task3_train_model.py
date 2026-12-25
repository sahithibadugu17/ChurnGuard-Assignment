
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load Dataset
print("\n========== Step 1: Load Dataset ==========")
df = pd.read_csv("churnguard_data.csv")
print("Dataset loaded successfully!")


# Step 2: Drop customerID
print("\n========== Step 2: Drop customerID ==========")
df = df.drop(columns=["customerID"])


# Step 3: Remove Duplicates
print("\n========== Step 3: Remove Duplicates ==========")
df = df.drop_duplicates()


# Step 4: Strip Whitespace
print("\n========== Step 4: Strip Whitespace ==========")
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()


# Step 5: Standardise Casing
print("\n========== Step 5: Standardise Casing ==========")

for col in ["Churn", "PhoneService", "PaperlessBilling"]:
    df[col] = df[col].str.strip().str.title()


# Step 6: Fix Contract
print("\n========== Step 6: Fix Contract ==========")

contract_mapping = {
    "monthly": "Month-to-month",
    "month to month": "Month-to-month",
    "month-to-month": "Month-to-month",
    "monthtomonth": "Month-to-month",
    "m2m": "Month-to-month",
    "1 year": "One year",
    "one year": "One year",
    "one-year": "One year",
    "oneyear": "One year",
    "12 months": "One year",
    "2 year": "Two year",
    "two years": "Two year",
    "two year": "Two year",
    "two-year": "Two year",
    "twoyear": "Two year",
    "24 months": "Two year"
}

df["Contract"] = (
    df["Contract"].str.strip().str.lower().replace(contract_mapping)
)


# Step 7: Fix InternetService
print("\n========== Step 7: Fix InternetService ==========")

internet_mapping = {
    "dsl": "DSL",
    "fiber optic": "Fiber optic",
    "fibre optic": "Fiber optic",
    "fiberoptic": "Fiber optic",
    "fibreoptic": "Fiber optic",
    "fiber-optic": "Fiber optic",
    "fibre-optic": "Fiber optic",
    "none": "No",
    "no": "No",
    "no internet service": "No"
}

df["InternetService"] = (
    df["InternetService"].str.strip().str.lower().replace(internet_mapping)
)


# Handle missing InternetService values
df["InternetService"] = df["InternetService"].fillna("Unknown")

# Step 8: Convert TotalCharges
print("\n========== Step 8: Convert TotalCharges ==========")
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)


# Step 9: Filter Tenure
print("\n========== Step 9: Filter Tenure ==========")
df = df[df["tenure"].isna() | (df["tenure"] > 0)]


# Step 10: Filter MonthlyCharges
print("\n========== Step 10: Filter MonthlyCharges ==========")
df = df[
    df["MonthlyCharges"].isna()
    | ((df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200))
]


# Step 11: Fill Missing Values
print("\n========== Step 11: Fill Missing Values ==========")

df["MonthlyCharges"] = df["MonthlyCharges"].fillna(
    df["MonthlyCharges"].mean()
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].mean()
)

df["tenure"] = df["tenure"].fillna(
    round(df["tenure"].median())
).astype(int)


# Step 12: Encode Target Column
print("\n========== Step 12: Encode Target Column ==========")

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})


# Step 13: Encode Categorical Columns
print("\n========== Step 13: Encode Categorical Columns ==========")

categorical_columns = [
    "gender",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True
)


# Step 14: Separate Features and Target
print("\n========== Step 14: Separate Features and Target ==========")

X = df.drop(columns=["Churn"])
y = df["Churn"]


# Step 15: Split Train and Test Data
print("\n========== Step 15: Split Train and Test Data ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# Step 16: Train Logistic Regression Model
print("\n========== Step 16: Train Logistic Regression ==========")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])
model.fit(X_train, y_train)

print("Model trained successfully!")


# Step 17: Evaluate Model
print("\n========== Step 17: Model Evaluation ==========")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy Score:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Stay", "Churn"]
    )
)

print("\n========== Classification Completed ==========")
