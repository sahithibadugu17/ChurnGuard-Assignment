
import pandas as pd

from sklearn.linear_model import LogisticRegression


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


# Step 13: Encode Contract
print("\n========== Step 13: Encode Contract ==========")

contract_codes = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

df["Contract"] = df["Contract"].map(contract_codes)


# Step 14: Select Five Features
print("\n========== Step 14: Select Features ==========")

features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
    "Contract"
]

X = df[features]
y = df["Churn"]

print("Selected features:", features)


# Step 15: Train Model on Full Dataset
print("\n========== Step 15: Train Logistic Regression ==========")

model = LogisticRegression(max_iter=1000)

model.fit(X, y)

print("Model trained successfully on the full cleaned dataset!")


# Step 16: Collect Customer Details
print("\n========== Step 16: Enter Customer Details ==========")

tenure = int(input("Enter tenure (months): "))

monthly_charges = float(input("Enter Monthly Charges: "))

total_charges = float(input("Enter Total Charges: "))

senior_citizen = int(
    input("Senior Citizen? (1 = Yes, 0 = No): ")
)

contract = int(
    input(
        "Contract type (0 = Month-to-month, "
        "1 = One year, 2 = Two year): "
    )
)


# Step 17: Prepare Input for Prediction
print("\n========== Step 17: Prepare Customer Data ==========")

customer_data = pd.DataFrame(
    [[
        tenure,
        monthly_charges,
        total_charges,
        senior_citizen,
        contract
    ]],
    columns=features
)


# Step 18: Predict Churn
print("\n========== Step 18: Predict Churn ==========")

prediction = model.predict(customer_data)[0]


# Step 19: Display Result
print("\n========== Prediction Result ==========")

if prediction == 1:
    print("Prediction: This customer is likely to CHURN.")
else:
    print("Prediction: This customer is likely to STAY.")


print("\n========== Prediction Completed ==========")
