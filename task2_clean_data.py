
# Task 2 - Clean the Dataset (10 Marks)

import pandas as pd

# Step 1: Load the dataset
print("\n========== Step 1: Load Dataset ==========")

df = pd.read_csv("churnguard_data.csv")

print("Dataset loaded successfully!")


# Step 2: Drop customerID
print("\n========== Step 2: Drop customerID ==========")

df = df.drop(columns=["customerID"])


# Step 3: Remove duplicate rows
print("\n========== Step 3: Remove Duplicates ==========")

df = df.drop_duplicates()


# Step 4: Strip whitespace
print("\n========== Step 4: Strip Whitespace ==========")

df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()


# Step 5: Standardise casing
print("\n========== Step 5: Standardise Casing ==========")

for col in ["Churn", "PhoneService", "PaperlessBilling"]:
    df[col] = df[col].str.strip().str.title()


# Step 6: Fix Contract values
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
    df["Contract"]
    .str.strip()
    .str.lower()
    .replace(contract_mapping)
)


# Step 7: Fix InternetService values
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
    df["InternetService"]
    .str.strip()
    .str.lower()
    .replace(internet_mapping)
)


# Step 8: Convert TotalCharges to numeric
print("\n========== Step 8: Convert TotalCharges ==========")

df["InternetService"] = df["InternetService"].fillna("Unknown")

# Step 8: Convert TotalCharges to numeric

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# Step 9: Remove zero or negative tenure
print("\n========== Step 9: Filter Tenure ==========")

df = df[df["tenure"].isna() | (df["tenure"] > 0)]


# Step 10: Remove invalid MonthlyCharges
print("\n========== Step 10: Filter MonthlyCharges ==========")

df = df[
    df["MonthlyCharges"].isna()
    | (
        (df["MonthlyCharges"] >= 10)
        & (df["MonthlyCharges"] <= 200)
    )
]


# Step 11: Fill missing values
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


# Step 12: Print cleaned dataset shape
print("\n========== Step 12: Cleaned Dataset Shape ==========")

print("Cleaned dataset shape:", df.shape)


# Step 13: Check missing values
print("\n========== Step 13: Missing Values ==========")

print(df.isnull().sum())

print("\n========== Dataset Cleaning Completed ==========")
print("\nContract values:", df["Contract"].unique())
print("InternetService values:", df["InternetService"].unique())
print("Churn values:", df["Churn"].unique())
