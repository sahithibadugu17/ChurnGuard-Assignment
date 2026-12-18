
# Task 1 — Load and Explore the Dataset (10 Marks)

import pandas as pd

# Step 1: Load the dataset
print("\n========== Step 1: Load the Dataset ==========")

df = pd.read_csv("churnguard_data.csv")

print("Dataset loaded successfully!")


# Step 2: Display dataset shape
print("\n========== Step 2: Dataset Shape ==========")

print("Number of rows and columns:", df.shape)


# Step 3: Display first 5 rows
print("\n========== Step 3: First 5 Rows ==========")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

print(df.head(5))


# Step 4: Display column names and data types
print("\n========== Step 4: Dataset Information ==========")

df.info()


# Step 5: Display missing values
print("\n========== Step 5: Missing Values ==========")

print(df.isnull().sum())


# Step 6: Display duplicate rows
print("\n========== Step 6: Duplicate Rows ==========")

print("Number of duplicate rows:", df.duplicated().sum())


# Step 7: Display Churn value counts
print("\n========== Step 7: Churn Value Counts ==========")

print(df["Churn"].value_counts(dropna=False))


# Step 8: Display unique Contract values
print("\n========== Step 8: Unique Contract Values ==========")

print(df["Contract"].unique())


# Verification:
# All 8 requirements are satisfied.
# No cleaning, dropping, imputing, or type conversion performed.
# Original dataset remains unchanged.
