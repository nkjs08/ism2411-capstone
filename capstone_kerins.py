#ISM2411 Capstone — Arena Ticket Sales Analysis
#Author: Noah Kerins
#AI Disclosure: generative ai assisted with project checklist,
#debugging, and analysis.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FILE = "data/capstone_ticket_sales.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe(include="all"))

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nColumn names:")
print(df.columns.tolist())
# Additional data quality inspection

print("\nEvent types:")
print(df["Event Type"].value_counts())

print("\nSeat sections:")
print(df["Seat Section"].value_counts())

print("\nSales channels:")
print(df["Sales Channel"].value_counts())

# 2. CLEAN

# Remove exact duplicates to prevent double-counting sales.
df = df.drop_duplicates().copy()

# Standardize column names for consistent access.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse mixed date formats and identify invalid dates.
df["purchase_date"] = pd.to_datetime(
    df["purchase_date"], format="mixed", errors="coerce"
)

# Remove missing and invalid purchase dates.
df = df.dropna(subset=["purchase_date"])

# Convert currency text into numeric prices for revenue calculations.
df["ticket_price"] = pd.to_numeric(
    df["ticket_price"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False),
    errors="coerce"
)

# Remove invalid prices because revenue cannot be calculated.
df = df.dropna(subset=["ticket_price"])

# Standardize event categories to prevent fragmented results.
df["event_type"] = (
    df["event_type"]
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.title()
)

# Correct the observed spelling error.
df["event_type"] = df["event_type"].replace({
    "Concrt": "Concert"
})

# Preserve orders with missing sales channels.
df["sales_channel"] = df["sales_channel"].fillna("Unknown")

# Remove zero-ticket orders and impossible quantities.
df = df[(df["tickets"] > 0) & (df["tickets"] != 9999)].copy()

# Identify refunds so gross and net revenue can be distinguished.
df["is_refund"] = df["ticket_price"] < 0

# Preserve missing days_before_event values for revenue analysis.
# Exclude these records only from purchase-timing analysis.

print("\nClean shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nClean event types:")
print(df["event_type"].value_counts())

print("\nRefund count:")
print(df["is_refund"].sum())

print("\nRemaining duplicates:")
print(df.duplicated().sum())

print("\nClean descriptive statistics:")
print(df.describe())

# Save cleaned data for the Module 14 checkpoint.
df.to_csv("data/clean_data.csv", index=False)
