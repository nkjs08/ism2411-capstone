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
