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

# 3. DERIVED COLUMNS

# Calculate net order revenue, including negative refund amounts.
df["revenue"] = df["ticket_price"] * df["tickets"]

# Extract purchase month and quarter to analyze seasonal sales.
df["month"] = df["purchase_date"].dt.month
df["quarter"] = df["purchase_date"].dt.quarter

# Separate completed sales from refunds for pricing analysis.
sales = df[df["ticket_price"] > 0].copy()
refunds = df[df["is_refund"]].copy()

# Group buyers by how far in advance they purchase tickets.
sales["purchase_timing"] = pd.cut(
    sales["days_before_event"],
    bins=[-1, 3, 14, 30, float("inf")],
    labels=[
        "Last Minute",
        "4-14 Days",
        "15-30 Days",
        "31+ Days"
    ]
)

# 4. DESCRIPTIVE SUMMARY

print("\n--- BUSINESS SUMMARY ---")

print("Total cleaned orders:", len(df))
print("Completed sales:", len(sales))
print("Refund orders:", len(refunds))

print(f"Gross revenue: ${sales['revenue'].sum():,.2f}")
print(f"Total refunds: ${abs(refunds['revenue'].sum()):,.2f}")
print(f"Net revenue: ${df['revenue'].sum():,.2f}")

print("\nRevenue by event type:")
print(df.groupby("event_type")["revenue"].sum())

print("\nRevenue by month:")
print(df.groupby("month")["revenue"].sum())

print("\nPurchase timing groups:")
print(sales["purchase_timing"].value_counts())

print("\nAverage ticket price by event type:")
print(sales.groupby("event_type")["ticket_price"].mean())

# 5. BUSINESS QUESTION 1
# Which events bring in the most revenue, and in which months?

# Calculate net revenue by event type.
event_revenue = (
    df.groupby("event_type")["revenue"]
    .sum()
    .sort_values(ascending=False)
)

event_share = event_revenue / event_revenue.sum() * 100

print("\n--- QUESTION 1 ---")
print("\nNet revenue by event type:")
print(event_revenue.round(2))

print("\nPercentage of total net revenue:")
print(event_share.round(2))

# Compare monthly revenue across all five event types.
monthly_event_revenue = df.pivot_table(
    index="month",
    columns="event_type",
    values="revenue",
    aggfunc="sum",
    fill_value=0
)

print("\nMonthly revenue by event type:")
print(monthly_event_revenue.round(2))

print("\nHighest revenue month for each event type:")
print(monthly_event_revenue.idxmax())

print("\nPeak monthly revenue for each event type:")
print(monthly_event_revenue.max().round(2))

# Create a line chart to reveal seasonal revenue patterns.
plt.figure(figsize=(10, 6))

for event in monthly_event_revenue.columns:
    plt.plot(
        monthly_event_revenue.index,
        monthly_event_revenue[event],
        marker="o",
        linewidth=2,
        label=event
    )

plt.title("Monthly Net Revenue by Event Type - 2025")
plt.xlabel("Purchase Month")
plt.ylabel("Net Revenue ($)")
plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)
plt.legend(title="Event Type")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("charts/question1_revenue.png", dpi=150,
            bbox_inches="tight")
plt.close()

# Finding: Concerts generated $1,180,978.77,
# approximately 47% of total net revenue.
# June was the strongest overall purchase month.

# 6. BUSINESS QUESTION 2
# Do last-minute buyers pay more, and how do they buy?

# Exclude missing purchase timing to avoid misclassifying buyers.
timing_sales = sales.dropna(
    subset=["days_before_event"]
).copy()

# Classify purchases using a three-day last-minute threshold.
timing_sales["buyer_group"] = "Advance"
timing_sales.loc[
    timing_sales["days_before_event"] <= 3,
    "buyer_group"
] = "Last Minute"

# Calculate average price per ticket, weighted by quantity.
buyer_summary = timing_sales.groupby("buyer_group").agg(
    revenue=("revenue", "sum"),
    tickets=("tickets", "sum"),
    orders=("order_id", "count")
)

buyer_summary["average_ticket_price"] = (
    buyer_summary["revenue"] / buyer_summary["tickets"]
)

print("\n--- QUESTION 2 ---")

print("\nBuyer group summary:")
print(buyer_summary.round(2))

# Calculate the percentage price difference.
advance_price = buyer_summary.loc[
    "Advance", "average_ticket_price"
]

last_minute_price = buyer_summary.loc[
    "Last Minute", "average_ticket_price"
]

price_difference = (
    (last_minute_price - advance_price)
    / advance_price * 100
)

print(f"\nLast-minute price difference: {price_difference:.2f}%")

# Compare prices within event types to account for different event mixes.
event_prices = timing_sales.groupby(
    ["event_type", "buyer_group"]
).agg(
    revenue=("revenue", "sum"),
    tickets=("tickets", "sum")
)

event_prices["average_price"] = (
    event_prices["revenue"] / event_prices["tickets"]
)

price_comparison = event_prices[
    "average_price"
].unstack()

print("\nAverage ticket price by event and buyer group:")
print(price_comparison.round(2))

# Compare sales channel percentages rather than raw order counts.
channel_comparison = pd.crosstab(
    timing_sales["sales_channel"],
    timing_sales["buyer_group"],
    normalize="columns"
) * 100

print("\nSales channel usage (%):")
print(channel_comparison.round(2))

# Chart 2A: Compare ticket prices within each event type.
price_comparison.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#527DA5", "#E69F00"]
)

plt.title("Ticket Prices: Last-Minute vs. Advance Buyers")
plt.xlabel("Event Type")
plt.ylabel("Average Price per Ticket ($)")
plt.xticks(rotation=0)
plt.legend(title="Buyer Group")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("charts/question2_prices.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Chart 2B: Compare purchasing channel preferences.
channel_comparison.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#527DA5", "#E69F00"]
)

plt.title("Sales Channel Usage by Purchase Timing")
plt.xlabel("Sales Channel")
plt.ylabel("Share of Orders (%)")
plt.xticks(rotation=0)
plt.legend(title="Buyer Group")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("charts/question2_channels.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Question 2 finding:
# Last-minute buyers paid 18.38% more per ticket overall.
# Mobile app usage was 55.02% for last-minute buyers,
# compared with 21.53% for advance buyers.
# The arena should prioritize last-minute mobile marketing.

# 7. BUSINESS QUESTION 3
# Which event types have the highest refund rates,
# and how much revenue is lost to refunds?

# Count all transactions by event type.
total_orders = df.groupby("event_type").size()

# Count refund transactions by event type.
refund_orders = refunds.groupby("event_type").size()

# Calculate refund dollars as positive financial losses.
refund_losses = -refunds.groupby("event_type")["revenue"].sum()

# Calculate gross revenue before refunds.
gross_revenue = sales.groupby("event_type")["revenue"].sum()

# Combine transaction counts and financial figures.
refund_summary = pd.DataFrame({
    "total_orders": total_orders,
    "refund_orders": refund_orders,
    "refund_losses": refund_losses,
    "gross_revenue": gross_revenue
}).fillna(0)

# Calculate refund transaction rates.
refund_summary["refund_rate"] = (
    refund_summary["refund_orders"]
    / refund_summary["total_orders"] * 100
)

# Calculate the percentage of gross revenue lost to refunds.
refund_summary["revenue_loss_pct"] = (
    refund_summary["refund_losses"]
    / refund_summary["gross_revenue"] * 100
)

refund_summary = refund_summary.sort_values(
    "refund_rate", ascending=False
)

print("\n--- QUESTION 3 ---")

print("\nRefund analysis by event type:")
print(refund_summary.round(2).to_string())

print("\nTotal refund losses:")
print(f"${refund_summary['refund_losses'].sum():,.2f}")

# Chart 3A: Compare refund transaction rates.
refund_summary["refund_rate"].plot(
    kind="bar",
    figsize=(10, 6),
    color="#C65D47"
)

plt.title("Refund Transaction Rate by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Refund Transactions (%)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("charts/question3_refund_rates.png",
            dpi=150, bbox_inches="tight")
plt.close()

# Chart 3B: Compare the financial impact of refunds.
refund_summary["refund_losses"].sort_values(
    ascending=False
).plot(
    kind="bar",
    figsize=(10, 6),
    color="#C65D47"
)

plt.title("Revenue Lost to Refunds by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Refund Losses ($)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("charts/question3_refund_losses.png",
            dpi=150, bbox_inches="tight")
plt.close()


# Question 3 finding:
# Concerts had the highest refund transaction rate at 5.82%.
# Concert refunds totaled $79,767.57, approximately 90%
# of all refund losses across the arena.
# Management should investigate the causes of concert refunds.

# 8. SAVE CLEAN DATA

# Save the cleaned dataset with derived financial columns.
df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to data/clean_data.csv")
print("All five charts saved to charts/")
