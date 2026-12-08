# ============================================================
# DIGITAL PAYMENT FRAUD PATTERN ANALYTICS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. LOAD DATASET
# ============================================================

file_path = "dataset/Digital_Payment_Fraud.csv"

df = pd.read_csv(file_path)

print("\n================================================")
print("       DIGITAL PAYMENT FRAUD ANALYTICS")
print("================================================")

print("\nDATASET LOADED SUCCESSFULLY")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nFirst 5 rows:")
print(df.head())

# ============================================================

# 2. DATASET INFORMATION

# ============================================================

print("\n================ DATASET INFORMATION ================\n")

print(df.info())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset shape:")
print(df.shape)

# ============================================================

# 3. MISSING VALUES

# ============================================================

print("\n================ MISSING VALUES ================\n")

missing_values = df.isnull().sum()

print(missing_values)

print("Total missing values:", missing_values.sum())

# ============================================================

# 4. DUPLICATES

# ============================================================

print("\n================ DUPLICATE CHECK ================\n")

duplicate_count = df.duplicated().sum()

print("Number of duplicate rows:", duplicate_count)

# ============================================================

# 5. BASIC STATISTICS

# ============================================================

print("\n================ BASIC STATISTICS ================\n")

print(df.describe())

# ============================================================

# 6. TRANSACTION TYPES

# ============================================================

print("\n================ TRANSACTION TYPE ANALYSIS ================\n")

transaction_counts = df["type"].value_counts()

print(transaction_counts)

most_common_type = transaction_counts.idxmax()

print("\nMost common transaction type:", most_common_type)

# ============================================================

# 7. FRAUD OVERVIEW

# ============================================================

print("\n================ FRAUD ANALYSIS ================\n")

total_transactions = len(df)

total_fraud = int(df["isFraud"].sum())

total_normal = total_transactions - total_fraud

fraud_percentage = (
total_fraud / total_transactions
) * 100

print("Total transactions:", total_transactions)

print("Normal transactions:", total_normal)

print("Fraud transactions:", total_fraud)

print("Fraud percentage:", round(fraud_percentage, 4), "%")

# ============================================================

# 8. FRAUD BY TRANSACTION TYPE

# ============================================================

print("\n================ FRAUD BY TRANSACTION TYPE ================\n")

fraud_by_type = df.groupby("type")["isFraud"].agg(
total_transactions="count",
fraud_transactions="sum"
)

fraud_by_type["normal_transactions"] = (
fraud_by_type["total_transactions"]
- fraud_by_type["fraud_transactions"]
)

fraud_by_type["fraud_rate"] = (
fraud_by_type["fraud_transactions"]
/ fraud_by_type["total_transactions"]
) * 100

fraud_by_type = fraud_by_type.sort_values(
"fraud_rate",
ascending=False
)

print(fraud_by_type)

highest_risk_type = fraud_by_type["fraud_rate"].idxmax()

highest_risk_rate = fraud_by_type["fraud_rate"].max()

print(
"\nTransaction type with highest fraud rate:",
highest_risk_type
)

print(
"Highest fraud rate:",
round(highest_risk_rate, 4),
"%"
)

# ============================================================

# 9. FRAUD AMOUNT ANALYSIS

# ============================================================

print("\n================ FRAUD AMOUNT ANALYSIS ================\n")

fraud_transactions = df[df["isFraud"] == 1]

normal_transactions = df[df["isFraud"] == 0]

print("Fraud transaction statistics:")

print(fraud_transactions["amount"].describe())

# ============================================================

# 10. NORMAL VS FRAUD AMOUNT

# ============================================================

print("\n================ NORMAL VS FRAUD AMOUNT ================\n")

normal_mean = normal_transactions["amount"].mean()

normal_median = normal_transactions["amount"].median()

fraud_mean = fraud_transactions["amount"].mean()

fraud_median = fraud_transactions["amount"].median()

print("Normal average amount:", round(normal_mean, 2))

print("Normal median amount:", round(normal_median, 2))

print("Fraud average amount:", round(fraud_mean, 2))

print("Fraud median amount:", round(fraud_median, 2))

print(
"Maximum fraud amount:",
fraud_transactions["amount"].max()
)

# ============================================================

# 11. TRANSACTION AMOUNT BANDS

# ============================================================

print("\n================ AMOUNT BAND ANALYSIS ================\n")

amount_bins = [
-1,
1000,
10000,
100000,
500000,
1000000,
np.inf
]

amount_labels = [
"Below 1K",
"1K - 10K",
"10K - 100K",
"100K - 500K",
"500K - 1M",
"Above 1M"
]

df["amount_band"] = pd.cut(
df["amount"],
bins=amount_bins,
labels=amount_labels
)

amount_band_analysis = df.groupby(
"amount_band",
observed=False
)["isFraud"].agg(
total_transactions="count",
fraud_transactions="sum"
)

amount_band_analysis["fraud_rate"] = (
amount_band_analysis["fraud_transactions"]
/ amount_band_analysis["total_transactions"]
) * 100

print(amount_band_analysis)

# ============================================================

# 12. HIGH VALUE TRANSACTIONS

# ============================================================

print("\n================ HIGH-VALUE TRANSACTIONS ================\n")

amount_threshold = df["amount"].quantile(0.95)

high_value_transactions = df[
df["amount"] >= amount_threshold
]

high_value_fraud = high_value_transactions[
high_value_transactions["isFraud"] == 1
]

high_value_total = len(high_value_transactions)

high_value_fraud_count = len(high_value_fraud)

high_value_fraud_rate = (
high_value_fraud_count
/ high_value_total
) * 100

high_value_fraud_share = (
high_value_fraud_count
/ total_fraud
) * 100

print(
"95th percentile amount:",
round(amount_threshold, 2)
)

print(
"High-value transactions:",
high_value_total
)

print(
"High-value fraudulent transactions:",
high_value_fraud_count
)

print(
"High-value fraud rate:",
round(high_value_fraud_rate, 4),
"%"
)

print(
"Share of all fraud in high-value transactions:",
round(high_value_fraud_share, 2),
"%"
)

# ============================================================

# 13. FRAUD SENDERS

# ============================================================

print("\n================ FRAUD SENDER ANALYSIS ================\n")

sender_analysis = df.groupby("nameOrig").agg(
total_transactions=("nameOrig", "count"),
total_amount=("amount", "sum"),
fraud_transactions=("isFraud", "sum")
)

sender_analysis["fraud_rate"] = (
sender_analysis["fraud_transactions"]
/ sender_analysis["total_transactions"]
) * 100

top_fraud_senders = sender_analysis[
sender_analysis["fraud_transactions"] > 0
].sort_values(
["fraud_transactions", "total_amount"],
ascending=False
).head(10)

print("Top fraud senders:")

print(top_fraud_senders)

# ============================================================

# 14. REPEATED FRAUD SENDERS

# ============================================================

print("\n================ REPEATED FRAUD SENDERS ================\n")

repeated_fraud_senders = sender_analysis[
sender_analysis["fraud_transactions"] > 1
].sort_values(
"fraud_transactions",
ascending=False
)

print(repeated_fraud_senders.head(20))

print(
"\nNumber of senders with repeated fraud:",
len(repeated_fraud_senders)
)

# ============================================================

# 15. FRAUD RECEIVERS

# ============================================================

print("\n================ FRAUD RECEIVER ANALYSIS ================\n")

receiver_analysis = df.groupby("nameDest").agg(
total_transactions=("nameDest", "count"),
total_amount=("amount", "sum"),
fraud_transactions=("isFraud", "sum")
)

receiver_analysis["fraud_rate"] = (
receiver_analysis["fraud_transactions"]
/ receiver_analysis["total_transactions"]
) * 100

top_fraud_receivers = receiver_analysis[
receiver_analysis["fraud_transactions"] > 0
].sort_values(
["fraud_transactions", "total_amount"],
ascending=False
).head(10)

print("Top fraud receivers:")

print(top_fraud_receivers)

# ============================================================

# 16. REPEATED FRAUD RECEIVERS

# ============================================================

print("\n================ REPEATED FRAUD RECEIVERS ================\n")

repeated_fraud_receivers = receiver_analysis[
receiver_analysis["fraud_transactions"] > 1
].sort_values(
"fraud_transactions",
ascending=False
)

print(repeated_fraud_receivers.head(20))

print(
"\nNumber of receivers with repeated fraud:",
len(repeated_fraud_receivers)
)

# ============================================================

# 17. BALANCE ANALYSIS

# ============================================================

print("\n================ BALANCE ANALYSIS ================\n")

df["origin_balance_difference"] = (
df["oldbalanceOrg"]
- df["newbalanceOrig"]
)

df["destination_balance_difference"] = (
df["newbalanceDest"]
- df["oldbalanceDest"]
)

df["origin_balance_mismatch"] = (
abs(
df["origin_balance_difference"]
- df["amount"]
)
)

df["destination_balance_mismatch"] = (
abs(
df["destination_balance_difference"]
- df["amount"]
)
)

print(
df[
[
"amount",
"origin_balance_difference",
"destination_balance_difference",
"origin_balance_mismatch",
"destination_balance_mismatch"
]
].head()
)

# ============================================================

# 18. FRAUD BALANCE ANALYSIS

# ============================================================

print("\n================ FRAUD BALANCE ANALYSIS ================\n")

fraud_balance = fraud_transactions[
[
"amount",
"oldbalanceOrg",
"newbalanceOrig",
"oldbalanceDest",
"newbalanceDest"
]
].copy()

fraud_balance["origin_difference"] = (
fraud_balance["oldbalanceOrg"]
- fraud_balance["newbalanceOrig"]
)

fraud_balance["origin_mismatch"] = (
abs(
fraud_balance["origin_difference"]
- fraud_balance["amount"]
)
)

print(fraud_balance.head(10))

# ============================================================

# 19. FRAUD BY STEP

# ============================================================

print("\n================ FRAUD BY STEP ================\n")

fraud_by_step = df.groupby("step")["isFraud"].agg(
total_transactions="count",
fraud_transactions="sum"
)

fraud_by_step["fraud_rate"] = (
fraud_by_step["fraud_transactions"]
/ fraud_by_step["total_transactions"]
) * 100

print(
fraud_by_step.sort_values(
"fraud_transactions",
ascending=False
).head(10)
)

# ============================================================

# 20. TRANSACTION TYPE + AMOUNT

# ============================================================

print("\n================ TYPE + AVERAGE AMOUNT ================\n")

type_amount_analysis = df.groupby("type")["amount"].agg(
count="count",
mean="mean",
median="median",
maximum="max"
).sort_values(
"mean",
ascending=False
)

print(type_amount_analysis)

# ============================================================

# 21. FRAUD CONCENTRATION

# ============================================================

print("\n================ FRAUD CONCENTRATION ================\n")

fraud_type_count = fraud_transactions["type"].value_counts()

fraud_concentration = (
fraud_type_count / total_fraud
) * 100

print(
fraud_concentration.sort_values(
ascending=False
)
)

# ============================================================

# 22. FRAUD AMOUNT BY TYPE

# ============================================================

print("\n================ FRAUD AMOUNT BY TYPE ================\n")

fraud_amount_by_type = fraud_transactions.groupby(
"type"
)["amount"].agg(
total_fraud_amount="sum",
average_fraud_amount="mean",
median_fraud_amount="median",
maximum_fraud_amount="max"
).sort_values(
"total_fraud_amount",
ascending=False
)

print(fraud_amount_by_type)

# ============================================================

# 23. FLAGGED FRAUD

# ============================================================

print("\n================ FLAGGED FRAUD ================\n")

flagged_transactions = df[
df["isFlaggedFraud"] == 1
]

flagged_fraud = flagged_transactions[
flagged_transactions["isFraud"] == 1
]

print(
"Flagged transactions:",
len(flagged_transactions)
)

print(
"Flagged transactions that are fraud:",
len(flagged_fraud)
)

# ============================================================

# 24. SUSPICIOUS INDICATORS

# ============================================================

print("\n================ SUSPICIOUS PATTERN ANALYSIS ================\n")

df["high_value_flag"] = (
df["amount"] >= amount_threshold
).astype(int)

df["balance_mismatch_flag"] = (
df["origin_balance_mismatch"] > 1
).astype(int)

df["suspicious_indicator"] = (
df["high_value_flag"]
+ df["balance_mismatch_flag"]
)

suspicious_transactions = df[
df["suspicious_indicator"] >= 1
]

suspicious_fraud = suspicious_transactions[
suspicious_transactions["isFraud"] == 1
]

suspicious_fraud_rate = (
len(suspicious_fraud)
/ len(suspicious_transactions)
) * 100

print(
"Suspicious transactions:",
len(suspicious_transactions)
)

print(
"Suspicious transactions that are fraud:",
len(suspicious_fraud)
)

print(
"Fraud rate among suspicious transactions:",
round(suspicious_fraud_rate, 4),
"%"
)

# ============================================================

# VISUALIZATIONS

# ============================================================

sns.set_theme(style="whitegrid")

# ============================================================

# 25. TRANSACTION TYPE DISTRIBUTION

# ============================================================

plt.figure(figsize=(10, 6))

sns.countplot(
data=df,
x="type"
)

plt.title(
"Distribution of Transaction Types"
)

plt.xlabel("Transaction Type")

plt.ylabel("Number of Transactions")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
"transaction_type_distribution.png",
dpi=300
)

plt.show()

# ============================================================

# 26. NORMAL VS FRAUD

# ============================================================

plt.figure(figsize=(8, 6))

sns.countplot(
data=df,
x="isFraud"
)

plt.title(
"Normal vs Fraud Transactions"
)

plt.xlabel("Transaction Status")

plt.ylabel("Number of Transactions")

plt.xticks(
[0, 1],
["Normal", "Fraud"]
)

plt.tight_layout()

plt.savefig(
"normal_vs_fraud.png",
dpi=300
)

plt.show()

# ============================================================

# 27. FRAUD BY TRANSACTION TYPE

# ============================================================

fraud_plot = (
df.groupby("type")["isFraud"]
.sum()
.sort_values(
ascending=False
)
)

plt.figure(figsize=(10, 6))

sns.barplot(
x=fraud_plot.index,
y=fraud_plot.values
)

plt.title(
"Fraud Transactions by Transaction Type"
)

plt.xlabel("Transaction Type")

plt.ylabel("Fraud Transactions")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
"fraud_by_transaction_type.png",
dpi=300
)

plt.show()

# ============================================================

# 28. FRAUD RATE BY TYPE

# ============================================================

fraud_rate_plot = fraud_by_type[
"fraud_rate"
].sort_values(
ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
x=fraud_rate_plot.index,
y=fraud_rate_plot.values
)

plt.title(
"Fraud Rate by Transaction Type"
)

plt.xlabel("Transaction Type")

plt.ylabel("Fraud Rate (%)")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
"fraud_rate_by_type.png",
dpi=300
)

plt.show()

# ============================================================

# 29. TRANSACTION AMOUNT DISTRIBUTION

# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
data=df,
x="amount",
bins=50
)

plt.title(
"Transaction Amount Distribution"
)

plt.xlabel("Transaction Amount")

plt.ylabel("Number of Transactions")

plt.tight_layout()

plt.savefig(
"transaction_amount_distribution.png",
dpi=300
)

plt.show()

# ============================================================

# 30. NORMAL VS FRAUD AMOUNT

# ============================================================

plt.figure(figsize=(10, 6))

sns.boxplot(
data=df,
x="isFraud",
y="amount"
)

plt.title(
"Transaction Amount: Normal vs Fraud"
)

plt.xlabel("Transaction Status")

plt.ylabel("Transaction Amount")

plt.xticks(
[0, 1],
["Normal", "Fraud"]
)

plt.tight_layout()

plt.savefig(
"normal_vs_fraud_amount.png",
dpi=300
)

plt.show()

# ============================================================

# 31. FRAUD AMOUNT DISTRIBUTION

# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
data=fraud_transactions,
x="amount",
bins=50
)

plt.title(
"Fraud Transaction Amount Distribution"
)

plt.xlabel("Fraud Transaction Amount")

plt.ylabel("Number of Fraud Transactions")

plt.tight_layout()

plt.savefig(
"fraud_amount_distribution.png",
dpi=300
)

plt.show()

# ============================================================

# 32. FRAUD RATE BY AMOUNT BAND

# ============================================================

plt.figure(figsize=(11, 6))

sns.barplot(
x=amount_band_analysis.index,
y=amount_band_analysis["fraud_rate"].values
)

plt.title(
"Fraud Rate by Transaction Amount Band"
)

plt.xlabel("Transaction Amount Band")

plt.ylabel("Fraud Rate (%)")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
"fraud_rate_by_amount_band.png",
dpi=300
)

plt.show()

# ============================================================

# 33. FRAUD BY STEP

# ============================================================

plt.figure(figsize=(12, 6))

sns.lineplot(
x=fraud_by_step.index,
y=fraud_by_step["fraud_transactions"]
)

plt.title(
"Fraud Transactions Across Time Steps"
)

plt.xlabel("Step")

plt.ylabel("Fraud Transactions")

plt.tight_layout()

plt.savefig(
"fraud_by_step.png",
dpi=300
)

plt.show()

# ============================================================

# 34. TOTAL FRAUD AMOUNT BY TYPE

# ============================================================

fraud_type_amount = (
fraud_transactions
.groupby("type")["amount"]
.sum()
.sort_values(
ascending=False
)
)

plt.figure(figsize=(10, 6))

sns.barplot(
x=fraud_type_amount.index,
y=fraud_type_amount.values
)

plt.title(
"Total Fraud Amount by Transaction Type"
)

plt.xlabel("Transaction Type")

plt.ylabel("Total Fraud Amount")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
"total_fraud_amount_by_type.png",
dpi=300
)

plt.show()

# ============================================================

# 35. HIGH VALUE FRAUD

# ============================================================

high_value_comparison = pd.DataFrame({
"Category": [
"High-Value Fraud",
"Other Fraud"
],
"Count": [
high_value_fraud_count,
total_fraud - high_value_fraud_count
]
})

plt.figure(figsize=(8, 6))

sns.barplot(
data=high_value_comparison,
x="Category",
y="Count"
)

plt.title(
"High-Value Fraud vs Other Fraud"
)

plt.xlabel("Fraud Category")

plt.ylabel("Number of Fraud Transactions")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
"high_value_fraud_vs_other.png",
dpi=300
)

plt.show()

# ============================================================

# 36. BALANCE MISMATCH

# ============================================================

fraud_mismatch = df[
    (df["isFraud"] == 1)
    & (df["origin_balance_mismatch"] > 0)
]

plt.figure(figsize=(10, 6))

sns.histplot(
data=fraud_mismatch,
x="origin_balance_mismatch",
bins=50
)

plt.title(
"Origin Balance Mismatch in Fraud Transactions"
)

plt.xlabel("Origin Balance Mismatch")

plt.ylabel("Fraud Transactions")

plt.tight_layout()

plt.savefig(
"fraud_balance_mismatch.png",
dpi=300
)

plt.show()

# ============================================================

# 37. CORRELATION HEATMAP

# ============================================================

numeric_columns = [
"step",
"amount",
"oldbalanceOrg",
"newbalanceOrig",
"oldbalanceDest",
"newbalanceDest",
"isFraud",
"isFlaggedFraud"
]

correlation_matrix = df[
numeric_columns
].corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
correlation_matrix,
annot=True,
fmt=".2f",
cmap="coolwarm"
)

plt.title(
"Correlation Heatmap"
)

plt.tight_layout()

plt.savefig(
"correlation_heatmap.png",
dpi=300
)

plt.show()

# ============================================================

# 38. FINAL SUMMARY

# ============================================================

print("\n")
print("================================================")
print("          FINAL FRAUD ANALYTICS SUMMARY")
print("================================================")

print(
"\nTotal Transactions:",
total_transactions
)

print(
"Normal Transactions:",
total_normal
)

print(
"Fraud Transactions:",
total_fraud
)

print(
"Fraud Percentage:",
round(fraud_percentage, 4),
"%"
)

print(
"\nMost Common Transaction Type:",
most_common_type
)

print(
"Highest Fraud-Risk Transaction Type:",
highest_risk_type
)

print(
"Highest Fraud Rate:",
round(highest_risk_rate, 4),
"%"
)

print(
"\nAverage Normal Transaction Amount:",
round(normal_mean, 2)
)

print(
"Average Fraud Transaction Amount:",
round(fraud_mean, 2)
)

print(
"\n95th Percentile Amount:",
round(amount_threshold, 2)
)

print(
"High-Value Fraud Transactions:",
high_value_fraud_count
)

print(
"High-Value Fraud Share:",
round(high_value_fraud_share, 2),
"%"
)

print(
"\nHighest Fraud Transaction Amount:",
round(
fraud_transactions["amount"].max(),
2
)
)

print(
"\nRepeated Fraud Senders:",
len(repeated_fraud_senders)
)

print(
"Repeated Fraud Receivers:",
len(repeated_fraud_receivers)
)

print(
"\nSuspicious Transactions:",
len(suspicious_transactions)
)

print(
"Suspicious Transactions That Are Fraud:",
len(suspicious_fraud)
)

print(
"Suspicious Transaction Fraud Rate:",
round(
suspicious_fraud_rate,
4
),
"%"
)

print("\n================================================")
print("       ANALYSIS COMPLETED SUCCESSFULLY")
print("================================================")
