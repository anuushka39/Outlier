# ===== NEW CELL B (optional): labelled HELD-OUT sample the dashboard can load =====
# INSERT: after Cell A. Copy sample_transactions.csv into the app folder (or into its data/ folder).
# Random sample, so it keeps the real (very low) fraud prevalence: expect only a handful of frauds in 5,000 rows.
sample = X_test.sample(n=min(5000, len(X_test)), random_state=42).copy()
sample["isFraud"] = y_test.loc[sample.index].astype(int)
sample.index.name = "source_index"
sample.to_csv("sample_transactions.csv")
print(sample.shape, "frauds:", int(sample["isFraud"].sum()))