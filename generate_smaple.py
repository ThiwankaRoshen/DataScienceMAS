"""Generate a realistic sample dataset for our DS pipeline demo."""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

df = pd.DataFrame({
    "age":         np.random.randint(18, 75, n),
    "income":      np.random.exponential(45000, n).round(2),
    "credit_score": np.random.normal(650, 80, n).clip(300, 850).round(0).astype(int),
    "loan_amount": np.random.uniform(5000, 100000, n).round(2),
    "employment_years": np.random.exponential(5, n).round(1),
    "num_accounts": np.random.randint(1, 10, n),
    "region":      np.random.choice(["North", "South", "East", "West"], n),
    "education":   np.random.choice(["High School", "Bachelor", "Master", "PhD"], n,
                                     p=[0.35, 0.40, 0.20, 0.05]),
})

# Inject missing values
for col in ["income", "credit_score", "employment_years"]:
    mask = np.random.rand(n) < 0.05
    df.loc[mask, col] = np.nan

# Inject a few outliers
df.loc[np.random.choice(n, 5), "income"] = 999999.0

# Target: loan default (logistic model + noise)
log_odds = (
    -2
    + 0.01 * (df["credit_score"].fillna(650) - 650)
    - 0.00001 * df["income"].fillna(45000)
    + 0.005 * df["loan_amount"]
    - 0.05 * df["employment_years"].fillna(5)
)
prob = 1 / (1 + np.exp(-log_odds))
df["default"] = (np.random.rand(n) < prob).astype(int)

df.to_csv("data/loan_defaults.csv", index=False)
print(f"Saved {len(df)} rows × {len(df.columns)} cols → data/loan_defaults.csv")
print(df.dtypes)