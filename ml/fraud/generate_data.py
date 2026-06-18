"""
Generate a realistic synthetic transaction dataset for fraud detection.

Real labelled fraud data is private, so we simulate transactions whose
statistical structure mirrors genuine card-fraud signals: most fraud
correlates with unusual amounts, large geographic jumps, device mismatch,
odd hours and bursts of activity (velocity). Roughly 1.8% of rows are fraud,
matching the heavy class imbalance seen in production.

Output: data/raw/transactions.csv
"""

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 60_000
FRAUD_RATE = 0.018

MERCHANT_CATEGORIES = [
    "grocery", "fuel", "electronics", "travel", "restaurant",
    "online", "atm_withdrawal", "jewellery", "gaming", "utilities",
]


def _genuine(n: int) -> pd.DataFrame:
    """Everyday legitimate behaviour: small amounts, near home, known device."""
    return pd.DataFrame({
        "amount_ratio": np.clip(RNG.normal(1.0, 0.6, n), 0.05, 8),       # vs user's avg spend
        "seconds_since_last": RNG.exponential(7200, n),                  # ~2h average gap
        "geo_distance_km": np.clip(RNG.exponential(40, n), 0, 4000),     # usually local-ish
        "device_match": RNG.choice([1, 0], n, p=[0.9, 0.1]),
        "merchant_category": RNG.integers(0, len(MERCHANT_CATEGORIES), n),
        "velocity_7d": np.clip(RNG.poisson(18, n), 0, 120),              # txns last 7 days
        "hour_of_day": np.clip(RNG.normal(13, 6, n).round(), 0, 23),     # daytime skew
        "is_foreign": RNG.choice([0, 1], n, p=[0.85, 0.15]),
        "is_fraud": 0,
    })


def _fraudulent(n: int) -> pd.DataFrame:
    """Attack patterns: large/odd amounts, far away, new device, night bursts."""
    return pd.DataFrame({
        "amount_ratio": np.clip(RNG.normal(1.7, 1.3, n), 0.2, 15),
        "seconds_since_last": RNG.exponential(4000, n),                 # often rapid
        "geo_distance_km": np.clip(RNG.normal(400, 900, n), 0, 9000),   # bigger jumps
        "device_match": RNG.choice([1, 0], n, p=[0.62, 0.38]),
        "merchant_category": RNG.integers(0, len(MERCHANT_CATEGORIES), n),
        "velocity_7d": np.clip(RNG.poisson(24, n), 0, 160),
        "hour_of_day": np.clip(RNG.normal(9, 7, n).round(), 0, 23),     # weak night skew
        "is_foreign": RNG.choice([0, 1], n, p=[0.68, 0.32]),
        "is_fraud": 1,
    })


def main() -> None:
    n_fraud = int(N * FRAUD_RATE)
    n_genuine = N - n_fraud

    df = pd.concat([_genuine(n_genuine), _fraudulent(n_fraud)], ignore_index=True)
    # Inject overlap noise so the problem is not trivially separable: blur a
    # subset of rows across several features and flip some behavioural signals.
    blur = RNG.choice(df.index, size=int(N * 0.06), replace=False)
    df.loc[blur, "amount_ratio"] *= RNG.uniform(0.4, 1.8, len(blur))
    df.loc[blur, "geo_distance_km"] *= RNG.uniform(0.3, 2.5, len(blur))
    df.loc[blur, "device_match"] = RNG.choice([0, 1], len(blur), p=[0.5, 0.5])
    df.loc[blur, "hour_of_day"] = RNG.integers(0, 24, len(blur))
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    os.makedirs("data/raw", exist_ok=True)
    out = "data/raw/transactions.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} transactions -> {out}")
    print(f"Fraud rate: {df['is_fraud'].mean():.3%}  ({int(df['is_fraud'].sum()):,} fraud rows)")


if __name__ == "__main__":
    main()
