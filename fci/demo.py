"""Synthetic customers and transactions for the demo. No real people.

Behaviour comes from five spending personas with a lot of individual noise.
Some customers fade out: their purchase rate decays before they stop, which is
the signal the churn model has to find. Others stop with no warning, so perfect
prediction is impossible by design.
"""
import numpy as np
import pandas as pd

CATEGORIES = ["groceries", "travel", "electronics", "restaurants", "health",
              "entertainment", "home", "fuel"]
TICKET = np.array([55, 340, 210, 38, 70, 45, 120, 42])
CITIES = ["New York", "Chicago", "Boston", "Seattle", "San Francisco", "Austin", "Denver", "Atlanta"]

# category preferences, purchases per month, online share, share of customers
PERSONAS = {
    "household": ([8, 0.5, 0.5, 2, 1.5, 1, 2, 3], 4.5, 0.25, 0.30),
    "traveller": ([2, 4, 0.5, 4, 0.7, 1.5, 0.4, 1], 3.0, 0.60, 0.17),
    "tech":      ([1.5, 0.5, 4, 2, 0.5, 3, 0.8, 0.7], 2.6, 0.75, 0.18),
    "social":    ([2, 0.7, 0.5, 7, 0.8, 4, 0.4, 1], 5.0, 0.35, 0.20),
    "wellness":  ([3, 0.4, 0.4, 1, 6, 0.7, 1.5, 1], 2.4, 0.40, 0.15),
}


def generate(n_customers=13_000, months=18, end="2026-11-30", seed=42):
    rng = np.random.default_rng(seed)
    days = months * 30
    start = pd.Timestamp(end) - pd.Timedelta(days=days - 1)

    names = list(PERSONAS)
    persona = rng.choice(len(names), n_customers, p=[PERSONAS[p][3] for p in names])
    prefs = np.array([PERSONAS[p][0] for p in names], float)[persona]
    mix = rng.gamma(prefs * 1.2 + 0.05)
    mix /= mix.sum(1, keepdims=True)

    age = np.clip(rng.normal(np.array([46, 42, 33, 31, 56])[persona], 11), 18, 85).astype(int)
    income = np.clip(rng.lognormal(np.log(np.array([66, 98, 82, 60, 72])[persona] * 1000), 0.38), 18_000, 400_000)
    credit = np.clip(rng.normal(640 + (income - 70_000) / 1500 + (age - 40) * 0.8, 60), 300, 850).astype(int)

    rate = np.array([PERSONAS[p][1] for p in names])[persona] / 30 * rng.lognormal(0, 0.45, n_customers)
    online = np.clip(rng.normal(np.array([PERSONAS[p][2] for p in names])[persona], 0.15), 0.02, 0.98)
    ticket = (income / 75_000) ** 0.5 * rng.lognormal(0, 0.25, n_customers)
    joined = np.where(rng.random(n_customers) < 0.7, 0, rng.integers(0, days - 45, n_customers))
    monthly_hazard = np.clip(0.022 * (640 / credit) ** 2 * rng.lognormal(0, 0.5, n_customers), 0, 0.4)
    leaves = joined + rng.exponential(30 / monthly_hazard)
    fades = rng.random(n_customers) < 0.65

    parts = []
    for day in range(days):
        active = (joined <= day) & (day < leaves)
        fade = np.where(fades, np.clip((leaves - day) / 75, 0.1, 1), 1.0)
        weekday = (start + pd.Timedelta(days=day)).dayofweek
        season = 1 + 0.18 * np.sin(2 * np.pi * (day + start.dayofyear - 260) / 365)
        n = rng.poisson(rate * active * fade * season * (1.25 if weekday >= 5 else 0.9))
        idx = np.repeat(np.arange(n_customers), n)
        parts.append(np.column_stack([idx, np.full(len(idx), day)]))
    cust, day = np.concatenate(parts).T

    cat = (rng.random(len(cust))[:, None] > mix[cust].cumsum(1)).sum(1).clip(0, len(CATEGORIES) - 1)
    amount = TICKET[cat] * ticket[cust] * rng.lognormal(-0.18, 0.6, len(cust))
    refund = rng.random(len(cust)) < 0.012
    ids = np.array([f"C{i:05d}" for i in range(1, n_customers + 1)])

    transactions = pd.DataFrame({
        "transaction_id": np.arange(1, len(cust) + 1).astype(str),
        "customer_id": ids[cust],
        "txn_date": start + pd.to_timedelta(day, unit="D"),
        "amount": np.round(np.where(refund, -amount, amount), 2),
        "category": np.array(CATEGORIES)[cat],
        "channel": np.where(rng.random(len(cust)) < online[cust], "online", "in store"),
    })
    customers = pd.DataFrame({
        "customer_id": ids, "age": age, "income": income.round(-2).astype(int),
        "credit_score": credit,
        "city": rng.choice(CITIES, n_customers, p=[.2, .16, .12, .12, .12, .1, .09, .09]),
    })
    return transactions, customers[customers.customer_id.isin(transactions.customer_id)].reset_index(drop=True)
