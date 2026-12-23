"""Clean tables in, everything the app shows out.

    python -m fci.pipeline      rebuilds the demo files in data/demo
"""
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import churn, demo, segments, warehouse

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo"


@dataclass
class Results:
    customers: pd.DataFrame          # one row per customer: attributes, behaviour, segment, risk
    category_spend: pd.DataFrame     # customer x category
    monthly_category: pd.DataFrame
    monthly: pd.DataFrame
    info: dict

    TABLES = ("customers", "category_spend", "monthly_category", "monthly")

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for t in self.TABLES:
            getattr(self, t).to_parquet(folder / f"{t}.parquet", index=False)
        (folder / "info.json").write_text(json.dumps(self.info, indent=2))

    @classmethod
    def load(cls, folder=DEMO):
        folder = Path(folder)
        return cls(*(pd.read_parquet(folder / f"{t}.parquet") for t in cls.TABLES),
                   json.loads((folder / "info.json").read_text()))


def run(transactions, customers, horizon=None):
    enough_history = warehouse.choose_horizon(transactions) is not None
    marts, horizon = warehouse.build(transactions, customers, horizon)

    snaps = marts["customer_snapshots"]
    today = snaps[snaps.periods_ago == 0].drop(columns=["periods_ago", "as_of", "churned"])
    df = marts["dim_customer"].merge(today, on="customer_id").set_index("customer_id")

    cat = marts["customer_category_spend"]
    spend = cat.pivot_table(index="customer_id", columns="category", values="spend", aggfunc="sum").reindex(df.index)
    shares = spend.fillna(0).astype(float)
    shares = shares.div(shares.sum(axis=1).replace(0, 1), axis=0)
    df["top_category"] = shares.idxmax(axis=1).where(shares.sum(axis=1) > 0, "none")
    df["top_category_share"] = shares.max(axis=1)

    df["segment"], seg_info = segments.segment(df, shares)
    if enough_history:
        risk, churn_info = churn.score(snaps, horizon)
    else:
        risk = pd.DataFrame({"churn_prob": float("nan"), "risk_band": "Not scored", "risk_reason": ""}, index=df.index)
        churn_info = {"scored": False}
    df = df.join(risk)
    # Money likely to be lost over the next horizon if nothing is done.
    df["spend_at_risk"] = (df.churn_prob * df.spend_recent.clip(lower=0)).fillna(0)

    info = {"transactions": len(transactions), "customers": len(df), "horizon_days": int(horizon),
            "first_date": str(transactions.txn_date.min().date()), "last_date": str(transactions.txn_date.max().date()),
            "segments": seg_info, "churn": churn_info}
    return Results(df.reset_index(), cat, marts["monthly_category_spend"].sort_values("month"),
                   marts["monthly_activity"].sort_values("month"), info)


if __name__ == "__main__":
    results = run(*demo.generate())
    results.save(DEMO)
    print(json.dumps(results.info, indent=2))
