"""Predict who will make no purchase in the next horizon.

Trained on the snapshot from two horizons ago, tested on the one from one horizon
ago, then refitted on both to score today's customers.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REASONS = {   # feature: (reason when it pushes risk up because it is high, because it is low)
    "overdue": ("overdue compared with their usual gap", None),
    "recency_days": ("no recent purchase", None),
    "txn_recent": (None, "few recent purchases"),
    "txn_last_half": (None, "almost no purchases lately"),
    "trend": (None, "buying less than before"),
    "txn_count": (None, "short purchase history"),
    "tenure_days": (None, "new customer"),
    "avg_gap_days": ("buys infrequently", None),
    "n_categories": (None, "buys in few categories"),
    "avg_ticket": ("large, infrequent purchases", None),
}
FEATURES = list(REASONS)


def features(s):
    x = pd.DataFrame(index=s.index)
    gap = s.avg_gap_days.fillna(s.tenure_days).clip(lower=1)
    x["overdue"] = np.log1p(s.recency_days / gap)
    x["recency_days"] = np.log1p(s.recency_days)
    x["txn_recent"] = np.log1p(s.txn_recent)
    x["txn_last_half"] = np.log1p(s.txn_last_half)
    x["trend"] = np.log1p(s.txn_recent) - np.log1p(s.txn_prev)
    x["txn_count"] = np.log1p(s.txn_count)
    x["tenure_days"] = np.log1p(s.tenure_days)
    x["avg_gap_days"] = np.log1p(gap)
    x["n_categories"] = s.n_categories
    x["avg_ticket"] = np.log1p(s.avg_ticket.fillna(0).clip(lower=0))
    return x.astype(float)


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def score(snapshots, horizon):
    """Returns (dataframe indexed by customer_id, metrics). Customers already past the horizon are 'Lapsed'."""
    active = snapshots[snapshots.recency_days < horizon]
    old, new, now = (active[active.periods_ago == i].set_index("customer_id") for i in (2, 1, 0))
    today = snapshots[snapshots.periods_ago == 0].set_index("customer_id")
    out = pd.DataFrame({"churn_prob": np.nan, "risk_band": "Lapsed", "risk_reason": ""}, index=today.index)
    out.loc[now.index, "risk_band"] = "Not scored"

    y_old, y_new = old.churned.astype(float), new.churned.astype(float)
    if min(len(old), len(new)) < 100 or min(y_old.sum(), y_new.sum()) < 15 or y_old.mean() > 0.95:
        return out, {"scored": False}

    x_old, x_new, x_now = features(old), features(new), features(now)
    p = _model().fit(x_old, y_old).predict_proba(x_new)[:, 1]
    trees = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=0)
    p_trees = trees.fit(x_old, y_old).predict_proba(x_new)[:, 1]
    top = np.argsort(-p)[: max(1, len(p) // 10)]
    metrics = {
        "scored": True, "horizon_days": int(horizon),
        "train_customers": len(old), "test_customers": len(new),
        "base_rate": float(y_new.mean()),
        "auc": float(roc_auc_score(y_new, p)),
        "auc_gradient_boosting": float(roc_auc_score(y_new, p_trees)),
        "auc_recency_only": float(roc_auc_score(y_new, x_new.recency_days)),
        "top_decile_churn_rate": float(y_new.iloc[top].mean()),
        "top_decile_share_of_churners": float(y_new.iloc[top].sum() / y_new.sum()),
        "mean_predicted": float(p.mean()),
    }

    model = _model().fit(pd.concat([x_old, x_new]), pd.concat([y_old, y_new]))
    prob = model.predict_proba(x_now)[:, 1]
    base = float(pd.concat([y_old, y_new]).mean())
    high, medium = min(2 * base, (1 + base) / 2), base
    metrics.update(high_threshold=high, medium_threshold=medium)
    out.loc[x_now.index, "churn_prob"] = prob
    out.loc[x_now.index, "risk_band"] = np.select([prob >= high, prob >= medium], ["High", "Medium"], "Low")

    push = model[0].transform(x_now) * model[1].coef_[0]
    direction = model[0].transform(x_now) > 0
    reasons = []
    for row, up, p_i in zip(push, direction, prob):
        found = []
        for j in np.argsort(-row):
            text = REASONS[FEATURES[j]][0 if up[j] else 1]
            if row[j] > 0.1 and text:
                found.append(text)
            if len(found) == 2:
                break
        reasons.append("; ".join(found) if p_i >= medium else "")
    out.loc[x_now.index, "risk_reason"] = reasons
    return out, metrics
