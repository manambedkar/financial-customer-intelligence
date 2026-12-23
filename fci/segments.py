"""K-means segments, with the number of clusters chosen by the data and readable names."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

LOGGED = ["txn_count", "avg_ticket", "std_ticket", "txn_recent", "spend_recent", "avg_gap_days", "tenure_days"]
PLAIN = ["n_categories", "online_share", "weekend_share", "refund_share"]
K_RANGE = range(4, 8)


def feature_matrix(customers, shares):
    """11 behaviour features plus one share-of-spend feature per category."""
    x = pd.DataFrame(index=customers.index)
    for c in LOGGED:
        x[c] = np.log1p(customers[c].clip(lower=0))
    for c in PLAIN:
        x[c] = customers[c]
    x = x.join(shares.add_prefix("share_"))
    x = x.astype(float).fillna(x.astype(float).median()).fillna(0)
    x = x.loc[:, x.std() > 1e-9]
    z = pd.DataFrame(StandardScaler().fit_transform(x), index=x.index, columns=x.columns)
    return z.clip(-4, 4)


def _names(customers, shares, labels):
    """Name each cluster after what sets it apart: its category if it has one, then spend and frequency."""
    g = pd.DataFrame({"spend": customers.total_spend / (customers.tenure_days + 30) * 30,
                      "freq": customers.txn_count / (customers.tenure_days + 30) * 30}).groupby(labels).mean()
    lift = shares.groupby(labels).mean() / shares.mean().clip(lower=0.01)
    share = shares.groupby(labels).mean()
    names = {}
    for k in g.index:
        cat = lift.loc[k].where(share.loc[k] > 0.15, 0).idxmax()
        theme = f"{cat.capitalize()}-focused" if len(shares.columns) > 1 and lift.loc[k, cat] > 1.5 else "Mixed"
        spend_rank = g.spend.rank(pct=True)[k]
        level = "high spenders" if spend_rank > 0.7 else "light spenders" if spend_rank <= 0.35 else "steady spenders"
        names[k] = f"{theme} {level}"
    seen = {}
    for k in g.spend.sort_values(ascending=False).index:   # same description twice: tell them apart by frequency
        seen.setdefault(names[k], []).append(k)
    for name, ks in seen.items():
        if len(ks) > 1:
            for i, k in enumerate(sorted(ks, key=lambda k: -g.freq[k])):
                names[k] = f"{name} ({['frequent', 'occasional', 'rare'][i] if i < 3 else i + 1})"
    return names


def segment(customers, shares, seed=0):
    x = feature_matrix(customers, shares)
    if len(x) < 40:
        return pd.Series("All customers", index=customers.index), {"k": 1}
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(x), min(3000, len(x)), replace=False)
    scores = {}
    for k in K_RANGE:
        labels = KMeans(k, n_init=5, random_state=seed).fit_predict(x)
        if len(np.unique(labels[sample])) > 1:
            scores[k] = float(silhouette_score(x.values[sample], labels[sample]))
    k = max(scores, key=scores.get)
    model = KMeans(k, n_init=10, random_state=seed).fit(x)

    # Would the same groups come back from different customers? 1.0 = identical, 0 = random.
    agree = []
    for i in range(5):
        half = rng.choice(len(x), len(x) // 2, replace=False)
        again = KMeans(k, n_init=5, random_state=i + 1).fit(x.values[half])
        agree.append(adjusted_rand_score(model.labels_, again.predict(x.values)))
    names = _names(customers, shares, model.labels_)
    info = {"k": k, "n_features": x.shape[1], "silhouette_by_k": scores, "stability_ari": float(np.mean(agree))}
    return pd.Series(model.labels_, index=customers.index).map(names), info
