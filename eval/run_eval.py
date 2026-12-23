"""Does the assistant find the right customers?

    python eval/run_eval.py dev|holdout|hard|final

Every question has a SQL condition that defines the right customers. Three ways of
retrieving are compared on the same questions and the same profiles.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fci.ask import Assistant  # noqa: E402
from fci.pipeline import Results  # noqa: E402
from fci.search import embed  # noqa: E402

K = 10


def relevant_rows(df, where):
    t = df.reset_index(names="row")
    q = {c: t[c].astype(float).quantile(.75) for c in ("total_spend", "income", "tenure_days")}
    extra = ", ".join(f"{v} as q75_{c}" for c, v in q.items()) + f", {t.income.astype(float).quantile(.25)} as q25_income"
    con = duckdb.connect()
    con.register("t", t)
    return set(con.execute(f"select row from (select *, {extra} from t) where {where}").df()["row"])


def metrics(found, relevant):
    hits = [i in relevant for i in found[:K]]
    possible = min(K, len(relevant))
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    return {"precision": sum(hits) / possible,
            "mrr": next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
            "ndcg": dcg / sum(1 / np.log2(i + 2) for i in range(possible))}


def evaluate(split, verbose=True):
    a = Assistant(Results.load().customers)
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    docs = tfidf.fit_transform(a.texts)
    methods = {
        "Keyword (TF-IDF)": lambda q: np.argsort(-(docs @ tfidf.transform([q]).T).toarray().ravel(), kind="stable")[:K],
        "Vector only (FAISS)": lambda q: a.index.search(embed([q])[0], K),
        "Filters + vector (this app)": lambda q: a.retrieve(q, K),
    }
    questions = json.loads((ROOT / "eval" / "questions.json").read_text())[split]
    scores, exact = {m: [] for m in methods}, []
    for item in questions:
        rel = relevant_rows(a.df, item["where"])
        assert rel, f"no customer satisfies: {item}"
        for name, find in methods.items():
            scores[name].append(metrics(list(find(item["q"])), rel))
        parsed = a.parse(item["q"])
        got = set(np.flatnonzero(a._mask(parsed))) if parsed.filters else set()
        exact.append(got == rel)
        if verbose and not exact[-1]:
            print(f"MISS {scores['Filters + vector (this app)'][-1]['precision']:.1f}  {item['q']}\n"
                  f"     understood: {'; '.join(map(str, parsed.filters)) or 'nothing'}\n     wanted: {item['where']}")
    table = {m: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} for m, rows in scores.items()}
    return {"split": split, "questions": len(questions), "k": K, "methods": table,
            "exact_match": float(np.mean(exact))}


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "final"
    r = evaluate(split)
    print(json.dumps(r, indent=2))
    (ROOT / "eval" / "results" / f"retrieval_{split}.json").write_text(json.dumps(r, indent=2))
