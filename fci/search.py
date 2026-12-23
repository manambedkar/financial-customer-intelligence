"""Customer profiles as text, embedded locally and searched with FAISS. No API calls."""
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def embedder():
    """WordLlama: 256-dimension word embeddings, 16 MB, MIT licence, runs on CPU.

    The weights and tokenizer are inside the pip package, but the loader looks for the
    tokenizer in a cache folder and would download it. Copying it there keeps this offline.
    """
    import wordllama
    from wordllama import WordLlama
    cache = Path(tempfile.gettempdir()) / "fci-wordllama"
    target = WordLlama.get_file_path("tokenizer", cache)
    target.mkdir(parents=True, exist_ok=True)
    for f in (Path(wordllama.__file__).parent / "tokenizers").glob("*.json"):
        if not (target / f.name).exists():
            shutil.copy(f, target / f.name)
    return WordLlama.load(cache_dir=cache, disable_download=True)


def embed(texts):
    v = embedder().embed(list(texts))
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)   # empty text stays a zero vector
    return np.ascontiguousarray(v, dtype="float32")


def profile_text(c):
    """One customer in plain words. This is what gets embedded, and what an LLM is shown."""
    known = lambda v: v is not None and not pd.isna(v)
    about = [f"age {c['age']:.0f}" if known(c["age"]) else "",
             f"lives in {c['city']}" if known(c["city"]) else "",
             f"income ${c['income']:,.0f}" if known(c["income"]) else "",
             f"credit score {c['credit_score']:.0f}" if known(c["credit_score"]) else ""]
    s = f"Customer {c['customer_id']}. " + ", ".join(a for a in about if a)
    s += f". Segment: {c['segment']}. Spends most on {c['top_category']} ({c['top_category_share']:.0%} of spending)."
    s += f" {c['txn_count']:.0f} transactions, ${c['total_spend']:,.0f} total"
    s += f", average purchase ${c['avg_ticket']:,.0f}." if known(c["avg_ticket"]) else "."
    if known(c["online_share"]):
        s += f" {c['online_share']:.0%} online."
    s += f" Last purchase {c['recency_days']:.0f} days ago."
    if known(c["churn_prob"]):
        s += f" Churn risk {c['risk_band'].lower()} ({c['churn_prob']:.0%})"
        s += f": {c['risk_reason']}." if c["risk_reason"] else "."
    elif c["risk_band"] == "Lapsed":
        s += " Lapsed customer, has stopped buying."
    return s


def profile_texts(customers):
    return [profile_text(c) for c in customers.to_dict("records")]


class FaissIndex:
    """Exact inner-product search. See eval/results/index_benchmark.md for why not an approximate index."""

    def __init__(self, vectors):
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, k, allowed=None):
        """Row numbers of the k closest vectors, optionally only among `allowed` rows."""
        params = None
        if allowed is not None:
            if len(allowed) == 0:
                return np.array([], dtype=int)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.asarray(allowed, dtype="int64")))
        _, ids = self.index.search(query.reshape(1, -1), k, params=params)
        return ids[0][ids[0] >= 0]
