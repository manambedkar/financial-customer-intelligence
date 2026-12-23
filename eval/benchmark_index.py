"""FAISS vs Chroma on this project's own customer profiles.   python eval/benchmark_index.py

Recall is measured against exact search. Latency is one query at a time, as in the app.
Needs requirements-dev.txt (Chroma is not needed to run the app).
"""
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import chromadb
import faiss
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fci.pipeline import Results  # noqa: E402
from fci.search import embed, profile_texts  # noqa: E402

K, REPEATS = 10, 5
faiss.omp_set_num_threads(1)


def timed(search, queries):
    ms, found = [], []
    for r in range(REPEATS):
        for q in queries:
            t = time.perf_counter()
            ids = search(q)
            ms.append((time.perf_counter() - t) * 1000)
            if r == 0:
                found.append(set(map(int, ids)))
    return found, float(np.percentile(ms, 50)), float(np.percentile(ms, 95))


def faiss_flat(x):
    i = faiss.IndexFlatIP(x.shape[1]); i.add(x)
    return i


def faiss_ivf(x):
    n = int(np.sqrt(len(x))) if len(x) > 5000 else 16
    i = faiss.IndexIVFFlat(faiss.IndexFlatIP(x.shape[1]), x.shape[1], n, faiss.METRIC_INNER_PRODUCT)
    i.train(x); i.add(x); i.nprobe = 8
    return i


def faiss_hnsw(x):
    i = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    i.hnsw.efSearch = 100; i.add(x)
    return i


def chroma(x, cities, folder):
    c = chromadb.PersistentClient(folder).create_collection(
        "customers", configuration={"hnsw": {"space": "ip", "max_neighbors": 32, "ef_search": 100}})
    for s in range(0, len(x), 5000):
        c.add(ids=[str(i) for i in range(s, min(s + 5000, len(x)))], embeddings=x[s:s + 5000],
              metadatas=[{"city": v} for v in cities[s:s + 5000]])
    return c


def main():
    df = Results.load().customers
    questions = [q["q"] for part in ("dev", "holdout", "hard", "final")
                 for q in json.loads((ROOT / "eval/questions.json").read_text())[part]]
    queries = embed(questions)
    everything = embed(profile_texts(df))
    cities = df.city.astype(str).tolist()
    rows = []
    for n in (1000, len(df)):
        x = everything[:n]
        exact = faiss_flat(x)
        truth = [set(exact.search(q[None], K)[1][0]) for q in queries]
        allowed = np.flatnonzero(np.array(cities[:n]) == "Denver").astype("int64")
        selector = faiss.IDSelectorBatch(allowed)
        flat_params = faiss.SearchParameters(sel=selector)
        truth_f = [set(exact.search(q[None], K, params=flat_params)[1][0]) for q in queries]
        recall = lambda got, t: float(np.mean([len(g & e) / len(e) for g, e in zip(got, t)]))

        options = [("FAISS exact (flat)", faiss_flat, lambda: faiss.SearchParameters(sel=selector)),
                   ("FAISS IVF", faiss_ivf, lambda: faiss.SearchParametersIVF(sel=selector, nprobe=8)),
                   ("FAISS HNSW", faiss_hnsw, lambda: faiss.SearchParametersHNSW(sel=selector, efSearch=100))]
        for name, make, params in options:
            t = time.perf_counter(); index = make(x); build = time.perf_counter() - t
            got, p50, p95 = timed(lambda q: index.search(q[None], K)[1][0], queries)
            sp = params()
            got_f, f50, _ = timed(lambda q: [i for i in index.search(q[None], K, params=sp)[1][0] if i >= 0], queries)
            rows.append(dict(index=name, vectors=n, build_s=build, p50_ms=p50, p95_ms=p95, recall=recall(got, truth),
                             filtered_p50_ms=f50, filtered_recall=recall(got_f, truth_f),
                             size_mb=faiss.serialize_index(index).nbytes / 1e6))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            t = time.perf_counter(); c = chroma(x, cities[:n], tmp); build = time.perf_counter() - t
            got, p50, p95 = timed(lambda q: c.query(query_embeddings=q[None], n_results=K, include=[])["ids"][0], queries)
            got_f, f50, _ = timed(lambda q: c.query(query_embeddings=q[None], n_results=K, include=[],
                                                    where={"city": "Denver"})["ids"][0], queries)
            size = sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file()) / 1e6
            rows.append(dict(index="Chroma (HNSW)", vectors=n, build_s=build, p50_ms=p50, p95_ms=p95,
                             recall=recall(got, truth), filtered_p50_ms=f50, filtered_recall=recall(got_f, truth_f), size_mb=size))

    out = ROOT / "eval" / "results"
    (out / "index_benchmark.json").write_text(json.dumps(rows, indent=2))
    lines = ["# FAISS vs Chroma", "",
             f"{len(queries)} questions x {REPEATS} runs, top {K}, 256 dimensions, one CPU thread for FAISS. "
             f"faiss {faiss.__version__}, chromadb {chromadb.__version__}, {platform.system()} {platform.machine()}. "
             "\"Filtered\" means only customers in one city.", "",
             "| Index | Vectors | Build | Median query | p95 | Recall@10 | Filtered median | Filtered recall | Size |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['index']} | {r['vectors']:,} | {r['build_s']:.2f} s | {r['p50_ms']:.2f} ms | {r['p95_ms']:.2f} ms | "
                     f"{r['recall']:.1%} | {r['filtered_p50_ms']:.2f} ms | {r['filtered_recall']:.1%} | {r['size_mb']:.0f} MB |")
    (out / "index_benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
