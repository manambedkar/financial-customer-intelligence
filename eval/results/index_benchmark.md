# FAISS vs Chroma

105 questions x 5 runs, top 10, 256 dimensions, one CPU thread for FAISS. faiss 1.16.1, chromadb 1.5.9, Linux x86_64. "Filtered" means only customers in one city.

| Index | Vectors | Build | Median query | p95 | Recall@10 | Filtered median | Filtered recall | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FAISS exact (flat) | 1,000 | 0.00 s | 0.02 ms | 0.03 ms | 100.0% | 0.01 ms | 100.0% | 1 MB |
| FAISS IVF | 1,000 | 0.00 s | 0.02 ms | 0.02 ms | 96.3% | 0.01 ms | 91.0% | 1 MB |
| FAISS HNSW | 1,000 | 0.03 s | 0.05 ms | 0.06 ms | 100.0% | 0.05 ms | 99.3% | 1 MB |
| Chroma (HNSW) | 1,000 | 0.26 s | 0.67 ms | 0.93 ms | 100.0% | 1.29 ms | 100.0% | 3 MB |
| FAISS exact (flat) | 12,719 | 0.01 s | 0.44 ms | 0.48 ms | 100.0% | 0.08 ms | 100.0% | 13 MB |
| FAISS IVF | 12,719 | 0.12 s | 0.04 ms | 0.06 ms | 84.5% | 0.02 ms | 60.4% | 13 MB |
| FAISS HNSW | 12,719 | 0.61 s | 0.12 ms | 0.19 ms | 97.8% | 0.14 ms | 86.2% | 16 MB |
| Chroma (HNSW) | 12,719 | 3.11 s | 0.95 ms | 1.33 ms | 98.7% | 7.79 ms | 99.8% | 26 MB |
