# Customer Intelligence

![CI](https://github.com/manambedkar/financial-customer-intelligence/actions/workflows/ci.yml/badge.svg)

Upload a CSV of transactions and find out who your customers are, who is about to leave, and what that would cost. Then ask questions in plain English.

It is free to run, needs no API key, and works on any file with a customer, a date and an amount. The demo opens with 12,719 made-up customers and 665,542 transactions.

![Asking which big spenders are at risk](docs/ask.png)

## What it does

- **Segments:** groups customers by behaviour and names each group.
- **Churn risk:** scores each active customer, says why, and ranks them by the money at stake.
- **Ask:** "Travel customers over 50 with good credit" becomes exact filters, shown on screen so you can check them.
- **Your data:** guesses your columns, handles bank-style exports (`-$1,234.50`, day-first dates, refunds), and reports every row it leaves out.
- **Export:** download any list as a CSV.

| Churn risk | Segments |
|---|---|
| ![Churn risk page](docs/risk.png) | ![Segments page](docs/segments.png) |

## Run it

Needs Python 3.13.

```bash
git clone https://github.com/manambedkar/financial-customer-intelligence.git
cd financial-customer-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To host it for free, see [docs/deploy.md](docs/deploy.md).

## How it works

```mermaid
flowchart LR
  CSV[Your CSV or<br/>demo data] --> I[Clean and<br/>check columns]
  I --> W[(DuckDB<br/>or BigQuery)]
  W --> D[dbt models and tests<br/>star schema + customer snapshots]
  D --> S[K-means<br/>segments]
  D --> C[Churn model]
  S --> P[Customer table<br/>and text profiles]
  C --> P
  P --> F[Exact filters]
  P --> V[FAISS vector search]
  Q[Question] --> F --> V --> A[Answer, table, CSV]
  L[Optional LLM] -.-> F
  L -.-> A
```

| Folder | What is in it |
|---|---|
| `app.py` | The Streamlit app |
| `fci/` | Cleaning, segments, churn, search and question answering |
| `warehouse/` | dbt project: staging, `dim_customer`, `dim_category`, `fct_transactions`, snapshots, tests |
| `eval/` | Question sets, retrieval evaluation, FAISS vs Chroma benchmark, results |

## Results

All on the demo data, which is synthetic. Real data will behave differently.

### Does it find the right customers?

105 questions, each with a SQL condition that defines the right answer. The score is the share of the top 10 results that are correct.

| Question set | Keyword search | Vector search only | This app, first run | This app, now |
|---|---:|---:|---:|---:|
| Holdout (25): written before the parser | 14% | 26% | 100% | 100% |
| Hard (25): slang, typos, negation | 14% | 23% | 34% | 100% |
| Final (30): written after fixing those | 13% | 19% | **67%** | 94% |

**67% is the number to trust.** It is the score on new questions before any fixes for them. "Now" includes fixes made after seeing the failures. The remaining 25 questions were used during development. One person wrote the questions and the parser, so an outside set would be a fairer test still.

Vector search alone does badly because embeddings cannot compare numbers: "income above 120k" and "income above 12k" look almost the same. So numbers and names become filters, and vectors only rank what is left. When the app does not use a word from your question, it tells you.

### Does the churn model work?

It trains on one period and is tested on the next, so it never sees the future; a test in `tests/test_pipeline.py` enforces this.

| Ranking customers by | AUC |
|---|---:|
| Logistic regression (used) | 0.853 |
| Gradient boosting | 0.849 |
| Days since last purchase only | 0.825 |

The riskiest 10% left at a rate of 25%, against 4.5% overall, and held 56% of everyone who left. The simpler model was as accurate as the complex one, and it can explain each score.

### FAISS or Chroma?

12,719 profiles, 256 dimensions. "Filtered" means searching within one city, which is what this app does most.

| Index | Build | Median query | Recall@10 | Filtered recall |
|---|---:|---:|---:|---:|
| **FAISS exact (used)** | 0.01 s | 0.44 ms | 100% | 100% |
| FAISS IVF | 0.12 s | 0.04 ms | 84.5% | 60.4% |
| FAISS HNSW | 0.61 s | 0.12 ms | 97.8% | 86.2% |
| Chroma (HNSW) | 3.11 s | 0.95 ms | 98.7% | 99.8% |

At this size exact search is already under a millisecond, so an approximate index gives up accuracy for speed nobody would notice. Chroma would earn its place with stored, frequently updated profiles. [Full results](eval/results/index_benchmark.md).

### Limits

- Segments overlap (silhouette 0.15). They are stable (adjusted Rand index 0.93 when refitted on random halves, where 1 is identical), but they are labels on a spectrum.
- Churn scores need at least 70 days of history and 100 active customers. Below that the app says so and does not guess.
- "Churn" means no purchase in the next 60 days (less for short files), not a closed account.
- Scores are for deciding who to contact. They are not suitable for credit, pricing or eligibility decisions.

## Optional: add a language model

The app can use an LLM to read awkward wording and write fuller answers. Groq offers free keys without a card, Ollama runs on your own computer, and Anthropic works with a paid key. The model sees only computed facts and up to 8 profiles, and any figure or customer ID it invents is flagged.

## Reproduce the numbers

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m fci.pipeline               # rebuild the demo and churn metrics
python eval/run_eval.py final        # or dev, holdout, hard
python eval/benchmark_index.py
```

The dbt models can also build in the free BigQuery sandbox: [docs/bigquery.md](docs/bigquery.md).
