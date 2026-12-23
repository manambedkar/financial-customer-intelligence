# Customer Intelligence

![CI](https://github.com/manambedkar/financial-customer-intelligence/actions/workflows/ci.yml/badge.svg)

**[Try the live app]([https://YOUR-NEW-LINK.streamlit.app](https://financial-customer-intelligence-manasi.streamlit.app)**

Upload a CSV of transactions and find out who your customers are, who is about to leave, and what that would cost. Then ask questions in plain English.

It is free to run, needs no API key, and works on any file with a customer, a date and an amount. The demo opens with 12,719 made-up customers and 665,542 transactions.

![Asking which big spenders are at risk](docs/ask.png)

## What it does

- **Segments:** groups customers by behaviour and names each group.
- **Churn risk:** scores each active customer, says why, and ranks them by the money at stake.
- **Ask:** "Travel customers over 50 with good credit" becomes exact filters, shown on screen so you can check them.
- **Your data:** guesses your columns, handles bank-style exports (`-$1,234.50`, day-first dates, refunds), and reports every row it leaves out.
- **Export:** download any list as a CSV.

![Churn risk page](docs/risk.png)

## Run it

Needs Python 3.13.

```bash
git clone https://github.com/manambedkar/financial-customer-intelligence.git
cd financial-customer-intelligence
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, use `.venv\Scripts\activate` for the fourth line.

## How it works

```mermaid
flowchart TD
  A[Your CSV or the demo data] --> B[Clean and check columns]
  B --> C[(DuckDB + dbt models)]
  C --> D[Customer segments]
  C --> E[Churn scores]
  D --> F[Customer profiles]
  E --> F
  F --> G[Exact filters, then FAISS search]
  Q[Your question] --> G
  G --> H[Answer, table and CSV]
```

| Folder | What is in it |
|---|---|
| `app.py` | The Streamlit app |
| `fci/` | Cleaning, segments, churn, search and question answering |
| `warehouse/` | dbt project: staging, `dim_customer`, `dim_category`, `fct_transactions`, snapshots, tests |
| `eval/` | Question sets, retrieval evaluation, FAISS vs Chroma benchmark, results |

## Results

On the synthetic demo data:

| Question | Result |
|---|---|
| Does it find the right customers? | **67%** of top-10 results correct on 30 new questions, against 19% for vector search alone |
| Does the churn model work? | AUC **0.85**, tested on a later period. The riskiest 10% held 56% of the customers who left |
| FAISS or Chroma? | **FAISS exact search**: 0.44 ms per query with 100% recall, against 0.95 ms and 98.7% |

How these were measured, what was fixed afterwards, and the known limits: [docs/results.md](docs/results.md).

Churn scores are for deciding who to contact. They are not suitable for credit, pricing or eligibility decisions.

## Optional: add a language model

The app can use an LLM to read awkward wording and write fuller answers. Groq offers free keys without a card, Ollama runs on your own computer, and Anthropic works with a paid key. The model sees only computed facts and up to 8 profiles, and any figure or customer ID it invents is flagged.

## Go further

- [Host it for free](docs/deploy.md)
- [Run the data models on BigQuery's free sandbox](docs/bigquery.md)
- [Reproduce the numbers](docs/results.md#reproduce-the-numbers)
