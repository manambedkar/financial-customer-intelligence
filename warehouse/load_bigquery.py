"""Load the demo data into BigQuery, ready for `dbt build --target bigquery`. See docs/bigquery.md."""
import os
import sys
from pathlib import Path

from google.cloud import bigquery

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fci import demo  # noqa: E402

DATASET = "customer_intelligence"


def main():
    client = bigquery.Client(project=os.environ["GCP_PROJECT"])
    client.create_dataset(DATASET, exists_ok=True)
    # Load jobs are free, and unlike INSERT statements they are allowed in the sandbox.
    config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    for name, frame in zip(("raw_transactions", "raw_customers"), demo.generate()):
        client.load_table_from_dataframe(frame, f"{DATASET}.{name}", job_config=config).result()
        print(f"{name}: {len(frame):,} rows")


if __name__ == "__main__":
    main()
