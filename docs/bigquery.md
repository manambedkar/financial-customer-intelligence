# Run the data models on BigQuery

The same dbt models that run on DuckDB inside the app can build in BigQuery. The
BigQuery sandbox is free and does not ask for a card: 10 GB of storage and 1 TB of
queries a month. Sandbox tables expire after 60 days, so rerun the build if they vanish.

1. Open https://console.cloud.google.com/bigquery, accept the sandbox, and create a project. Note its ID.
2. Install the [gcloud CLI](https://cloud.google.com/sdk/docs/install), then:

   ```bash
   gcloud auth application-default login
   pip install -r requirements-dev.txt
   export GCP_PROJECT=your-project-id      # Windows PowerShell: $env:GCP_PROJECT="your-project-id"
   python warehouse/load_bigquery.py
   dbt build --project-dir warehouse --profiles-dir warehouse --target bigquery
   ```

`dbt build` creates the tables and runs the same data tests, including the one that checks
that total spend matches the raw data to the cent.

Status: the models compile to valid BigQuery SQL. They have not yet been run against a live project.
