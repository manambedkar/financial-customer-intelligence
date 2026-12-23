"""Load clean tables into DuckDB, build the dbt models, read the marts back."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb

PROJECT = Path(__file__).resolve().parent.parent / "warehouse"
MARTS = ["dim_customer", "customer_snapshots", "customer_category_spend",
         "monthly_category_spend", "monthly_activity"]


def choose_horizon(transactions):
    """60 days when there is enough history, shorter for shorter files. None = too little to model churn."""
    span = (transactions.txn_date.max() - transactions.txn_date.min()).days
    return None if span < 70 else min(60, span // 5)


def build(transactions, customers, horizon=None):
    """Everything lives in a temporary folder that is deleted before this returns."""
    horizon = horizon or choose_horizon(transactions) or 30
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "warehouse.duckdb")
        con = duckdb.connect(db)
        con.execute("create schema raw")
        con.register("t", transactions)
        con.register("c", customers)
        con.execute("create table raw.transactions as select * from t")
        con.execute("create table raw.customers as select * from c")
        con.close()

        # A separate process, because dbt keeps global state and the app serves several users at once.
        run = subprocess.run(
            [sys.executable, "-m", "dbt.cli.main", "build", "--quiet",
             "--project-dir", str(PROJECT), "--profiles-dir", str(PROJECT), "--target", "duckdb",
             "--target-path", os.path.join(tmp, "target"), "--log-path", os.path.join(tmp, "logs"),
             "--vars", json.dumps({"horizon_days": int(horizon)})],
            env={**os.environ, "DUCKDB_PATH": db}, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError("The data models failed to build:\n" + (run.stdout + run.stderr)[-3000:])

        con = duckdb.connect(db, read_only=True)
        out = {m: con.execute(f"select * from {m}").df() for m in MARTS}
        con.close()
    return out, horizon
