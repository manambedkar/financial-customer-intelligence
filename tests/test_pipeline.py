import pandas as pd
import pytest

from fci import ingest, pipeline, warehouse


def test_every_customer_and_every_dollar_is_accounted_for(small, results):
    tx, _ = small
    assert len(results.customers) == tx.customer_id.nunique()
    assert results.customers.total_spend.sum() == pytest.approx(tx.amount.sum(), abs=0.01)
    assert results.customers.segment.notna().all()


def test_churn_model_beats_chance(results):
    m = results.info["churn"]
    assert m["scored"] and m["auc"] > 0.7
    active = results.customers[results.customers.risk_band != "Lapsed"]
    assert active.churn_prob.between(0, 1).all()


def test_past_snapshots_cannot_see_the_future(small):
    """Change everything after the training date: the training features must not move."""
    tx, cu = small
    marts, h = warehouse.build(tx, cu)
    snap = marts["customer_snapshots"]
    as_of = pd.Timestamp(snap[snap.periods_ago == 2].as_of.iloc[0])
    last = tx.txn_date.max()
    changed = tx.copy()
    later = (changed.txn_date > as_of) & (changed.txn_date < last)
    changed.loc[later, "amount"] = 99_999.0
    other = warehouse.build(changed, cu)[0]["customer_snapshots"]

    def past(s):
        return s[s.periods_ago == 2].drop(columns="churned").sort_values("customer_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(past(snap), past(other))


def test_minimal_file_without_categories_or_customer_details():
    tx = pd.DataFrame({"c": [f"u{i % 12}" for i in range(60)], "d": pd.date_range("2026-01-01", periods=60).astype(str), "a": range(1, 61)})
    clean, _ = ingest.clean_transactions(tx, {"customer_id": "c", "txn_date": "d", "amount": "a"})
    r = pipeline.run(clean, ingest.empty_customers())
    assert len(r.customers) == 12
    assert r.info["churn"]["scored"] is False            # too little history: says so instead of guessing
    assert (r.customers.risk_band == "Not scored").all()
    from fci.ask import Assistant
    assert "12" in Assistant(r.customers).answer("how many customers are there").text


def test_committed_demo_matches_the_code():
    r = pipeline.Results.load()
    assert r.info["customers"] == len(r.customers)
