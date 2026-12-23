import pandas as pd
import pytest

from fci import ingest


def test_messy_bank_export():
    raw = pd.DataFrame({
        "Posted Date": ["03/01/2026", "25/01/2026", "not a date", "26/01/2026", "27/01/2026", "28/01/2026"],
        "Account Number": ["7", "8", "9", "", "7", "8"],
        "Amount": ["-$1,234.50", "(20.00)", "-5", "-6", "n/a", "15.00"],
        "Merchant Category": [" Travel ", "FOOD", "food", "food", "food", None]})
    m = ingest.guess_columns(raw.columns, ingest.REQUIRED + ingest.OPTIONAL)
    assert (m["txn_date"], m["customer_id"], m["amount"], m["category"]) == tuple(raw.columns)
    tx, report = ingest.clean_transactions(raw, m)
    assert report["unreadable date"] == report["no customer"] == report["unreadable amount"] == 1
    assert report["rows kept"] == 3
    # Spending was negative, so it is flipped; the positive row becomes a refund. 25/01 proves day-first.
    assert tx.amount.tolist() == [1234.50, 20.00, -15.00]
    assert tx.txn_date.iloc[0] == pd.Timestamp("2026-01-03")
    assert tx.category.tolist() == ["travel", "food", "uncategorised"]


@pytest.mark.parametrize("text,value", [("1,234.56", 1234.56), ("$5", 5), ("(12.30)", -12.3), ("12.30-", -12.3), ("-€7.10", -7.1)])
def test_amounts(text, value):
    assert ingest.parse_amount(pd.Series([text]))[0] == pytest.approx(value)


def test_european_amounts():
    assert ingest.parse_amount(pd.Series(["1.234,56", "7,10"])).tolist() == [1234.56, 7.10]


def test_order_lines_with_one_id_are_not_duplicates():
    raw = pd.DataFrame({"id": ["1", "1", "1"], "c": ["a"] * 3, "d": ["2026-01-01"] * 3, "a": ["5", "5", "9"]})
    tx, report = ingest.clean_transactions(raw, {"transaction_id": "id", "customer_id": "c", "txn_date": "d", "amount": "a"})
    assert report["duplicate"] == 1 and len(tx) == 2


def test_clear_error_when_nothing_is_usable():
    raw = pd.DataFrame({"c": ["a"], "d": ["x"], "a": ["y"]})
    with pytest.raises(ValueError, match="No usable rows"):
        ingest.clean_transactions(raw, {"customer_id": "c", "txn_date": "d", "amount": "a"})
