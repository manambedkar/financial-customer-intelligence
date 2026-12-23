"""Turn somebody else's CSV into the two clean tables the warehouse expects."""
import re
import pandas as pd

REQUIRED = ["customer_id", "txn_date", "amount"]
OPTIONAL = ["transaction_id", "category", "channel"]
CUSTOMER_FIELDS = ["age", "income", "credit_score", "city"]

ALIASES = {
    "transaction_id": ["transactionid", "txnid", "orderid", "invoiceno", "invoice", "reference", "referencenumber"],
    "customer_id": ["customerid", "custid", "customer", "clientid", "client", "accountid", "account",
                    "accountnumber", "userid", "memberid", "email"],
    "txn_date": ["txndate", "transactiondate", "date", "orderdate", "invoicedate", "posteddate",
                 "postdate", "postingdate", "timestamp", "datetime", "createdat"],
    "amount": ["amount", "transactionamount", "txnamount", "total", "totalamount", "price", "value", "spend", "sales"],
    "category": ["category", "merchantcategory", "productcategory", "mcc", "type", "department"],
    "channel": ["channel", "isonline", "purchasechannel", "saleschannel", "entrymode"],
    "age": ["age", "customerage"],
    "income": ["income", "annualincome", "salary", "householdincome"],
    "credit_score": ["creditscore", "fico", "ficoscore"],
    "city": ["city", "location", "town", "branch"],
}


def guess_columns(columns, fields):
    """Best guess at which uploaded column holds each field. The user can override it."""
    norm = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in columns}
    out = {}
    for field in fields:
        out[field] = next((norm[a] for a in ALIASES[field] if a in norm and norm[a] not in out.values()), None)
    return out


def parse_amount(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype("string").str.strip()
    negative = t.str.match(r"^\(.*\)$|^-|.*-$").fillna(False)
    if t.str.contains(r",\d{2}\)?$", regex=True).mean() > 0.5:  # 1.234,56 style
        t = t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    number = pd.to_numeric(t.str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
    return number.where(~negative, -number).astype(float)


def parse_dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.astype("string").str.strip()
    lead = t.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}")
    first, second = (pd.to_numeric(lead[i], errors="coerce") for i in (0, 1))
    day_first = bool((first > 12).any() and not (second > 12).any())
    out = pd.to_datetime(t, format="mixed", dayfirst=day_first, errors="coerce", utc=True)
    return out.dt.tz_localize(None)


def clean_transactions(raw, mapping, flip_sign=None):
    """Returns (transactions, report). Nothing is dropped without being counted in the report."""
    missing = [f for f in REQUIRED if not mapping.get(f)]
    if missing:
        raise ValueError(f"Choose a column for: {', '.join(missing)}")
    df = pd.DataFrame({f: raw[mapping[f]] for f in REQUIRED + OPTIONAL if mapping.get(f)})
    report = {"rows in file": len(df)}

    df["customer_id"] = df["customer_id"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    df.loc[df.customer_id == "", "customer_id"] = pd.NA
    df["amount"] = parse_amount(df["amount"])
    df["txn_date"] = parse_dates(df["txn_date"]).dt.normalize()

    for col, label in [("customer_id", "no customer"), ("txn_date", "unreadable date"), ("amount", "unreadable amount")]:
        bad = df[col].isna()
        report[label] = int(bad.sum())
        df = df[~bad]
    zero = df.amount == 0
    report["zero amount"] = int(zero.sum())
    df = df[~zero]

    if "transaction_id" in df:
        # An order can have several lines, so only fully identical rows count as duplicates.
        dup = df.duplicated()
        report["duplicate"] = int(dup.sum())
        df = df[~dup]
    if df.empty:
        raise ValueError("No usable rows are left after cleaning. Check that the right columns are selected.")

    # Bank exports usually record spending as negative.
    if flip_sign is None:
        flip_sign = bool((df.amount < 0).mean() > 0.5)
    if flip_sign:
        df["amount"] = -df["amount"]
    report["sign flipped"] = flip_sign

    if "category" in df:
        cat = df["category"].astype("string").str.strip().str.lower().replace("", pd.NA).fillna("uncategorised")
        top = cat.value_counts().index[:12]
        df["category"] = cat.where(cat.isin(top), "other")
    else:
        df["category"] = "uncategorised"
    if "channel" in df:
        ch = df["channel"].astype("string").str.strip().str.lower()
        online = ch.str.contains(r"online|web|app|mobile|ecom|internet|^1$|^1\.0$|^true$|^yes$", regex=True)
        df["channel"] = online.map({True: "online", False: "in store"}).astype("string")
    else:
        df["channel"] = pd.Series(pd.NA, index=df.index, dtype="string")

    df = df.sort_values("txn_date", kind="stable").reset_index(drop=True)
    df["transaction_id"] = (df.index + 1).astype(str)
    report["rows kept"] = len(df)
    return df[["transaction_id", "customer_id", "txn_date", "amount", "category", "channel"]], report


def clean_customers(raw, mapping):
    if not mapping.get("customer_id"):
        raise ValueError("The customer file needs a customer ID column.")
    df = pd.DataFrame({"customer_id": raw[mapping["customer_id"]].astype("string").str.strip()
                       .str.replace(r"\.0$", "", regex=True)})
    for f in CUSTOMER_FIELDS:
        col = mapping.get(f)
        if f == "city":
            df[f] = raw[col].astype("string").str.strip() if col else pd.Series(pd.NA, index=raw.index, dtype="string")
        else:
            df[f] = parse_amount(raw[col]) if col else float("nan")
    return df[df.customer_id.notna() & (df.customer_id != "")].drop_duplicates("customer_id", keep="last")


def empty_customers():
    return pd.DataFrame({"customer_id": pd.Series(dtype="string"), "age": pd.Series(dtype=float),
                         "income": pd.Series(dtype=float), "credit_score": pd.Series(dtype=float),
                         "city": pd.Series(dtype="string")})
