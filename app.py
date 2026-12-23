"""Streamlit app.   streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fci import ingest, pipeline
from fci.ask import LABEL, Assistant
from fci.llm import LLM, PROVIDERS, LLMError, filters_from_llm, write_answer

st.set_page_config(page_title="Customer Intelligence", page_icon=":material/insights:", layout="wide")

BLUE, GREY = "#257de0", "#9c9c9c"
BLUES = [[0, "#eef5fe"], [0.25, "#b6d5f8"], [0.5, "#6aabf1"], [0.75, "#257de0"], [1, "#0f4a96"]]
COLUMNS = {
    "customer_id": st.column_config.TextColumn("Customer"),
    "segment": "Segment", "risk_band": "Risk", "risk_reason": "Why", "city": "City", "top_category": "Top category",
    "age": st.column_config.NumberColumn("Age", format="%d"),
    "income": st.column_config.NumberColumn("Income", format="$%,d"),
    "credit_score": st.column_config.NumberColumn("Credit score", format="%d"),
    "total_spend": st.column_config.NumberColumn("Total spend", format="$%,d"),
    "avg_ticket": st.column_config.NumberColumn("Avg purchase", format="$%,d"),
    "spend_at_risk": st.column_config.NumberColumn("Spend at risk", format="$%,d"),
    "churn_prob": st.column_config.ProgressColumn("Churn risk", format="percent", min_value=0, max_value=1),
    "txn_count": st.column_config.NumberColumn("Transactions"),
    "recency_days": st.column_config.NumberColumn("Days since purchase"),
}


# ---- data ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the demo data…")
def demo_results():
    return pipeline.Results.load()


@st.cache_resource(show_spinner="Reading the customer profiles…")
def demo_assistant():
    return Assistant(demo_results().customers)


def results():
    return st.session_state.get("results") or demo_results()


def assistant():
    if "results" not in st.session_state:
        return demo_assistant()
    if "assistant" not in st.session_state:
        with st.spinner("Reading the customer profiles…"):
            st.session_state.assistant = Assistant(st.session_state.results.customers)
    return st.session_state.assistant


# ---- helpers ------------------------------------------------------------------------

def md(text):
    """Streamlit reads $...$ as maths, which garbles any sentence with two prices in it."""
    return text.replace("$", "\\$")


def money(v):
    return f"${v / 1e6:,.1f}M" if abs(v) >= 1e6 else f"${v / 1e3:,.0f}K" if abs(v) >= 1e4 else f"${v:,.0f}"


def show(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=False, bargap=0.35)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def bars(labels, values, text, hover, height=None):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=BLUE, cornerradius=4), text=text,
                           textposition="outside", cliponaxis=False, hovertemplate=hover))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(visible=False, range=[0, max(values) * 1.2 if len(values) and max(values) > 0 else 1])
    show(fig, height or 60 + 34 * len(labels))


def line(x, y, prefix, label):
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=dict(color=BLUE, width=2),
                               hovertemplate=f"%{{x|%b %Y}}<br>{prefix}%{{y:,.0f}} {label}<extra></extra>"))
    fig.update_layout(hovermode="x")
    fig.update_yaxes(rangemode="tozero", tickprefix=prefix, tickformat="~s")
    show(fig, 260)


def table(df, columns, **kw):
    columns = [c for c in columns if c in df and df[c].notna().any()]
    df = df.assign(churn_prob=df.churn_prob.round(2)) if "churn_prob" in columns else df
    st.dataframe(df[columns], hide_index=True, width="stretch", column_config=COLUMNS, **kw)


def download(df, name, label):
    keep = [c for c in ["customer_id", "segment", "risk_band", "churn_prob", "risk_reason", "spend_at_risk", "total_spend",
                        "txn_count", "recency_days", "top_category", "age", "income", "credit_score", "city"]
            if c in df and df[c].notna().any()]
    st.download_button(label, df[keep].to_csv(index=False).encode(), name, "text/csv", icon=":material/download:")


# ---- pages --------------------------------------------------------------------------

def overview():
    r = results()
    c = r.customers
    st.title("Overview")
    lapsed = (c.risk_band == "Lapsed").mean()
    k = st.columns(4)
    k[0].metric("Customers", f"{len(c):,}")
    k[1].metric("Net spend", money(c.total_spend.sum()))
    k[2].metric("Average purchase", f"${r.category_spend.spend.sum() / r.category_spend.txn_count.sum():,.0f}")
    k[3].metric("Lapsed customers", f"{lapsed:.0%}" if lapsed or r.info["churn"]["scored"] else "n/a",
                help=f"No purchase in the last {r.info['horizon_days']} days of the data.")

    # A month that is only half covered looks like a collapse in sales, so leave it out.
    m = r.monthly.copy()
    first, last = pd.Timestamp(r.info["first_date"]), pd.Timestamp(r.info["last_date"])
    whole = m[~((m.month == first.replace(day=1)) & (first.day > 3))
              & ~((m.month == last.replace(day=1)) & (last.day < last.days_in_month - 2))]
    if len(whole) >= 3:
        a, b = st.columns(2)
        with a:
            st.subheader("Spend per month")
            line(whole.month, whole.spend, "$", "")
        with b:
            st.subheader("Active customers per month")
            line(whole.month, whole.active_customers, "", "customers")
        if len(whole) < len(m):
            st.caption("Partly covered months are left out.")

    cat = r.category_spend.groupby("category").agg(spend=("spend", "sum"), n=("txn_count", "sum")).sort_values("spend", ascending=False)
    if len(cat) > 1:
        a, b = st.columns(2)
        with a:
            st.subheader("Spend by category")
            bars(cat.index, cat.spend, [money(v) for v in cat.spend], "%{y}: $%{x:,.0f}<extra></extra>")
        with b:
            st.subheader("Transactions by category")
            bars(cat.index, cat.n, [f"{v:,}" for v in cat.n], "%{y}: %{x:,} transactions<extra></extra>")


def segments():
    r = results()
    c = r.customers
    info = r.info["segments"]
    st.title("Segments")
    if info["k"] == 1:
        st.info("There are too few customers here to split into meaningful groups. At least 40 are needed.")
        return
    g = c.groupby("segment").agg(customers=("customer_id", "size"), spend=("total_spend", "sum"),
                                 avg_spend=("total_spend", "mean"), purchases=("txn_count", "mean"),
                                 lapsed=("risk_band", lambda s: (s == "Lapsed").mean())).sort_values("spend", ascending=False)
    a, b = st.columns(2)
    with a:
        st.subheader("Customers")
        bars(g.index, g.customers, [f"{v:,}" for v in g.customers], "%{y}: %{x:,} customers<extra></extra>")
    with b:
        st.subheader("Total spend")
        bars(g.index, g.spend, [money(v) for v in g.spend], "%{y}: $%{x:,.0f}<extra></extra>")

    mix = r.category_spend.merge(c[["customer_id", "segment"]], on="customer_id")
    mix = mix.pivot_table(index="segment", columns="category", values="spend", aggfunc="sum").fillna(0)
    if mix.shape[1] > 1:
        mix = mix.div(mix.sum(axis=1), axis=0).loc[g.index]
        mix = mix[mix.sum().sort_values(ascending=False).index]
        st.subheader("Where each segment's money goes")
        fig = go.Figure(go.Heatmap(z=mix.values, x=mix.columns, y=mix.index, colorscale=BLUES, showscale=False, xgap=2, ygap=2,
                                   texttemplate="%{z:.0%}", hovertemplate="%{y}<br>%{x}: %{z:.1%} of spend<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(fig, 80 + 42 * len(mix))

    st.subheader("Look inside a segment")
    pick = st.selectbox("Segment", g.index, label_visibility="collapsed")
    s, d = g.loc[pick], c[c.segment == pick]
    k = st.columns(4)
    k[0].metric("Customers", f"{int(s.customers):,}")
    k[1].metric("Average spend", f"${s.avg_spend:,.0f}")
    k[2].metric("Average transactions", f"{s.purchases:,.0f}")
    k[3].metric("Lapsed", f"{s.lapsed:.0%}")
    d = d.sort_values("total_spend", ascending=False)
    table(d.head(100), ["customer_id", "total_spend", "txn_count", "avg_ticket", "top_category", "risk_band", "age", "income", "city"], height=280)
    download(d, "segment.csv", f"Download all {len(d):,} customers")

    with st.expander("How were these groups made?"):
        best = info["silhouette_by_k"][str(info["k"])] if str(info["k"]) in info["silhouette_by_k"] else info["silhouette_by_k"][info["k"]]
        st.write(f"K-means on {info['n_features']} behaviour features, trying 4 to 7 groups and keeping the {info['k']} that separate best. "
                 f"Separation (silhouette) is {best:.2f} on a scale where 1 is perfectly distinct and 0 is overlapping. "
                 f"Refitting on random halves of the customers gives nearly the same groups when this score is close to 1: {info['stability_ari']:.2f}.")
        if best < 0.25:
            st.write("The groups overlap: they are useful labels for a spectrum of behaviour, not separate species of customer.")


def risk():
    r = results()
    c = r.customers
    info = r.info["churn"]
    st.title("Churn risk")
    if not info["scored"]:
        st.info("There isn't enough history here to predict churn honestly. It needs at least 70 days of transactions, "
                "100 active customers, and some customers who stopped buying.")
        return
    h = info["horizon_days"]
    st.write(f"Who is likely to make no purchase in the next {h} days, and how much spending goes with them.")
    active = c[c.churn_prob.notna()]
    high = active[active.risk_band == "High"]
    k = st.columns(4)
    k[0].metric("Active customers", f"{len(active):,}")
    k[1].metric("High risk", f"{len(high):,}")
    k[2].metric("Spend at risk", money(active.spend_at_risk.sum()),
                help=f"Churn risk × spend in the last {h} days, added up over active customers.")
    k[3].metric("Already lapsed", f"{(c.risk_band == 'Lapsed').sum():,}", help=f"No purchase for {h} days or more. Not scored.")

    a, b = st.columns(2)
    seg = active.groupby("segment").agg(p=("churn_prob", "mean"), v=("spend_at_risk", "sum"))
    with a:
        st.subheader("Average churn risk by segment")
        s = seg.sort_values("p", ascending=False)
        bars(s.index, s.p, [f"{v:.1%}" for v in s.p], "%{y}: %{x:.1%}<extra></extra>")
    with b:
        st.subheader("Spend at risk by segment")
        s = seg.sort_values("v", ascending=False)
        bars(s.index, s.v, [money(v) for v in s.v], "%{y}: $%{x:,.0f}<extra></extra>")

    st.subheader("Who to contact first")
    f = st.columns([2, 3])
    bands = f[0].multiselect("Risk", ["High", "Medium", "Low"], default=["High"])
    segs = f[1].multiselect("Segment", sorted(active.segment.unique()), placeholder="All segments")
    d = active[active.risk_band.isin(bands) & (active.segment.isin(segs) if segs else True)].sort_values("spend_at_risk", ascending=False)
    st.caption(f"{len(d):,} customers, the most money at stake first.")
    table(d.head(200), ["customer_id", "churn_prob", "spend_at_risk", "risk_reason", "segment", "recency_days", "total_spend"], height=380)
    download(d, "churn_risk.csv", f"Download all {len(d):,}")

    with st.expander("How good is this prediction?"):
        st.write(f"The model learned from an earlier period and was tested on the {h} days that followed, on "
                 f"{info['test_customers']:,} customers. In that test:")
        st.markdown(f"- The 10% of customers it ranked riskiest left at a rate of **{info['top_decile_churn_rate']:.0%}**, "
                    f"against {info['base_rate']:.1%} overall.\n"
                    f"- That 10% contained **{info['top_decile_share_of_churners']:.0%}** of everyone who left.\n"
                    f"- Ranking quality (AUC) was **{info['auc']:.2f}**. Sorting by days since last purchase alone scores {info['auc_recency_only']:.2f}, "
                    f"and 0.50 is a coin toss.")
        st.write(f"High means at least {info['high_threshold']:.0%} likely to leave and Medium at least {info['medium_threshold']:.0%}: "
                 "about twice the usual rate, and the usual rate. Most High customers will still stay.")
        if info["auc"] < info["auc_recency_only"] + 0.01:
            st.warning("On this data the model does no better than sorting by days since last purchase.")


def ask():
    st.title("Ask about your customers")
    a = assistant()
    df = a.df
    examples = ["Which big spenders are at high risk of leaving?", "How many customers haven't bought in 60 days?",
                "Which segment has the highest churn risk?"]
    if a.categories and df.age.notna().any():
        examples.insert(2, f"{a.categories[0].capitalize()} customers over 50 with good credit" if df.credit_score.notna().any()
                        else f"{a.categories[0].capitalize()} customers over 50")

    with st.expander("Add a language model (optional)"):
        st.write("Everything here works without one. Adding one helps with unusual wording and writes fuller answers. "
                 "Groq gives out free keys at console.groq.com with no card.")
        cols = st.columns(3)
        provider = cols[0].selectbox("Provider", ["None", *PROVIDERS])
        llm = None
        if provider != "None":
            local = provider.startswith("Ollama")
            key = "" if local else cols[1].text_input("API key", type="password")
            model = cols[2].text_input("Model", PROVIDERS[provider][1])
            st.caption("Your key stays in this browser session and is not saved. "
                       + ("Ollama only works when you run this app on your own computer." if local else
                          "Your question, the names of your segments, categories and cities, and up to 8 matching customer profiles are sent to the provider."))
            if key or local:
                llm = LLM(provider, key, model)

    picked = st.pills("Try one", examples, label_visibility="collapsed")
    typed = st.chat_input("Ask in plain English")
    if typed:
        st.session_state.question = typed
    elif picked and picked != st.session_state.get("last_pick"):
        st.session_state.question = picked
    st.session_state.last_pick = picked
    text = st.session_state.get("question", "").strip()
    if not text:
        return

    st.subheader(md(text))
    filters = None
    if llm:
        try:
            with st.spinner("Reading the question…"):
                filters = filters_from_llm(llm, a, text)
        except LLMError as e:
            st.warning(f"{e} Answering without the language model.")
            llm = None
    ans = a.answer(text, filters)
    q = ans.question

    if q.filters:
        st.markdown(md("Looked for: " + " · ".join(f"**{x}**" for x in q.filters)))
    if q.unused and not ans.semantic:
        st.warning("These words had no effect on the result: " + ", ".join(q.unused) + ". Check that the conditions above are what you meant.")
    st.markdown(md(ans.text))

    if llm and ans.matched and ans.facts:
        try:
            with st.spinner("Writing the answer…"):
                reply, problems = write_answer(llm, a, text, ans)
            st.markdown(md(reply))
            if problems:
                st.warning("Not found in the data, so don't rely on it: " + ", ".join(problems))
        except LLMError as e:
            st.warning(str(e))

    if ans.table.empty:
        return
    if q.intent == "breakdown":
        t = ans.table
        label = t.columns[0]
        value = t.columns[2] if q.measure else "customers"
        if q.measure in ("churn_prob", "online_share"):
            text_labels = [f"{v:.1%}" for v in t[value]]
        elif q.measure in ("total_spend", "income", "avg_ticket"):
            text_labels = [f"${v:,.0f}" for v in t[value]]
        else:
            text_labels = [f"{v:,.0f}" for v in t[value]]
        bars(t[label].astype(str), t[value].astype(float).tolist(), text_labels, "%{y}: %{text}<extra></extra>")
        return
    extra = [x.column for x in q.filters if x.column in COLUMNS]
    table(ans.table, list(dict.fromkeys(["customer_id", "segment", *extra, "total_spend", "risk_band", "churn_prob", "top_category",
                                         "recency_days"])))
    if ans.matched > len(ans.table):
        st.caption(f"Showing {len(ans.table)} of {ans.matched:,}.")
    if not ans.semantic and ans.matched > 1:
        download(ans.all_rows, "customers.csv", f"Download all {ans.matched:,}")


SAMPLE = """date,customer,amount,category
2026-01-03,A-101,-42.10,Groceries
2026-01-03,A-102,-18.00,Restaurants
2026-01-05,A-101,-310.00,Travel
"""


def read_csv(file):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            file.seek(0)
            return pd.read_csv(file, sep=None, engine="python", encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError("unreadable")


def pick_columns(raw, fields, required, key):
    """One dropdown per field, pre-filled with the best guess."""
    guess = ingest.guess_columns(raw.columns, fields)
    options = ["(none)", *raw.columns]
    names = {"txn_date": "Date", "transaction_id": "Transaction ID", "customer_id": "Customer ID", "channel": "Online / in store"}
    cols, out = st.columns(3), {}
    for i, f in enumerate(fields):
        label = names.get(f, LABEL.get(f, f).capitalize()) + (" *" if f in required else "")
        v = cols[i % 3].selectbox(label, options, options.index(guess[f]) if guess[f] is not None else 0, key=f"{key}_{f}")
        out[f] = None if v == "(none)" else v
    return out


def your_data():
    st.title("Use your own data")
    if "results" in st.session_state:
        i = st.session_state.results.info
        st.success(f"Showing your data: {i['customers']:,} customers, {i['transactions']:,} transactions, {i['first_date']} to {i['last_date']}.")
        if st.button("Clear it and go back to the demo"):
            for k in ("results", "assistant", "question", "report"):
                st.session_state.pop(k, None)
            st.rerun()
        if rep := st.session_state.get("report"):
            dropped = {k: v for k, v in rep.items() if k not in ("rows in file", "rows kept", "sign flipped") and v}
            st.write(f"Kept {rep['rows kept']:,} of {rep['rows in file']:,} rows." +
                     (" Left out: " + ", ".join(f"{v:,} with {k}" if k != "duplicate" else f"{v:,} exact duplicates" for k, v in dropped.items()) + "." if dropped else ""))
            if rep["sign flipped"]:
                st.write("Most amounts were negative, so negative was read as spending and positive as refunds.")
        st.divider()

    st.write("Upload a CSV with one row per transaction. It needs a customer, a date and an amount; a category column makes segments far more useful.")
    st.info("Your file is used only for this session. A temporary copy is made during the analysis and deleted when it finishes. "
            "Even so, don't upload real names or account numbers to a shared website. For sensitive data, run the app on your own computer.", icon=":material/lock:")
    st.download_button("See an example file", SAMPLE, "example.csv", "text/csv")

    up = st.file_uploader("Transactions CSV", type=["csv", "txt"])
    if not up:
        return
    try:
        raw = read_csv(up)
    except Exception:
        st.error("That file could not be read as a CSV.")
        return
    st.dataframe(raw.head(5), hide_index=True)
    st.subheader("Match your columns")
    mapping = pick_columns(raw, ["customer_id", "txn_date", "amount", "category", "channel", "transaction_id"], ingest.REQUIRED, "t")

    up2 = st.file_uploader("Customer details CSV (optional: age, income, credit score, city)", type=["csv", "txt"])
    raw2, mapping2 = None, None
    if up2:
        try:
            raw2 = read_csv(up2)
        except Exception:
            st.error("The customer file could not be read as a CSV.")
            return
        mapping2 = pick_columns(raw2, ["customer_id", *ingest.CUSTOMER_FIELDS], ["customer_id"], "c")

    if st.button("Analyse", type="primary"):
        try:
            with st.status("Cleaning the file…") as status:
                tx, report = ingest.clean_transactions(raw, mapping)
                cu = ingest.clean_customers(raw2, mapping2) if raw2 is not None else ingest.empty_customers()
                status.update(label="Building the data models, segments and risk scores…")
                res = pipeline.run(tx, cu)
        except ValueError as e:
            st.error(str(e))
            return
        except RuntimeError:
            st.error("Something in this file broke the data models. Check that the date and amount columns are right.")
            return
        st.session_state.update(results=res, report=report)
        st.session_state.pop("assistant", None)
        st.session_state.pop("question", None)
        st.rerun()


page = st.navigation([
    st.Page(overview, title="Overview", icon=":material/monitoring:", default=True),
    st.Page(segments, title="Segments", icon=":material/groups:"),
    st.Page(risk, title="Churn risk", icon=":material/warning:"),
    st.Page(ask, title="Ask", icon=":material/chat:"),
    st.Page(your_data, title="Use your own data", icon=":material/upload_file:"),
])
with st.sidebar:
    if "results" in st.session_state:
        st.caption("Showing your uploaded data.")
    else:
        st.caption("Showing demo data: made-up customers, no real people. Upload your own under “Use your own data”.")
page.run()
