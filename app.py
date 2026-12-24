import sqlite3
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Retention and LTV", layout="wide")


@st.cache_data
def load():
    return pd.read_csv(Path(__file__).parent / "orders_clean.csv.gz", parse_dates=["InvoiceDate"],
                       dtype={"CustomerID": str, "InvoiceNo": str, "StockCode": str})


@st.cache_data
def retention(orders):
    """Monthly cohort retention, calculated in SQL."""
    con = sqlite3.connect(":memory:")
    o = orders[["CustomerID", "InvoiceDate"]].copy()
    o["InvoiceDate"] = o["InvoiceDate"].dt.strftime("%Y-%m-%d")
    o.to_sql("orders", con, index=False)
    r = pd.read_sql("""
        WITH firsts AS (SELECT CustomerID, MIN(InvoiceDate) AS first_date FROM orders GROUP BY CustomerID),
        activity AS (
            SELECT DISTINCT o.CustomerID, strftime('%Y-%m', f.first_date) AS cohort,
                   (strftime('%Y', o.InvoiceDate) - strftime('%Y', f.first_date)) * 12
                 + (strftime('%m', o.InvoiceDate) - strftime('%m', f.first_date)) AS month_no
            FROM orders o JOIN firsts f ON f.CustomerID = o.CustomerID),
        sizes AS (SELECT cohort, COUNT(*) AS cohort_size FROM activity WHERE month_no = 0 GROUP BY cohort)
        SELECT a.cohort, a.month_no, s.cohort_size, COUNT(*) AS active
        FROM activity a JOIN sizes s ON s.cohort = a.cohort
        GROUP BY a.cohort, a.month_no""", con)
    r["retention"] = r["active"] / r["cohort_size"]
    # December 2011 has only 9 days of data, so leave it out
    r["month"] = [str(pd.Period(c, "M") + int(m)) for c, m in zip(r.cohort, r.month_no)]
    return r[r["month"] < "2011-12"].drop(columns="month")


def snapshot(df, cut, days=90):
    """Customer features known before `cut`, and what happened in the next `days`."""
    cut = pd.Timestamp(cut)
    h = df[df.InvoiceDate < cut]
    ho = h[~h.is_cancel]
    fut = df[(df.InvoiceDate >= cut) & (df.InvoiceDate < cut + pd.Timedelta(days=days))]
    recent = cut - pd.Timedelta(days=90)
    g = ho.groupby("CustomerID")
    f = pd.DataFrame({"recency": (cut - g.InvoiceDate.max()).dt.days,
                      "tenure": (cut - g.InvoiceDate.min()).dt.days,
                      "orders": g.InvoiceNo.nunique(), "products": g.StockCode.nunique()})
    add = lambda s: s.reindex(f.index).fillna(0)
    f["spend"] = add(h.groupby("CustomerID").revenue.sum()).clip(lower=0)
    f["spend_90d"] = add(h[h.InvoiceDate >= recent].groupby("CustomerID").revenue.sum()).clip(lower=0)
    f["orders_90d"] = add(ho[ho.InvoiceDate >= recent].groupby("CustomerID").InvoiceNo.nunique())
    f["avg_order"] = f.spend / f.orders
    X = f.copy()
    logs = [c for c in X.columns if c != "tenure"]
    X[logs] = np.log1p(X[logs])
    bought = f.index.isin(fut[~fut.is_cancel].CustomerID.unique()).astype(int)
    revenue = add(fut.groupby("CustomerID").revenue.sum()).clip(lower=0)
    return f, X, bought, revenue


@st.cache_data
def predict(df):
    """Train on history to 11 Jun 2011, test on 10 Sep 2011 onwards."""
    _, X_tr, y_tr, _ = snapshot(df, "2011-06-11")
    f, X_te, y_te, rev = snapshot(df, "2011-09-10")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    return f.assign(probability=model.predict_proba(X_te)[:, 1], bought=y_te, future_revenue=rev)


data = load()
st.title("Customer retention and lifetime value")
st.caption("UCI Online Retail (public data): a UK online gift retailer, December 2010 to December 2011. "
           "Value means revenue after cancellations, not profit.")

scope = st.selectbox("Customers", ["All countries", "United Kingdom", "Outside the UK"])
if scope == "All countries":
    df = data
else:
    uk = data.Country.eq("United Kingdom")
    df = data[uk if scope == "United Kingdom" else ~uk]
orders = df[~df.is_cancel]

ltv = df.groupby("CustomerID").revenue.sum()
ltv = ltv[ltv > 0].sort_values(ascending=False)
share = ltv.cumsum() / ltv.sum()
r = retention(orders)
# The Dec 2010 group mixes new and existing customers, so averages start from January 2011
new = r[r.cohort >= "2011-01"]
m1 = new[new.month_no == 1]

a, b, c, d = st.columns(4)
a.metric("Customers", f"{orders.CustomerID.nunique():,}")
b.metric("Average revenue per customer", f"£{ltv.mean():,.0f}")
c.metric("New customers ordering the next month", f"{m1.active.sum() / m1.cohort_size.sum():.0%}")
d.metric("Revenue from the top 20%", f"{share.iloc[int(np.ceil(len(ltv) * .2)) - 1]:.0%}")

tab1, tab2, tab3 = st.tabs(["Retention", "Customer value", "Who will buy again"])

with tab1:
    st.subheader("Share of each group ordering again")
    x, y = alt.X("month_no:O", title="Months since first order", axis=alt.Axis(labelAngle=0)), alt.Y("cohort:O", title="Month of first order")
    base = alt.Chart(r[r.month_no > 0]).encode(x=x, y=y)
    hi = float(r[r.month_no > 0].retention.max())
    heat = base.mark_rect().encode(
        color=alt.Color("retention:Q", title="Ordering", scale=alt.Scale(scheme="blues", domain=[0, hi]), legend=alt.Legend(format=".0%")),
        tooltip=[alt.Tooltip("cohort", title="First order"), alt.Tooltip("month_no", title="Months later"),
                 alt.Tooltip("cohort_size", title="Customers"), alt.Tooltip("retention", title="Ordering", format=".1%")])
    text = base.mark_text().encode(text=alt.Text("retention:Q", format=".0%"),
                                   color=alt.condition(alt.datum.retention > hi * .6, alt.value("white"), alt.value("#1f2937")))
    st.altair_chart((heat + text).properties(height=420), width="stretch")
    st.caption("The December 2010 group includes customers who had bought before the data starts, so it looks better than the others.")

with tab2:
    st.subheader("How much revenue comes from your best customers?")
    pct = st.slider("Top customers (%)", 1, 100, 20)
    st.markdown(f"The top **{pct}%** of customers bring in **{share.iloc[int(np.ceil(len(ltv) * pct / 100)) - 1]:.0%}** of revenue.")
    curve = pd.DataFrame({"customers": np.arange(1, len(ltv) + 1) / len(ltv), "revenue": share.values})
    curve = curve.iloc[np.unique(np.linspace(0, len(curve) - 1, 400).astype(int))]
    line = alt.Chart(curve).mark_line().encode(
        x=alt.X("customers:Q", title="Customers, highest value first", axis=alt.Axis(format="%")),
        y=alt.Y("revenue:Q", title="Share of revenue", axis=alt.Axis(format="%")))
    rule = alt.Chart(pd.DataFrame({"customers": [pct / 100]})).mark_rule(strokeDash=[5, 4], color="grey").encode(x="customers:Q")
    st.altair_chart((line + rule).properties(height=380), width="stretch")

with tab3:
    st.subheader("If you can only contact some customers, who should it be?")
    st.write("The model learns from history up to June 2011, then ranks customers in September 2011. "
             "Results below show what those customers really did over the next 90 days.")
    s = predict(df)
    n_pct = st.slider("Customers to contact (%)", 5, 100, 30, step=5)
    n = max(1, int(len(s) * n_pct / 100))
    rows = []
    for name, score in {"Model": s.probability, "Most recent buyers": -s.recency, "Biggest past spenders": s.spend}.items():
        pick = s.loc[score.sort_values(ascending=False, kind="stable").index[:n]]
        rows.append({"Method": name, "Bought again": pick.bought.mean(),
                     "Repeat buyers found": pick.bought.sum() / s.bought.sum(),
                     "Future revenue captured": pick.future_revenue.sum() / s.future_revenue.sum()})
    st.dataframe(pd.DataFrame(rows).style.format({k: "{:.0%}" for k in ["Bought again", "Repeat buyers found", "Future revenue captured"]}),
                 hide_index=True, width="stretch")
    st.caption(f"Contacting {n:,} of {len(s):,} customers. Without any targeting, {s.bought.mean():.0%} bought again.")
    st.info("Across all customers, the model is usually best at finding who will buy again. For future revenue, ranking by past spend works about as well.")
    out = s.sort_values("probability", ascending=False).head(n)[["probability", "recency", "orders", "spend"]].reset_index()
    out.columns = ["Customer", "Chance of buying again", "Days since last order", "Orders", "Spend so far (£)"]
    st.download_button("Download contact list", out.round(3).to_csv(index=False), "contact_list.csv", "text/csv")
