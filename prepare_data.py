"""Clean the raw UCI Online Retail file and save the small file the app reads.
Run once: python prepare_data.py path/to/online-retail-dataset.csv"""
import sys
import pandas as pd

raw = pd.read_csv(sys.argv[1], encoding="latin1",
                  dtype={"CustomerID": str, "InvoiceNo": str, "StockCode": str})
raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], format="%m/%d/%Y %H:%M")

# Keep known customers and real products only (no postage, fees or manual entries)
df = raw.dropna(subset=["CustomerID"]).drop_duplicates()
df = df[df["StockCode"].str.match(r"^\d{5}") & (df["UnitPrice"] > 0)].copy()
df["revenue"] = df["Quantity"] * df["UnitPrice"]
df["is_cancel"] = df["InvoiceNo"].str.startswith("C")

# Remove a purchase when the same customer later cancelled the same product and quantity
key = ["CustomerID", "StockCode", "absq"]
df["absq"] = df["Quantity"].abs()
df = df.sort_values("InvoiceDate").reset_index().rename(columns={"index": "rid"})
buys, cancels = df[~df.is_cancel], df[df.is_cancel]
groups = {k: g[["rid", "InvoiceDate"]].values.tolist() for k, g in buys.groupby(key)}
drop, used = set(), set()
for rid, cust, sku, q, t in cancels[["rid"] + key + ["InvoiceDate"]].itertuples(index=False):
    for brid, bt in reversed(groups.get((cust, sku, q), [])):
        if bt <= t and brid not in used:
            used.add(brid); drop.update([brid, rid]); break
df = df[~df.rid.isin(drop)]

cols = ["CustomerID", "InvoiceNo", "StockCode", "InvoiceDate", "Country", "revenue", "is_cancel"]
df[cols].round({"revenue": 4}).to_csv("orders_clean.csv.gz", index=False)
print(f"Saved {len(df):,} rows")
