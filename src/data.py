"""Load daily demand.

Source: UCI Machine Learning Repository, Online Retail dataset
(Chen, 2015). Transactions from a UK online retailer, 1 December 2010
to 9 December 2011. https://archive.ics.uci.edu/dataset/352/online+retail

The processed daily file in data/processed/ is derived from that source
so the project runs offline. Cleaning rules, applied in build_daily():
cancelled invoices (InvoiceNo starting with C), non-positive quantities
and non-positive prices are removed, and two exceptional single lines
above 10,000 units (74,215 and 80,995 units) are excluded because one
bulk line would otherwise dominate a whole day. Saturdays have zero
demand in the source (no trading) and are kept as genuine zero days.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_CSV = ROOT / "data" / "processed" / "daily_demand.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
MAX_LINE_QTY = 10_000


def build_daily(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Quantity"] <= MAX_LINE_QTY)]
    df = df[df["UnitPrice"] > 0]
    df["date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
    df["revenue"] = df["Quantity"] * df["UnitPrice"]
    daily = df.groupby("date").agg(
        units=("Quantity", "sum"),
        revenue=("revenue", "sum"),
        invoices=("InvoiceNo", "nunique"),
        lines=("InvoiceNo", "size"),
    )
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
    full = full.fillna(0)
    full.index.name = "date"
    return full


def download_and_build() -> pd.DataFrame:
    with urllib.request.urlopen(UCI_URL, timeout=120) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = [n for n in archive.namelist() if n.endswith(".xlsx")][0]
        with archive.open(name) as handle:
            raw = pd.read_excel(handle)
    return build_daily(raw)


def load_daily() -> pd.DataFrame:
    if DAILY_CSV.exists():
        df = pd.read_csv(DAILY_CSV, parse_dates=["date"], index_col="date")
        return df.asfreq("D")
    df = download_and_build()
    DAILY_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DAILY_CSV)
    return df
