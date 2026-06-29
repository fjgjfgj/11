#!/usr/bin/env python3
"""通过 yfinance 下载 49 只 ETF 日线 OHLCV 数据，保存到 raw/ETF/daily/"""

import os
import sys
import time
from pathlib import Path

# Proxy for yfinance (Yahoo Finance is foreign site)
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DAILY_DIR = ROOT / "raw" / "ETF" / "daily"
DAILY_DIR.mkdir(parents=True, exist_ok=True)

# Load ETF codes from config
with open(ROOT / "configs" / "combo_wfo_config.yaml") as f:
    config = yaml.safe_load(f)

SYMBOLS = config["data"]["symbols"]
START_DATE = "2020-01-01"
END_DATE = "2026-06-26"

def to_yf_ticker(code: str) -> str:
    """Convert '510300' → '510300.SS', '159915' → '159915.SZ'

    Shanghai codes start with 5 (e.g., 510300, 512480, 588000).
    Shenzhen codes start with 1 (e.g., 159915, 159920).
    """
    if code.startswith("5") or code.startswith("51"):
        return f"{code}.SS"
    else:
        return f"{code}.SZ"

print(f"Downloading {len(SYMBOLS)} ETFs via yfinance: {START_DATE} ~ {END_DATE}")
print("=" * 60)

success, failed = 0, 0

for i, code in enumerate(SYMBOLS):
    label = f"[{i+1}/{len(SYMBOLS)}] {code}"
    yf_ticker = to_yf_ticker(code)

    # Check existing
    existing = list(DAILY_DIR.glob(f"{code}_daily_*.parquet"))
    if existing:
        df_existing = pd.read_parquet(existing[0])
        last_date = str(int(df_existing["trade_date"].max()))
        if last_date >= "20260210":
            print(f"{label} — SKIP (up to date)")
            success += 1
            continue

    try:
        data = yf.download(yf_ticker, start=START_DATE, end=END_DATE, progress=False, auto_adjust=True)

        if data.empty:
            print(f"{label} — FAILED (empty)")
            failed += 1
            continue

        # yfinance returns multi-level columns when downloading single ticker
        # Flatten: drop ticker level
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)

        # Build output DataFrame
        df = pd.DataFrame()
        df["trade_date"] = pd.to_datetime(data.index).strftime("%Y%m%d").astype(int)
        df["adj_open"] = data["Open"].values.round(4)
        df["adj_high"] = data["High"].values.round(4)
        df["adj_low"] = data["Low"].values.round(4)
        df["adj_close"] = data["Close"].values.round(4)
        df["vol"] = data["Volume"].values.astype("int64")

        df = df.dropna(subset=["adj_close"]).sort_values("trade_date").reset_index(drop=True)

        if len(df) < 100:
            print(f"{label} — FAILED (only {len(df)} rows)")
            failed += 1
            continue

        # Save
        min_d = int(df["trade_date"].min())
        max_d = int(df["trade_date"].max())
        fname = f"{code}_daily_{min_d}_{max_d}.parquet"
        fpath = DAILY_DIR / fname
        df.to_parquet(fpath, index=False)
        print(f"{label} — OK ({len(df)} rows, {min_d} ~ {max_d})")

        for old in existing:
            if old != fpath:
                old.unlink()
        success += 1

    except Exception as e:
        print(f"{label} — FAILED: {type(e).__name__}: {e}")
        failed += 1

    # Be gentle to Yahoo
    time.sleep(0.3)

print("=" * 60)
print(f"DONE: {success} OK, {failed} failed")
