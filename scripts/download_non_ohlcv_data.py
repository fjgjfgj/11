#!/usr/bin/env python3
"""通过 AkShare 下载非 OHLCV 数据：基金份额 + 融资融券，保存为 DataLoader 期望的 parquet 格式

用法:
    uv run python scripts/download_non_ohlcv_data.py

输出:
    raw/ETF/fund_share/fund_share_{code}.parquet  — 49 files
    raw/ETF/margin/margin_pool43_2020_now.parquet  — 1 file (long format)
"""

import os
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

# ESSENTIAL for AkShare to bypass broken system proxy for Chinese sites
import requests
import urllib3

import akshare as ak
import numpy as np
import pandas as pd
import yaml

# ── Helpers ──────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
RAW_ETF = ROOT / "raw" / "ETF"

with open(ROOT / "configs" / "combo_wfo_config.yaml") as f:
    CONFIG = yaml.safe_load(f)

ALL_CODES = CONFIG["data"]["symbols"]  # bare 6-digit codes
START_DATE = "2020-01-01"
END_DATE = "2026-06-26"

# Split codes by exchange
SH_CODES = [c for c in ALL_CODES if c.startswith("5")]
SZ_CODES = [c for c in ALL_CODES if c.startswith(("1", "0"))]


def _safe_req(func, *args, **kwargs):
    """Retry wrapper for AkShare calls."""
    for attempt in range(3):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(1.5 + attempt * 0.5)


# ── 1. Fund Share: Shenzhen ETFs (batch by year) ─────────────────────────

def download_fund_share_szse():
    """Download daily fund shares for all Shenzhen ETFs via AkShare.

    fund_scale_daily_szse(symbol="ETF", start_date=..., end_date=...) returns
    ALL Shenzhen ETFs for a date range. One call per year (~6 calls total).
    """
    out_dir = RAW_ETF / "fund_share"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Shenzhen ETF Fund Share: {len(SZ_CODES)} ETFs")
    print(f"{'='*60}")

    all_dfs = []
    for year in range(2020, 2027):
        start = f"{year}0101"
        end = f"{year}1231" if year < 2026 else "20260626"
        try:
            df = _safe_req(
                ak.fund_scale_daily_szse,
                symbol="ETF",
                start_date=start,
                end_date=end,
            )
            if df is not None and not df.empty and len(df) > 0:
                df = df.rename(columns={
                    "日期": "trade_date",
                    "基金代码": "etf_code",
                    "基金份额": "fd_share",
                })
                df = df.drop(columns=["基金简称"], errors="ignore")
                # Filter to our ETF pool
                df = df[df["etf_code"].astype(str).isin(SZ_CODES)]
                if not df.empty:
                    all_dfs.append(df)
                    print(f"  {year}: {len(df)} rows, {df['etf_code'].nunique()} ETFs, "
                          f"{df['trade_date'].min()} ~ {df['trade_date'].max()}")
            time.sleep(0.5)
        except Exception as e:
            print(f"  {year}: SKIP ({type(e).__name__}: {str(e)[:60]})")

    if not all_dfs:
        print("  WARNING: No SZSE fund share data downloaded")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["trade_date"] = pd.to_datetime(combined["trade_date"])
    combined["fd_share"] = pd.to_numeric(combined["fd_share"], errors="coerce")

    # Save per-ETF parquet files
    for code in SZ_CODES:
        subset = combined[combined["etf_code"] == code].copy()
        if subset.empty:
            continue
        subset = subset.drop(columns=["etf_code"]).drop_duplicates(
            subset=["trade_date"], keep="last"
        ).sort_values("trade_date").reset_index(drop=True)

        fpath = out_dir / f"fund_share_{code}.parquet"
        subset.to_parquet(fpath, index=False)

    total_rows = sum(1 for _ in out_dir.glob("fund_share_*.parquet"))
    print(f"  Saved {total_rows} SZSE ETF share files")


# ── 2. Fund Share: Shanghai ETFs (semi-monthly snapshots) ─────────────────

def download_fund_share_sse():
    """Download fund shares for Shanghai ETFs.

    fund_etf_scale_sse(date=YYYYMMDD) returns ALL Shanghai ETFs for a single
    date. We sample ~2x/month to keep API calls manageable, then forward-fill
    gaps via DataLoader.
    """
    out_dir = RAW_ETF / "fund_share"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Shanghai ETF Fund Share: {len(SH_CODES)} ETFs")
    print(f"{'='*60}")

    # Generate semi-monthly dates (1st and 15th of each month)
    dates = []
    d = datetime(2020, 1, 2)
    end = datetime(2026, 6, 26)
    while d <= end:
        # Use dates near mid-month and end-of-month to capture shares changes
        dates.append(d.strftime("%Y%m%d"))
        d += timedelta(days=14)  # ~every 2 weeks

    all_dfs = []
    ok, fail = 0, 0
    for date_str in dates:
        try:
            df = _safe_req(ak.fund_etf_scale_sse, date=date_str)
            if df is not None and not df.empty and "基金代码" in df.columns:
                df = df.rename(columns={
                    "统计日期": "trade_date",
                    "基金代码": "etf_code",
                    "基金份额": "fd_share",
                })
                df = df.drop(columns=["序号", "基金简称", "ETF类型"], errors="ignore")
                df = df[df["etf_code"].astype(str).isin(SH_CODES)]
                if not df.empty:
                    all_dfs.append(df)
                    ok += 1
            time.sleep(0.25)
        except Exception:
            fail += 1

    print(f"  Queried {len(dates)} dates: {ok} OK, {fail} failed")

    if not all_dfs:
        print("  WARNING: No SSE fund share data downloaded")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["trade_date"] = pd.to_datetime(
        combined["trade_date"].astype(str).str.replace("-", ""), format="%Y%m%d",
        errors="coerce"
    )
    combined["fd_share"] = pd.to_numeric(combined["fd_share"], errors="coerce")

    for code in SH_CODES:
        subset = combined[combined["etf_code"] == code].copy()
        if subset.empty:
            continue
        subset = subset.drop(columns=["etf_code"]).drop_duplicates(
            subset=["trade_date"], keep="last"
        ).sort_values("trade_date").reset_index(drop=True)

        # Merge with existing SZSE file if any
        fpath = out_dir / f"fund_share_{code}.parquet"
        if fpath.exists():
            existing = pd.read_parquet(fpath)
            subset = pd.concat([existing, subset], ignore_index=True)
            subset = subset.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date")
        subset.to_parquet(fpath, index=False)

    total_rows = sum(1 for _ in out_dir.glob("fund_share_*.parquet"))
    print(f"  Total fund_share files: {total_rows}")


# ── 3. Margin: Combined Shanghai + Shenzhen ──────────────────────────────

def download_margin():
    """Download margin data for all ETFs.

    stock_margin_detail_sse/szse returns ALL margin-eligible securities for a
    single date. We sample weekly, then forward-fill.
    """
    out_dir = RAW_ETF / "margin"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Margin Data: ~44 margin-eligible ETFs")
    print(f"{'='*60}")

    # Generate weekly dates
    dates = []
    d = datetime(2020, 1, 2)
    end = datetime(2026, 6, 26)
    while d <= end:
        dates.append(d.strftime("%Y%m%d"))
        d += timedelta(days=7)

    # Column mapping: AkShare → standard names
    SSE_COL_MAP = {
        "信用交易日期": "trade_date",
        "标的证券代码": "ts_code",
        "融资余额": "rzye",
        "融资买入额": "rzmre",
        "融资偿还额": "rzche",
        "融券余量": "rqyl",
        "融券卖出量": "rqmcl",
        "融券偿还量": "rqchl",
    }
    SZSE_COL_MAP = {
        "证券代码": "ts_code",
        "融资余额": "rzye",
        "融资买入额": "rzmre",
        "融券余量": "rqyl",
        "融券卖出量": "rqmcl",
        "融券余额": "rqye",
    }

    all_rows = []
    ok_sse, ok_szse, fail = 0, 0, 0

    for date_str in dates:
        # SSE margin
        try:
            df = _safe_req(ak.stock_margin_detail_sse, date=date_str)
            if df is not None and not df.empty and len(df) > 0:
                df = df.rename(columns=SSE_COL_MAP)
                df = df[["ts_code", "rzye", "rzmre", "rzche", "rqyl", "rqmcl", "rqchl"]].copy()
                df["trade_date"] = date_str
                # Filter to SH ETFs (51xxxx)
                df = df[df["ts_code"].astype(str).str.match(r"^51\d{4}$")]
                if not df.empty:
                    # Add .SH suffix if not present
                    df["ts_code"] = df["ts_code"].astype(str).apply(
                        lambda x: f"{x}.SH" if "." not in str(x) else str(x)
                    )
                    all_rows.append(df)
                    ok_sse += 1
        except Exception:
            pass

        # SZSE margin
        try:
            df = _safe_req(ak.stock_margin_detail_szse, date=date_str)
            if df is not None and not df.empty and len(df) > 0:
                df = df.rename(columns=SZSE_COL_MAP)
                df = df[["ts_code", "rzye", "rzmre", "rqyl", "rqmcl", "rqye"]].copy()
                df["trade_date"] = date_str
                df["rzche"] = np.nan  # SZSE doesn't provide 融资偿还额
                df["rqchl"] = np.nan
                # Filter to SZ ETFs (159xxx)
                df = df[df["ts_code"].astype(str).str.match(r"^159\d{3}$")]
                if not df.empty:
                    df["ts_code"] = df["ts_code"].astype(str).apply(
                        lambda x: f"{x}.SZ" if "." not in str(x) else str(x)
                    )
                    all_rows.append(df)
                    ok_szse += 1
        except Exception:
            pass

        if (ok_sse + ok_szse) % 50 == 0 and (ok_sse + ok_szse) > 0:
            print(f"  {date_str}: SSE={ok_sse}, SZSE={ok_szse}, total rows={sum(len(r) for r in all_rows)}")

        time.sleep(0.15)

    print(f"  Done: {ok_sse} SSE days, {ok_szse} SZSE days")

    if not all_rows:
        print("  WARNING: No margin data downloaded")
        return

    combined = pd.concat(all_rows, ignore_index=True)
    combined["trade_date"] = combined["trade_date"].astype(str)

    # Ensure all standard columns exist
    for col in ["rzye", "rqye", "rzmre", "rqyl", "rzche", "rqchl", "rqmcl", "rzrqye"]:
        if col not in combined.columns:
            combined[col] = np.nan

    # Sort
    combined = combined.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)

    fpath = out_dir / "margin_pool43_2020_now.parquet"
    combined.to_parquet(fpath, index=False)
    print(f"  Saved: {len(combined)} rows, {combined['ts_code'].nunique()} ETFs → {fpath}")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    print("Downloading non-OHLCV data for 49 ETFs")
    print(f"SH ETFs: {len(SH_CODES)}, SZ ETFs: {len(SZ_CODES)}")
    print(f"Date range: {START_DATE} ~ {END_DATE}")

    t0 = time.time()

    # 1. Fund share: Shenzhen
    download_fund_share_szse()

    # 2. Fund share: Shanghai
    download_fund_share_sse()

    # 3. Margin: Combined
    download_margin()

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # Verify
    share_files = list((RAW_ETF / "fund_share").glob("fund_share_*.parquet"))
    margin_file = RAW_ETF / "margin" / "margin_pool43_2020_now.parquet"
    print(f"fund_share files: {len(share_files)}")
    print(f"margin file: {'EXISTS' if margin_file.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
