#!/usr/bin/env python3
"""
重下载 ETF 份额 + 融资融券数据 — 每日全量，不采样不补齐

策略：
- 沪市份额: fund_etf_scale_sse 逐日查询，失败跳过（非披露日）
- 深市份额: fund_scale_daily_szse 月度批次（已返回每日数据）
- 融资融券: stock_margin_detail_sse/szse 逐日查询

输出:
    raw/ETF/fund_share/fund_share_{code}.parquet  — 逐日披露值
    raw/ETF/margin/margin_daily.parquet           — 逐日融资融券
"""

import os, sys, time
from pathlib import Path
from datetime import datetime, timedelta

import akshare as ak
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW_ETF = ROOT / "raw" / "ETF"

with open(ROOT / "configs" / "combo_wfo_config.yaml") as f:
    CONFIG = yaml.safe_load(f)

ALL_CODES = CONFIG["data"]["symbols"]
SH_CODES = [c for c in ALL_CODES if c.startswith("5")]
SZ_CODES = [c for c in ALL_CODES if c.startswith(("1", "0"))]


def get_trading_dates():
    """Get trading calendar from existing OHLCV data."""
    close = pd.read_parquet(sorted((RAW_ETF / "daily").glob("510300_daily_*.parquet"))[-1])
    dates = pd.to_datetime(close["trade_date"].astype(str), format="%Y%m%d")
    return sorted(dates.tolist())


def download_sh_fund_share_daily(trading_dates, t_start):
    """Shanghai: query fund_etf_scale_sse for EVERY trading day."""
    out_dir = RAW_ETF / "fund_share"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"沪市份额 逐日下载: {len(SH_CODES)} ETFs × {len(trading_dates)} 天")
    print(f"{'='*60}")

    # Remove old SH files
    for code in SH_CODES:
        f = out_dir / f"fund_share_{code}.parquet"
        if f.exists():
            f.unlink()

    all_dfs = []
    ok, fail = 0, 0

    for i, dt in enumerate(trading_dates):
        date_str = dt.strftime("%Y%m%d")
        try:
            df = ak.fund_etf_scale_sse(date=date_str)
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
        except Exception:
            fail += 1

        # Progress every 100 queries
        if (i + 1) % 100 == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            remaining = (len(trading_dates) - i - 1) / rate
            print(f"  [{i+1}/{len(trading_dates)}] ok={ok} fail={fail} | {rate:.1f}q/s | ETA {remaining:.0f}s")

        time.sleep(0.08)

    print(f"  Done: {ok} OK, {fail} failed (no data on non-disclosure days)")

    if not all_dfs:
        print("  ERROR: ZERO successful queries")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["trade_date"] = pd.to_datetime(
        combined["trade_date"].astype(str).str.replace("-", ""), format="%Y%m%d", errors="coerce"
    )
    combined["fd_share"] = pd.to_numeric(combined["fd_share"], errors="coerce")
    combined = combined.dropna(subset=["trade_date", "fd_share"])

    for code in SH_CODES:
        subset = combined[combined["etf_code"] == code].copy()
        if subset.empty:
            continue
        subset = subset.drop(columns=["etf_code"]).drop_duplicates(
            subset=["trade_date"], keep="last"
        ).sort_values("trade_date").reset_index(drop=True)
        subset.to_parquet(out_dir / f"fund_share_{code}.parquet", index=False)

    # Stats
    codes_found = len(list(out_dir.glob("fund_share_5*.parquet")))
    sample = pd.read_parquet(out_dir / "fund_share_510300.parquet")
    print(f"  沪市文件: {codes_found}, 510300: {len(sample)} 天, {sample['trade_date'].min().date()}~{sample['trade_date'].max().date()}")


def download_sz_fund_share_daily():
    """Shenzhen: fund_scale_daily_szse already returns daily data. Re-download with monthly batches."""
    out_dir = RAW_ETF / "fund_share"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"深市份额 逐日下载: {len(SZ_CODES)} ETFs")
    print(f"{'='*60}")

    # Remove old SZ files
    for code in SZ_CODES:
        f = out_dir / f"fund_share_{code}.parquet"
        if f.exists():
            f.unlink()

    all_dfs = []
    current = datetime(2020, 1, 1)
    end = datetime(2026, 6, 30)

    while current <= end:
        month_start = current.strftime("%Y%m%d")
        month_end = min(
            current.replace(day=28) + timedelta(days=4),  # ensure we cover month end
            end,
        ).strftime("%Y%m%d")
        # Use actual month end
        if current.month == 12:
            month_end = f"{current.year}1231"
        else:
            next_month = current.replace(day=28) + timedelta(days=4)
            month_end = next_month.replace(day=1) - timedelta(days=1)
            month_end = month_end.strftime("%Y%m%d")

        try:
            df = ak.fund_scale_daily_szse(symbol="ETF", start_date=month_start, end_date=month_end)
            if df is not None and not df.empty:
                df = df.rename(columns={"日期": "trade_date", "基金代码": "etf_code", "基金份额": "fd_share"})
                df = df.drop(columns=["基金简称"], errors="ignore")
                df = df[df["etf_code"].astype(str).isin(SZ_CODES)]
                if not df.empty:
                    all_dfs.append(df)
                    print(f"  {current.strftime('%Y-%m')}: {len(df)} rows, {df['etf_code'].nunique()} ETFs")
        except Exception as e:
            pass

        # Next month
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

    if not all_dfs:
        print("  ERROR: ZERO data")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["trade_date"] = pd.to_datetime(combined["trade_date"])
    combined["fd_share"] = pd.to_numeric(combined["fd_share"], errors="coerce")
    combined = combined.dropna(subset=["trade_date", "fd_share"])

    for code in SZ_CODES:
        subset = combined[combined["etf_code"] == code].copy()
        if subset.empty:
            continue
        subset = subset.drop(columns=["etf_code"]).drop_duplicates(
            subset=["trade_date"], keep="last"
        ).sort_values("trade_date").reset_index(drop=True)
        subset.to_parquet(out_dir / f"fund_share_{code}.parquet", index=False)

    sample = pd.read_parquet(out_dir / "fund_share_159915.parquet")
    print(f"  深市文件: {len(SZ_CODES)}, 159915: {len(sample)} 天, {sample['trade_date'].min().date()}~{sample['trade_date'].max().date()}")


def download_margin_daily(trading_dates, t_start):
    """Margin: query EVERY trading day for both exchanges."""
    out_dir = RAW_ETF / "margin"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"融资融券 逐日下载: {len(trading_dates)} 天 × 2 交易所")
    print(f"{'='*60}")

    SSE_COL_MAP = {
        "信用交易日期": "trade_date", "标的证券代码": "ts_code",
        "融资余额": "rzye", "融资买入额": "rzmre", "融资偿还额": "rzche",
        "融券余量": "rqyl", "融券卖出量": "rqmcl", "融券偿还量": "rqchl",
    }
    SZSE_COL_MAP = {
        "证券代码": "ts_code",
        "融资余额": "rzye", "融资买入额": "rzmre",
        "融券余量": "rqyl", "融券卖出量": "rqmcl", "融券余额": "rqye",
    }

    all_rows = []
    ok_sse, ok_szse, fail = 0, 0, 0

    for i, dt in enumerate(trading_dates):
        date_str = dt.strftime("%Y%m%d")

        # SSE
        try:
            df = ak.stock_margin_detail_sse(date=date_str)
            if df is not None and not df.empty and len(df) > 0:
                df = df.rename(columns=SSE_COL_MAP)
                df = df[["ts_code", "rzye", "rzmre", "rzche", "rqyl", "rqmcl", "rqchl"]].copy()
                df["trade_date"] = date_str
                df = df[df["ts_code"].astype(str).str.match(r"^51\d{4}$")]
                if not df.empty:
                    df["ts_code"] = df["ts_code"].astype(str).apply(
                        lambda x: f"{x}.SH" if "." not in str(x) else str(x)
                    )
                    all_rows.append(df)
                    ok_sse += 1
        except Exception:
            fail += 1

        # SZSE
        try:
            df = ak.stock_margin_detail_szse(date=date_str)
            if df is not None and not df.empty and len(df) > 0:
                df = df.rename(columns=SZSE_COL_MAP)
                df = df[["ts_code", "rzye", "rzmre", "rqyl", "rqmcl", "rqye"]].copy()
                df["trade_date"] = date_str
                df["rzche"] = np.nan
                df["rqchl"] = np.nan
                df = df[df["ts_code"].astype(str).str.match(r"^159\d{3}$")]
                if not df.empty:
                    df["ts_code"] = df["ts_code"].astype(str).apply(
                        lambda x: f"{x}.SZ" if "." not in str(x) else str(x)
                    )
                    all_rows.append(df)
                    ok_szse += 1
        except Exception:
            pass  # szse might share the same fail counter or not

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            remaining = (len(trading_dates) - i - 1) / rate
            total_rows = sum(len(r) for r in all_rows)
            print(f"  [{i+1}/{len(trading_dates)}] SSE={ok_sse} SZSE={ok_szse} rows={total_rows} | ETA {remaining:.0f}s")

        time.sleep(0.06)

    print(f"  Done: SSE={ok_sse}, SZSE={ok_szse}")
    if not all_rows:
        print("  ERROR: ZERO data")
        return

    combined = pd.concat(all_rows, ignore_index=True)
    combined["trade_date"] = combined["trade_date"].astype(str)
    for col in ["rzye", "rqye", "rzmre", "rqyl", "rzche", "rqchl", "rqmcl", "rzrqye"]:
        if col not in combined.columns:
            combined[col] = np.nan

    combined = combined.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)

    fpath = out_dir / "margin_daily.parquet"
    combined.to_parquet(fpath, index=False)
    our_etfs = combined[combined["ts_code"].str.extract(r"(\d+)", expand=False).isin(ALL_CODES)]
    print(f"  已保存: {len(combined)} rows, {our_etfs['ts_code'].nunique()} our ETFs → {fpath}")
    print(f"  日期范围: {combined['trade_date'].min()} ~ {combined['trade_date'].max()}")


# ── Main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("每日全量下载 ETF 份额 + 融资融券数据")
    print("=" * 60)

    t0 = time.time()
    trading_dates = get_trading_dates()
    print(f"交易日历: {len(trading_dates)} 天 ({trading_dates[0].date()} ~ {trading_dates[-1].date()})")

    download_sh_fund_share_daily(trading_dates, t0)
    download_sz_fund_share_daily()
    download_margin_daily(trading_dates, t0)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"全部完成: {elapsed/60:.1f} 分钟")

    # Verify density
    share_dir = RAW_ETF / "fund_share"
    for code, label in [("510300", "沪510300"), ("159915", "深159915")]:
        f = share_dir / f"fund_share_{code}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            td_count = len(trading_dates)
            coverage = len(df) / td_count * 100
            print(f"  {label}: {len(df)} 天 / {td_count} 交易日 = {coverage:.0f}% 覆盖率")
