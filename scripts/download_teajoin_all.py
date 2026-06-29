#!/usr/bin/env python3
"""
Complete data download via Teajoin: OHLCV + fund_share + margin + fund_nav + fx
Replaces ALL previous data sources. Saves in DataLoader-compatible format.

Usage: uv run python scripts/download_teajoin_all.py
"""
import os, sys, time, glob
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import tushare as ts

ROOT = Path(__file__).resolve().parent.parent
DAILY_DIR = ROOT / "raw" / "ETF" / "daily"
SHARE_DIR = ROOT / "raw" / "ETF" / "fund_share"
MARGIN_DIR = ROOT / "raw" / "ETF" / "margin"
NAV_DIR = ROOT / "raw" / "ETF" / "fund_nav"
FX_DIR = ROOT / "raw" / "ETF" / "fx"
CONFIG_FILE = ROOT / "configs" / "combo_wfo_config.yaml"

# ── Init Teajoin ──
token = "3fb525c56e6c6bbeb1c5b5f2111d58c8339de13cdf64b3e3"
ts.set_token(token)
pro = ts.pro_api()
pro._DataApi_token = token
pro._DataApi__http_url = "https://teajoin.com"

with open(CONFIG_FILE, encoding="utf-8") as f:
    config = yaml.safe_load(f)
codes = sorted(config["data"]["symbols"])
print(f"Downloading {len(codes)} ETFs via Teajoin\n")

# ── 1. OHLCV (fund_daily + fund_adj) ──
print("="*60)
print("1/4: OHLCV daily data (fund_daily + fund_adj)")
print("="*60)
DAILY_DIR.mkdir(parents=True, exist_ok=True)
ok = 0
for i, code in enumerate(codes):
    ts_code = f"{code}.SH" if code.startswith(("5", "51")) else f"{code}.SZ"
    label = f"[{i+1}/{len(codes)}] {code}"
    try:
        fd = pro.fund_daily(ts_code=ts_code)
        time.sleep(0.1)
        adj = pro.fund_adj(ts_code=ts_code)
        time.sleep(0.08)

        if fd is None or fd.empty or adj is None or adj.empty:
            print(f"{label} — empty ❌")
            continue

        for col in ["open", "high", "low", "close", "vol"]:
            fd[col] = pd.to_numeric(fd[col], errors="coerce")
        adj["adj_factor"] = pd.to_numeric(adj["adj_factor"], errors="coerce")
        adj = adj.sort_values("trade_date")
        latest_factor = float(adj["adj_factor"].max())

        merged = fd.merge(adj[["trade_date", "adj_factor"]], on="trade_date", how="left")
        merged["adj_factor"] = merged["adj_factor"].ffill().fillna(latest_factor)
        ratio = merged["adj_factor"] / latest_factor

        df = pd.DataFrame({
            "trade_date": merged["trade_date"].astype(int),
            "adj_open":  (merged["open"]  * ratio).round(4),
            "adj_high":  (merged["high"]  * ratio).round(4),
            "adj_low":   (merged["low"]   * ratio).round(4),
            "adj_close": (merged["close"] * ratio).round(4),
            "vol":       merged["vol"].astype("int64"),
        }).sort_values("trade_date").reset_index(drop=True)

        min_d, max_d = int(df["trade_date"].min()), int(df["trade_date"].max())
        fname = f"{code}_daily_{min_d}_{max_d}.parquet"
        df.to_parquet(DAILY_DIR / fname, index=False)
        print(f"{label} — {len(df)} rows, {min_d}→{max_d} ✅")
        ok += 1
    except Exception as e:
        print(f"{label} — {e} ❌")

print(f"OHLCV: {ok}/{len(codes)} OK\n")

# ── 2. Fund Share ──
print("="*60)
print("2/4: Fund Share data")
print("="*60)
SHARE_DIR.mkdir(parents=True, exist_ok=True)
ok = 0
for i, code in enumerate(codes):
    ts_code = f"{code}.SH" if code.startswith(("5", "51")) else f"{code}.SZ"
    label = f"[{i+1}/{len(codes)}] {code}"
    try:
        df = pro.fund_share(ts_code=ts_code)
        time.sleep(0.1)
        if df is None or df.empty:
            print(f"{label} — empty ❌")
            continue
        df = df.rename(columns={"fd_share": "fd_share"} if "fd_share" in df.columns else {})
        # Keep only needed columns
        cols = ["trade_date"] + [c for c in df.columns if c != "trade_date" and "share" in c.lower()]
        if len(cols) < 2:
            # Try to find share column
            share_col = [c for c in df.columns if "share" in c.lower()]
            cols = ["trade_date"] + (share_col if share_col else [df.columns[-1]])
        df_out = df[cols].copy()
        df_out["trade_date"] = pd.to_datetime(df_out["trade_date"])
        df_out = df_out.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
        # Ensure column name is fd_share
        if "fd_share" not in df_out.columns:
            df_out = df_out.rename(columns={cols[1]: "fd_share"})
        df_out["fd_share"] = pd.to_numeric(df_out["fd_share"], errors="coerce")
        df_out.to_parquet(SHARE_DIR / f"fund_share_{code}.parquet", index=False)
        print(f"{label} — {len(df_out)} rows, {str(df_out['trade_date'].min())[:10]}→{str(df_out['trade_date'].max())[:10]} ✅")
        ok += 1
    except Exception as e:
        print(f"{label} — {e} ❌")

print(f"Fund Share: {ok}/{len(codes)} OK\n")

# ── 3. Margin ──
print("="*60)
print("3/4: Margin data")
print("="*60)
MARGIN_DIR.mkdir(parents=True, exist_ok=True)
all_margin = []
ok = 0
for i, code in enumerate(codes):
    ts_code = f"{code}.SH" if code.startswith(("5", "51")) else f"{code}.SZ"
    label = f"[{i+1}/{len(codes)}] {code}"
    try:
        df = pro.margin_detail(ts_code=ts_code)
        time.sleep(0.1)
        if df is None or df.empty:
            continue
        # Standardize columns
        col_map = {
            "trade_date": "trade_date",
            "rzye": "rzye", "rqye": "rqye", "rzmre": "rzmre",
            "rqyl": "rqyl", "rzche": "rzche", "rqchl": "rqchl",
            "rqmcl": "rqmcl", "rzrqye": "rzrqye",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["ts_code"] = ts_code
        for c in ["rzye", "rqye", "rzmre", "rqyl", "rzche", "rqchl", "rqmcl", "rzrqye"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        all_margin.append(df)
        ok += 1
        if ok % 10 == 0:
            print(f"  {ok}/{len(codes)} margin...")
    except Exception as e:
        pass

if all_margin:
    combined = pd.concat(all_margin, ignore_index=True)
    for col in ["rzye", "rqye", "rzmre", "rqyl", "rzche", "rqchl", "rqmcl", "rzrqye"]:
        if col not in combined.columns:
            combined[col] = np.nan
    combined["trade_date"] = combined["trade_date"].astype(str)
    combined = combined.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    combined.to_parquet(MARGIN_DIR / "margin_pool43_2020_now.parquet", index=False)
    print(f"Margin: {ok} ETFs, {len(combined)} rows ✅")
else:
    print("Margin: no data ❌")

# ── 4. Fund NAV ──
print("\n" + "="*60)
print("4/4: Fund NAV data")
print("="*60)
NAV_DIR.mkdir(parents=True, exist_ok=True)
ok = 0
for i, code in enumerate(codes):
    ts_code = f"{code}.SH" if code.startswith(("5", "51")) else f"{code}.SZ"
    label = f"[{i+1}/{len(codes)}] {code}"
    try:
        df = pro.fund_nav(ts_code=ts_code)
        time.sleep(0.1)
        if df is None or df.empty:
            continue
        if "nav_date" in df.columns and "trade_date" not in df.columns:
            df = df.rename(columns={"nav_date": "trade_date"})
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
        code6 = code.split(".")[0] if "." in code else code
        df.to_parquet(NAV_DIR / f"fund_nav_{code6}.parquet", index=False)
        ok += 1
        if ok % 10 == 0:
            print(f"  {ok}/{len(codes)} nav...")
    except Exception as e:
        pass

print(f"Fund NAV: {ok}/{len(codes)} OK")

# ── Summary ──
print(f"\n{'='*60}")
print("DOWNLOAD COMPLETE")
print(f"{'='*60}")
print(f"OHLCV:     {len(list(DAILY_DIR.glob('*.parquet')))} files")
print(f"Fund Share: {len(list(SHARE_DIR.glob('*.parquet')))} files")
print(f"Margin:     {'✅' if (MARGIN_DIR/'margin_pool43_2020_now.parquet').exists() else '❌'}")
print(f"Fund NAV:   {len(list(NAV_DIR.glob('*.parquet')))} files")
