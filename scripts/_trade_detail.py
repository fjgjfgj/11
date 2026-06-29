#!/usr/bin/env python3
"""Trade-level detail: #2 vs v8.0 composite_1, Apr-Jun 2026."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import warnings
import backtrader as bt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal, generate_rebalance_schedule
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array
from etf_strategy.core.frozen_params import FrozenETFPool
from etf_strategy.auditor.core.engine import GenericStrategy, PandasData

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 80)

# ── Strategies ──
STRATEGIES = {
    "v9.0_candidate (#2)": {
        "combo": "BREAKOUT_20D + MARGIN_BUY_RATIO + MAX_DD_60D + PRICE_POSITION_120D + PRICE_POSITION_20D + PV_CORR_20D",
        "signs": None, "icirs": None,  # auto-detect from WFO
    },
    "v8.0_composite_1": {
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D",
        "signs": [1, 1, -1, 1, -1],
        "icirs": [0.408, 17.911, -4.912, 4.760, -2.578],
    },
}

# ── Config ──
with open(ROOT / "configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"

bt_cfg = config["backtest"]
FREQ = int(bt_cfg.get("freq", 5))
PS = int(bt_cfg.get("pos_size", 2))
COMM = float(bt_cfg.get("commission_rate", 0.0002))
CAP = float(bt_cfg.get("initial_capital", 1_000_000))
LKB = int(bt_cfg.get("lookback_window", 252))
DR = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
MH = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
USE_T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

# ── Load data ──
print("Loading...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)

fn = cached["factor_names"]; all_dates = cached["dates"]; ec = cached["etf_codes"]
std_factors = cached["std_factors"]
name_to_idx = {n: i for i, n in enumerate(fn)}

# Timing + Regime
timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(all_dates).fillna(1.0).values)
rg_cfg = bt_cfg.get("regime_gate", {})
if rg_cfg.get("enabled", False):
    gate = compute_regime_gate_arr(close_df=ohlcv["close"], dates=all_dates, backtest_config=bt_cfg)
    timing_arr = timing_arr * gate

# Rebalance schedule
lookback_dates = all_dates[LKB:]
rebalance_dates = generate_rebalance_schedule(len(all_dates), LKB, FREQ)

# Build data feeds for Backtrader
close_df = ohlcv["close"][ec].ffill().fillna(1.0)
open_df = ohlcv["open"][ec].ffill().fillna(1.0)
high_df = ohlcv["high"][ec].ffill().fillna(1.0)
low_df = ohlcv["low"][ec].ffill().fillna(1.0)
vol_df = ohlcv["volume"][ec].ffill().fillna(0)

data_feeds = {}
data_feeds = {}
for ticker in ec:
    df = pd.DataFrame({
        "open": open_df[ticker].values,
        "high": high_df[ticker].values,
        "low": low_df[ticker].values,
        "close": close_df[ticker].values,
        "volume": vol_df[ticker].values,
    }, index=all_dates)
    data_feeds[ticker] = df

# Timing Series
timing_series = pd.Series(timing_arr, index=all_dates)

# WFO metadata lookup
wfo_path = ROOT / "results/run_20260627_111250/wfo_combos_converted.parquet"
wfo_df = None
if wfo_path.exists():
    wfo_df = pd.read_parquet(wfo_path)

def get_metadata(combo_str):
    if wfo_df is not None:
        row = wfo_df[wfo_df["combo"] == combo_str]
        if len(row) > 0:
            r = row.iloc[0]
            ss = r.get("factor_signs", "")
            si = r.get("factor_icirs", "")
            if ss and pd.notna(ss):
                signs = [int(s) for s in str(ss).split(",")]
                icirs = [float(s) for s in str(si).split(",")] if si and pd.notna(si) else None
                return signs, icirs
    return None, None

# ── Run BT for each strategy ──
all_trades = {}
all_equity = {}

for label, spec in STRATEGIES.items():
    combo_str = spec["combo"]
    factors_in = [f.strip() for f in combo_str.split(" + ")]
    nf = len(factors_in)

    # Get signs/icirs
    if spec["signs"] is not None:
        signs, icirs = spec["signs"], spec["icirs"]
    else:
        signs, icirs = get_metadata(combo_str)
    if signs is None:
        signs = [1] * nf
    if icirs is None:
        icirs = [1.0] * nf

    # Pre-multiply
    abs_icirs = [abs(x) for x in icirs]
    total = sum(abs_icirs)
    weights = [a/total for a in abs_icirs] if total > 0 else [1.0/nf] * nf

    combined = pd.DataFrame(0.0, index=all_dates, columns=ec)
    valid = True
    for f, sign, w in zip(factors_in, signs, weights):
        if f not in std_factors:
            print(f"  MISSING: {f}")
            valid = False
            break
        mult = sign * w * nf
        if abs(mult - 1.0) > 1e-6:
            combined = combined.add(mult * std_factors[f], fill_value=0)
        else:
            combined = combined.add(std_factors[f], fill_value=0)
    if not valid:
        continue

    print(f"\nRunning BT: {label}...")
    print(f"  {combo_str}")

    # Setup Cerebro
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(CAP)
    cerebro.broker.setcommission(commission=COMM, leverage=1.0)
    cerebro.broker.set_coc(True)
    cerebro.broker.set_checksubmit(False)

    for ticker, df in data_feeds.items():
        data = PandasData(dataname=df, name=ticker)
        cerebro.adddata(data)

    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")

    cost_model = load_cost_model(config)
    qdii_set = set(FrozenETFPool().qdii_codes)
    cost_rates = {}
    for tkr in ec:
        if cost_model and tkr in qdii_set:
            cost_rates[tkr] = 0.005
        else:
            cost_rates[tkr] = 0.002

    cerebro.addstrategy(
        GenericStrategy,
        scores=combined,
        timing=timing_series,
        etf_codes=list(ec),
        freq=FREQ, pos_size=PS,
        rebalance_schedule=rebalance_dates,
        delta_rank=DR, min_hold_days=MH,
        use_t1_open=USE_T1,
        cost_rates=cost_rates,
    )

    start_val = cerebro.broker.getvalue()
    results = cerebro.run()
    end_val = cerebro.broker.getvalue()
    strat = results[0]

    orders = getattr(strat, "orders", [])
    print(f"  Full BT: {start_val:.0f} -> {end_val:.0f} ({(end_val/start_val-1):+.2%}), {len(orders)} trades")

    all_trades[label] = orders
    # Get equity from analyzer
    tr = strat.analyzers.timereturn.get_analysis()
    eq = CAP
    equity_curve = [eq]
    for dt, ret in tr.items():
        eq *= 1 + ret
        equity_curve.append(eq)
    all_equity[label] = equity_curve

# ── Focus on Apr-Jun 2026 ──
print("\n" + "=" * 110)
print("TRADE DETAIL: 2026-04-01 to 2026-06-25")
print("=" * 110)

START_DATE = pd.Timestamp("2026-04-01")
END_DATE = pd.Timestamp("2026-06-27")

for label, trades in all_trades.items():
    recent = [t for t in trades if START_DATE <= pd.Timestamp(t["date"]) <= END_DATE]
    if not recent:
        print(f"\n{label}: No trades in Apr-Jun 2026")
        continue

    # Equity for this period
    tr_dates = pd.DatetimeIndex([t["date"] for t in trades])

    print(f"\n{'─' * 100}")
    print(f"  {label}")
    print(f"  {STRATEGIES[label]['combo']}")
    print(f"{'─' * 100}")
    print(f"  {'Date':<12} {'Action':<6} {'Ticker':<8} {'Price':>8} {'Shares':>8} {'Value':>12} {'Commission':>10}  {'Note'}")
    print(f"  {'─' * 90}")

    total_bought = 0
    total_sold = 0
    total_comm = 0
    running_cash = CAP  # approximate

    for t in recent:
        dt = str(t["date"])[:10]
        action = t["type"]
        ticker = t["ticker"]
        price = t["price"]
        shares = t["size"]
        value = t["value"]
        comm = t["comm"]
        total_comm += comm

        if action == "BUY":
            total_bought += value + comm
        else:
            total_sold += value - comm

        note = ""
        if "512200" in ticker:
            note = "(房地产)"
        elif "510300" in ticker:
            note = "(沪深300)"
        elif "159" in ticker:
            note = "(深市)"
        elif "51" in ticker:
            note = "(沪市)"

        print(f"  {dt:<12} {action:<6} {ticker:<8} {price:>8.3f} {shares:>8.0f} {value:>12.2f} {comm:>10.2f}  {note}")

    net_cf = total_sold - total_bought
    print(f"  {'─' * 90}")
    print(f"  Total bought:  {total_bought:>12.2f}")
    print(f"  Total sold:    {total_sold:>12.2f}")
    print(f"  Total comm:    {total_comm:>12.2f}")
    print(f"  Net cash flow: {net_cf:>12.2f}")

# ── Monthly P&L summary ──
print("\n" + "=" * 110)
print("MONTHLY P&L: Apr-Jun 2026 (from BT TimeReturn analyzer)")
print("=" * 110)

monthly_pnl = {}
for label, eq in all_equity.items():
    eq_arr = np.array(eq)
    monthly_pnl[label] = {}
    for m in ["2026-04", "2026-05", "2026-06"]:
        mask = pd.Series(all_dates).astype(str).str.startswith(m)
        # Get monthly return from equity
        month_dates = all_dates[mask.values]
        if len(month_dates) < 2:
            continue
        month_start_idx = np.where(all_dates == month_dates[0])[0][0]
        month_end_idx = np.where(all_dates == month_dates[-1])[0][0]
        if month_start_idx < len(eq_arr) and month_end_idx < len(eq_arr):
            mret = eq_arr[month_end_idx] / eq_arr[month_start_idx] - 1
            monthly_pnl[label][m] = mret

print(f"  {'Month':<10}", end="")
for label in all_equity:
    print(f"  {label:<30}", end="")
print()
for m in ["2026-04", "2026-05", "2026-06"]:
    print(f"  {m:<10}", end="")
    for label in all_equity:
        pnl = monthly_pnl[label].get(m, 0)
        bar = "+" if pnl >= 0 else ""
        print(f"  {bar}{pnl:.2%}  {'█'*max(1,int(abs(pnl)*40)):<30}", end="")
    print()

# ── Summary ──
print("\n" + "=" * 110)
print("BOTTOM LINE: Apr-Jun 2026 (3 months)")
print("=" * 110)
for label in all_equity:
    eq_arr = np.array(all_equity[label])
    apr_start = np.where(pd.Series(all_dates).astype(str).str.startswith("2026-04"))[0][0]
    jun_end = np.where(pd.Series(all_dates).astype(str).str.startswith("2026-06"))[0][-1]
    period_ret = eq_arr[jun_end] / eq_arr[apr_start] - 1
    period_pnl = eq_arr[jun_end] - eq_arr[apr_start]
    n_trades = len([t for t in all_trades[label] if pd.Timestamp(t["date"]) >= START_DATE])
    print(f"  {label}:")
    print(f"    Return: {period_ret:+.2%}  |  P&L: {period_pnl:+,.0f} CNY  |  Trades: {n_trades}")

print("\nDone.")
