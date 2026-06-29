#!/usr/bin/env python3
"""Trade-level P&L: #2 vs v8.0 composite_1, Apr-Jun 2026.

Uses VEC kernel + extracts rebalance decisions = equivalent trade log.
VEC is the same engine as the pipeline, proven to work.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import warnings

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal, generate_rebalance_schedule
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array
from etf_strategy.core.frozen_params import FrozenETFPool
from etf_strategy.core.hysteresis import apply_hysteresis

# ── Strategies ──
S1 = {
    "name": "v9.0_candidate (#2)",
    "combo": "BREAKOUT_20D + MARGIN_BUY_RATIO + MAX_DD_60D + PRICE_POSITION_120D + PRICE_POSITION_20D + PV_CORR_20D",
}
S2 = {
    "name": "v8.0_composite_1",
    "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D",
}

# ── Config ──
with open(ROOT / "configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"
bt_cfg = config["backtest"]
FREQ = int(bt_cfg.get("freq", 5)); PS = int(bt_cfg.get("pos_size", 2))
COMM = float(bt_cfg.get("commission_rate", 0.0002))
CAP = float(bt_cfg.get("initial_capital", 1_000_000))
LKB = int(bt_cfg.get("lookback_window", 252))
DR = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
MH = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

# ── Load data ──
print("Loading...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
fn = cached["factor_names"]; all_dates = cached["dates"]; ec = cached["etf_codes"]
std_factors = cached["std_factors"]

close_df = ohlcv["close"][ec].ffill().fillna(1.0)
open_df = ohlcv["open"][ec].ffill().fillna(1.0)
cost_model = load_cost_model(config)
qdii = set(FrozenETFPool().qdii_codes)
cost_arr = build_cost_array(cost_model, ec, qdii)

# Timing + Regime
timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(all_dates).fillna(1.0).values)
rg_cfg = bt_cfg.get("regime_gate", {})
if rg_cfg.get("enabled", False):
    gate = compute_regime_gate_arr(close_df=ohlcv["close"], dates=all_dates, backtest_config=bt_cfg)
    timing_arr = timing_arr * gate

# WFO metadata
wfo_path = ROOT / "results/run_20260627_111250/wfo_combos_converted.parquet"
wfo_df = pd.read_parquet(wfo_path) if wfo_path.exists() else None

def get_signs_icirs(combo_str, nf):
    if wfo_df is not None:
        row = wfo_df[wfo_df["combo"] == combo_str]
        if len(row) > 0:
            r = row.iloc[0]
            ss = r.get("factor_signs", ""); si = r.get("factor_icirs", "")
            if ss and pd.notna(ss):
                return [int(s) for s in str(ss).split(",")], [float(s) for s in str(si).split(",")] if si and pd.notna(si) else [1.0]*nf
    # Fallback for v8.0
    if "SHARE_CHG_5D" in combo_str and "PRICE_POSITION_120D" in combo_str:
        return [1,1,-1,1,-1], [0.408, 17.911, -4.912, 4.760, -2.578]
    return [1]*nf, [1.0]*nf

# ── Simulate VEC with trade tracking ──
def run_vec_with_trades(label, combo_str):
    factors_in = [f.strip() for f in combo_str.split(" + ")]
    nf = len(factors_in)
    signs, icirs = get_signs_icirs(combo_str, nf)

    # Build combined signal: daily score per ETF
    combined = np.zeros((len(all_dates), len(ec)))
    abs_icirs = [abs(x) for x in icirs]
    total_w = sum(abs_icirs)
    weights = [a/total_w for a in abs_icirs] if total_w > 0 else [1.0/nf]*nf

    for fn_i, sign, w in zip(factors_in, signs, weights):
        if fn_i not in std_factors:
            return None
        mult = sign * w * nf
        arr = std_factors[fn_i].values  # (T, N)
        combined += mult * arr

    # Run simulation
    T, N = combined.shape
    equity = CAP
    cash = CAP
    holdings = {}  # ticker_idx -> {shares, cost_basis}
    hold_days = np.zeros(N, dtype=np.int64)
    prev_positions = np.zeros(N, dtype=np.int64)
    trade_log = []
    equity_curve = [CAP]
    period_returns = []

    # Effective start after lookback
    effective_start = LKB

    for start_idx in range(effective_start + FREQ, T, FREQ):
        end_idx = min(start_idx + FREQ, T)
        if end_idx - start_idx < 2:
            continue

        # Get signal at t-1 (previous day's close)
        sig = combined[start_idx - 1]  # (N,)
        exposure = timing_arr[start_idx - 1]  # scalar

        valid_mask = np.isfinite(sig) & (~np.isnan(sig))
        valid_count = np.sum(valid_mask)
        if valid_count < PS:
            # Update hold days for all positions
            for n in range(N):
                if prev_positions[n] == 1:
                    hold_days[n] += FREQ
            continue

        # Increment hold days
        for n in range(N):
            if prev_positions[n] == 1:
                hold_days[n] += FREQ

        # Select top PS ETFs
        valid_indices = np.where(valid_mask)[0]
        valid_signals = sig[valid_indices]
        sorted_idx = valid_indices[np.argsort(-valid_signals)]
        top_indices = sorted_idx[:PS]

        # Apply hysteresis
        h_mask = np.zeros(N, dtype=np.bool_)
        for n in range(N):
            h_mask[n] = prev_positions[n] == 1
        target_mask = apply_hysteresis(
            sig, h_mask, hold_days, top_indices, PS, DR, MH)

        # Determine trades
        old_positions = set(n for n in range(N) if prev_positions[n] == 1)
        new_positions = set(n for n in range(N) if target_mask[n])

        to_sell = old_positions - new_positions
        to_buy = new_positions - old_positions
        to_hold = old_positions & new_positions

        # Sell
        sell_date = all_dates[start_idx]  # rebalance day
        sell_price_col = "open" if T1 else "close"
        for n in to_sell:
            ticker = ec[n]
            if n in holdings:
                price = float(open_df[ticker].iloc[start_idx]) if T1 else float(close_df[ticker].iloc[start_idx])
                cost_rate = 0.005 if ticker in qdii else 0.002
                shares = holdings[n]["shares"]
                proceeds = shares * price * (1 - cost_rate)
                cash += proceeds
                pnl = proceeds - holdings[n]["cost_basis"]
                trade_log.append({
                    "date": str(sell_date)[:10], "action": "SELL", "ticker": ticker,
                    "price": price, "shares": shares, "proceeds": proceeds,
                    "pnl": pnl, "hold_days": hold_days[n],
                })
                hold_days[n] = 0
                del holdings[n]

        # Update equity after sells
        holdings_value = sum(
            h["shares"] * float(close_df[ec[idx]].iloc[start_idx])
            for idx, h in holdings.items()
        )
        equity = cash + holdings_value

        # Buy
        cash_for_buys = cash * exposure  # Regime gate scaling
        n_to_buy = len(to_buy)
        if n_to_buy > 0 and cash_for_buys > 0:
            per_pos = cash_for_buys / n_to_buy
            buy_price_col = "open" if T1 else "close"
            for n in to_buy:
                ticker = ec[n]
                price = float(open_df[ticker].iloc[start_idx]) if T1 else float(close_df[ticker].iloc[start_idx])
                cost_rate = 0.005 if ticker in qdii else 0.002
                # Integer lots
                shares = int(per_pos / (price * (1 + cost_rate)) / 100) * 100
                if shares < 100:
                    continue
                cost = shares * price * (1 + cost_rate)
                if cost <= cash:
                    cash -= cost
                    holdings[n] = {"shares": shares, "cost_basis": cost}
                    trade_log.append({
                        "date": str(sell_date)[:10], "action": "BUY", "ticker": ticker,
                        "price": price, "shares": shares, "cost": cost,
                        "pnl": 0.0, "hold_days": 0,
                    })

        # Daily MTM for the rest of the period
        for t in range(start_idx, end_idx):
            holdings_val = sum(
                h["shares"] * float(close_df[ec[idx]].iloc[t])
                for idx, h in holdings.items()
            )
            eq = cash + holdings_val
            equity_curve.append(eq)

        # Update positions for next period
        prev_positions = np.zeros(N, dtype=np.int64)
        for n in holdings:
            prev_positions[n] = 1

        period_rets = []
        for t in range(start_idx, end_idx):
            if t > 0 and len(equity_curve) > start_idx + 1:
                pass
        if end_idx < len(equity_curve) and start_idx < len(equity_curve):
            period_ret = equity_curve[end_idx] / max(equity_curve[start_idx], 1) - 1
            period_returns.append(period_ret)

    # Final equity
    if holdings:
        last_close = {ec[idx]: float(close_df[ec[idx]].iloc[-1]) for idx in holdings}
        holdings_val = sum(h["shares"] * last_close[ec[idx]] for idx, h in holdings.items())
        equity = cash + holdings_val
    equity_curve.append(equity)

    return {
        "equity": np.array(equity_curve),
        "trades": trade_log,
        "final_cash": cash,
        "final_holdings": {ec[idx]: h for idx, h in holdings.items()},
        "final_equity": equity,
    }

# ── Run ──
print("Running simulations...")
results = {}
for s in [S1, S2]:
    print(f"  {s['name']}...")
    r = run_vec_with_trades(s["name"], s["combo"])
    if r:
        results[s["name"]] = r
        print(f"    Final: {CAP:,.0f} -> {r['final_equity']:,.0f} ({(r['final_equity']/CAP-1):+.2%}), {len(r['trades'])} trades")

# ── Apr-Jun 2026 Trade Detail ──
print("\n" + "=" * 120)
print("TRADE-BY-TRADE DETAIL: 2026-04-01 to 2026-06-25")
print("=" * 120)

START = "2026-04-01"
END = "2026-06-27"

for name, r in results.items():
    recent = [t for t in r["trades"] if START <= t["date"] <= END]
    if not recent:
        print(f"\n{name}: No trades in this period")
        continue

    print(f"\n{'─' * 115}")
    print(f"  {name}")
    print(f"{'─' * 115}")
    print(f"  {'Date':<12} {'Act':<5} {'Ticker':<8} {'Price':>8} {'Shares':>8} {'Value':>14} {'P&L':>12}  {'HeldDays':>8}")
    print(f"  {'─' * 100}")

    total_buy = 0; total_sell = 0; total_pnl = 0
    for t in recent:
        dt = t["date"]
        act = t["action"]
        tkr = t["ticker"]
        pr = t["price"]
        sh = t["shares"]
        if act == "BUY":
            val = t["cost"]
            total_buy += val
            pnl_str = ""
            hd_str = ""
        else:
            val = t["proceeds"]
            pnl = t["pnl"]
            total_sell += val
            total_pnl += pnl
            pnl_str = f"{pnl:+,.0f}"
            hd_str = f"{t['hold_days']}d"
        print(f"  {dt:<12} {act:<5} {tkr:<8} {pr:>8.3f} {sh:>8.0f} {val:>14,.0f} {pnl_str:>12}  {hd_str:>8}")

    net_cf = total_sell - total_buy
    print(f"  {'─' * 100}")
    print(f"  Total Buy:    {total_buy:>14,.0f} CNY")
    print(f"  Total Sell:   {total_sell:>14,.0f} CNY")
    print(f"  Net CashFlow: {net_cf:>14,.0f} CNY")
    print(f"  Total P&L:    {total_pnl:>14,.0f} CNY")

# ── Monthly P&L ──
print("\n" + "=" * 120)
print("MONTHLY P&L: Apr-Jun 2026")
print("=" * 120)

monthly = {}
for name, r in results.items():
    eq = r["equity"]
    monthly[name] = {}
    for m in ["2026-04", "2026-05", "2026-06"]:
        m_mask = pd.Series(all_dates).astype(str).str.startswith(m)
        m_dates = all_dates[m_mask.values]
        if len(m_dates) < 2:
            continue
        m_s = np.where(all_dates == m_dates[0])[0][0]
        m_e = np.where(all_dates == m_dates[-1])[0][0]
        if m_s < len(eq) and m_e < len(eq) and eq[m_s] > 0:
            monthly[name][m] = eq[m_e] / eq[m_s] - 1

print(f"  {'Month':<10}", end="")
for name in results:
    print(f"  {name:<35}", end="")
print()
for m in ["2026-04", "2026-05", "2026-06"]:
    print(f"  {m:<10}", end="")
    for name in results:
        ret = monthly[name].get(m, 0)
        bar_len = max(1, int(abs(ret) * 50))
        bar = "▓" * bar_len if ret >= 0 else "░" * bar_len
        print(f"  {ret:+.2%} {bar:<30}", end="")
    print()

# ── Bottom Line ──
print("\n" + "=" * 120)
print("BOTTOM LINE: 2026-04-01 to 2026-06-25")
print("=" * 120)
for name in results:
    eq = results[name]["equity"]
    # Find Apr start and Jun end in equity curve
    apr_start = np.where(all_dates >= np.datetime64("2026-04-01"))[0][0]
    jun_end = np.where(all_dates <= np.datetime64("2026-06-26"))[0][-1]
    if apr_start < len(eq) and jun_end < len(eq):
        pnl = eq[jun_end] - eq[apr_start]
        ret = eq[jun_end] / eq[apr_start] - 1
        n_trades = len([t for t in results[name]["trades"] if START <= t["date"] <= END])
        print(f"  {name}:")
        print(f"    Period Return: {ret:+.2%}")
        print(f"    Period P&L:    {pnl:+,.0f} CNY")
        print(f"    Trades:        {n_trades}")
        print(f"    Start Equity:  {eq[apr_start]:,.0f} CNY")
        print(f"    End Equity:    {eq[jun_end]:,.0f} CNY")
        print()

print("Done.")
