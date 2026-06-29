#!/usr/bin/env python3
"""BT trade-by-trade log: #2 candidate vs v8.0 composite_1, Apr-Jun 2026.

Mirrors batch_bt_backtest.py setup exactly, extracts strat.orders for full trade history.
"""

import sys, os, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
import backtrader as bt

ROOT = Path(__file__).parent.parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import generate_rebalance_schedule, shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.frozen_params import load_frozen_config, FrozenETFPool
from etf_strategy.auditor.core.engine import GenericStrategy, PandasData

# ── Strategies ──
TARGETS = [
    {
        "name": "v9.0_candidate_#2",
        "combo": "BREAKOUT_20D + MARGIN_BUY_RATIO + MAX_DD_60D + PRICE_POSITION_120D + PRICE_POSITION_20D + PV_CORR_20D",
    },
    {
        "name": "v8.0_composite_1",
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D",
    },
]

# ── Config ──
with open("configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"

bt_cfg = config.get("backtest", {})
FREQ = int(bt_cfg.get("freq", 5))
PS = int(bt_cfg.get("pos_size", 2))
COMM = float(bt_cfg.get("commission_rate", 0.0002))
CAP = float(bt_cfg.get("initial_capital", 1_000_000))
LKB = int(bt_cfg.get("lookback_window", 252))
DR = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
MH = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
USE_T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

print(f"Params: FREQ={FREQ} PS={PS} dr={DR} mh={MH} T1={USE_T1}")

# ── Load Data ──
print("Loading OHLCV...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])

print("Computing factors...")
cache_dir = Path(config["data"].get("cache_dir") or ".cache")
fc = FactorCache(cache_dir=cache_dir)
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
std_factors = cached["std_factors"]
all_dates = cached["dates"]
etf_codes = cached["etf_codes"]

first_factor = std_factors[list(std_factors.keys())[0]]
dates_index = first_factor.index
T = len(dates_index)

print(f"Data: {dates_index[0]} to {dates_index[-1]} ({T} days, {len(etf_codes)} ETFs, {len(std_factors)} factors)")

# ── Build Data Feeds (exactly like batch_bt) ──
data_feeds = {}
for ticker in etf_codes:
    df = pd.DataFrame({
        "open": ohlcv["open"][ticker],
        "high": ohlcv["high"][ticker],
        "low": ohlcv["low"][ticker],
        "close": ohlcv["close"][ticker],
        "volume": ohlcv["volume"][ticker],
    })
    df = df.reindex(dates_index)
    df = df.ffill().fillna(0.01)
    data_feeds[ticker] = df

# ── Timing ──
timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts_raw = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts_raw.reindex(dates_index).fillna(1.0).values)
timing_series = pd.Series(timing_arr, index=dates_index)

# ── Regime Gate ──
rg_cfg = bt_cfg.get("regime_gate", {})
if rg_cfg.get("enabled", False):
    gate_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=dates_index, backtest_config=bt_cfg)
    timing_series = timing_series * pd.Series(gate_arr, index=dates_index)
    print("Regime Gate: ON")
else:
    print("Regime Gate: OFF")

# ── Rebalance Schedule ──
rebalance_schedule = generate_rebalance_schedule(T, LKB, FREQ)

# ── Cost Rates ──
qdii_set = set(FrozenETFPool().qdii_codes)
cost_rates = {}
for tkr in etf_codes:
    cost_rates[tkr] = 0.005 if tkr in qdii_set else 0.002

# ── WFO Metadata ──
wfo_path = Path("results/run_20260627_111250/wfo_combos_converted.parquet")
wfo_df = pd.read_parquet(wfo_path) if wfo_path.exists() else None

def get_meta(combo_str, nf):
    if wfo_df is not None:
        row = wfo_df[wfo_df["combo"] == combo_str]
        if len(row) > 0:
            r = row.iloc[0]
            ss = r.get("factor_signs", ""); si = r.get("factor_icirs", "")
            if ss and pd.notna(ss):
                return [int(s) for s in str(ss).split(",")], [float(x) for x in str(si).split(",")]
    # Author fallback
    if "SHARE_CHG_5D" in combo_str and "ADX" in combo_str:
        return [1,1,-1,1,-1], [0.408,17.911,-4.912,4.760,-2.578]
    return [1]*nf, [1.0]*nf

# ── Run BT for each strategy ──
all_results = {}

for spec in TARGETS:
    name = spec["name"]
    combo_str = spec["combo"]
    factors_in = [f.strip() for f in combo_str.split(" + ")]
    nf = len(factors_in)
    signs, icirs = get_meta(combo_str, nf)
    abs_icirs = [abs(x) for x in icirs]
    total_w = sum(abs_icirs)
    weights = [a/total_w for a in abs_icirs] if total_w > 0 else [1.0/nf]*nf

    print(f"\n{'='*80}")
    print(f"BT: {name}")
    print(f"   {combo_str}")
    print(f"   signs={signs}")
    print(f"{'='*80}")

    # Build combined scores (same as worker_task)
    combined_score = pd.DataFrame(0.0, index=dates_index, columns=etf_codes)
    valid = True
    for f, sign, w in zip(factors_in, signs, weights):
        if f not in std_factors:
            print(f"   MISSING FACTOR: {f}")
            valid = False
            break
        mult = sign * w * nf
        combined_score = combined_score.add(mult * std_factors[f], fill_value=0)
    if not valid:
        continue

    # Setup Cerebro
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(CAP)
    # Per-ticker commission (split market)
    for ticker, df in data_feeds.items():
        rate = cost_rates.get(ticker, 0.002)
        cerebro.broker.setcommission(commission=rate, name=ticker, leverage=1.0)
    if USE_T1:
        cerebro.broker.set_coc(False)
        cerebro.broker.set_coo(True)
    else:
        cerebro.broker.set_coc(True)
    cerebro.broker.set_checksubmit(False)

    # Add data feeds
    for ticker, df in data_feeds.items():
        cerebro.adddata(PandasData(dataname=df, name=ticker))

    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")

    # Add strategy with all params as per GenericStrategy
    cerebro.addstrategy(
        GenericStrategy,
        scores=combined_score,
        timing=timing_series,
        etf_codes=list(etf_codes),
        freq=FREQ,
        pos_size=PS,
        rebalance_schedule=rebalance_schedule,
        delta_rank=DR,
        min_hold_days=MH,
        use_t1_open=USE_T1,
        dynamic_leverage_enabled=False,
        cost_rates=cost_rates,
        sizing_commission_rate=max(cost_rates.values()),
    )

    t0 = time.time()
    start_val = cerebro.broker.getvalue()
    results = cerebro.run()
    end_val = cerebro.broker.getvalue()
    strat = results[0]
    elapsed = time.time() - t0

    # Extract orders
    orders = getattr(strat, "orders", [])
    margin_fails = getattr(strat, "margin_failures", 0)

    # Extract TimeReturn
    tr_analysis = strat.analyzers.timereturn.get_analysis()
    equity = start_val
    equity_curve = [equity]
    eq_dates = [dates_index[0]]
    for dt, ret in tr_analysis.items():
        equity *= 1 + ret
        equity_curve.append(float(equity))
        eq_dates.append(dt)

    # Compute train/holdout returns
    training_end_ts = pd.Timestamp(config["data"].get("training_end_date", "2025-04-30"))
    train_mask = pd.Series(eq_dates) <= training_end_ts
    ho_mask = pd.Series(eq_dates) > training_end_ts

    train_start = equity_curve[0]
    train_end_idx = max(i for i, m in enumerate(train_mask) if m) if any(train_mask) else 0
    train_ret = equity_curve[train_end_idx] / train_start - 1

    ho_start_idx = min(i for i, m in enumerate(ho_mask) if m) if any(ho_mask) else 0
    ho_ret = equity_curve[-1] / equity_curve[ho_start_idx] - 1
    total_ret = equity_curve[-1] / equity_curve[0] - 1

    # Compute Sharpe from daily returns
    daily_rets = np.diff(equity_curve) / equity_curve[:-1]
    daily_rets = daily_rets[np.isfinite(daily_rets)]
    sharpe = np.mean(daily_rets) / max(np.std(daily_rets), 1e-12) * np.sqrt(252)

    # Compute MDD
    peak = np.maximum.accumulate(equity_curve)
    dd = (np.array(equity_curve) - peak) / np.where(peak == 0, 1, peak)
    mdd = float(abs(np.nanmin(dd[np.isfinite(dd)])))

    print(f"   Full: {total_ret:+.2%}  Train: {train_ret:+.2%}  Holdout: {ho_ret:+.2%}")
    print(f"   Sharpe: {sharpe:.2f}  MDD: {mdd:.2%}  Trades: {len(orders)}  MarginFail: {margin_fails}")
    print(f"   BT time: {elapsed:.1f}s")

    all_results[name] = {
        "equity_curve": equity_curve,
        "eq_dates": [str(d) for d in eq_dates],
        "orders": orders,
        "total_return": total_ret,
        "train_return": train_ret,
        "holdout_return": ho_ret,
        "sharpe": sharpe,
        "mdd": mdd,
        "margin_failures": margin_fails,
    }

# ── Focus: Apr-Jun 2026 ──
print("\n\n" + "=" * 130)
print("TRADE-BY-TRADE LOG: 2026-04-01 to 2026-06-25")
print("=" * 130)

HOLDINGS_START = pd.Timestamp("2026-04-01")
HOLDINGS_END = pd.Timestamp("2026-06-27")

for name, r in all_results.items():
    orders = r["orders"]
    recent = [o for o in orders if HOLDINGS_START <= pd.Timestamp(o["date"]) <= HOLDINGS_END]

    print(f"\n{'─' * 125}")
    print(f"  {name}")
    print(f"{'─' * 125}")

    if not recent:
        # Find last trades before April
        before = [o for o in orders if pd.Timestamp(o["date"]) < HOLDINGS_START]
        if before:
            last = max(before, key=lambda o: str(o["date"]))
            print(f"  (No trades in Apr-Jun. Last trade: {last['date']} {last['type']} {last['ticker']})")
        else:
            print(f"  (No trades at all)")
        continue

    print(f"  {'Date':<12} {'Ticker':<8} {'B/S':<4} {'Price':>8} {'Shares':>9} {'Value':>14} {'Comm':>8}")
    print(f"  {'─' * 70}")

    total_b = 0; total_s = 0; total_comm = 0
    for t in recent:
        dt = str(t["date"])[:10]
        tkr = t["ticker"]
        act = t["type"]
        pr = t["price"]
        sh = t["size"]
        val = t["value"]
        cm = t["comm"]
        total_comm += cm
        if act == "BUY":
            total_b += val + cm
        else:
            total_s += val - cm
        print(f"  {dt:<12} {tkr:<8} {act:<4} {pr:>8.3f} {sh:>9.0f} {val:>14,.0f} {cm:>8,.0f}")

    print(f"  {'─' * 70}")
    print(f"  Total Bought : {total_b:>14,.0f} CNY")
    print(f"  Total Sold   : {total_s:>14,.0f} CNY")
    print(f"  Commission   : {total_comm:>14,.0f} CNY")
    print(f"  Net CashFlow : {total_s - total_b:>14,.0f} CNY")
    print(f"  Trades       : {len(recent)}")

# ── Monthly P&L ──
print("\n\n" + "=" * 130)
print("MONTHLY P&L: Apr-Jun 2026")
print("=" * 130)

for name, r in all_results.items():
    eq = np.array(r["equity_curve"])
    eq_dates_arr = pd.DatetimeIndex(r["eq_dates"])
    print(f"\n── {name} ──")
    for m in ["2026-04", "2026-05", "2026-06"]:
        m_mask = eq_dates_arr.astype(str).str.startswith(m)
        if m_mask.sum() < 2:
            continue
        m_dates = eq_dates_arr[m_mask]
        m_start_idx = list(eq_dates_arr).index(m_dates[0])
        m_end_idx = list(eq_dates_arr).index(m_dates[-1])
        mret = eq[m_end_idx] / eq[m_start_idx] - 1
        bar_len = max(1, int(abs(mret) * 50))
        bar = "|" * bar_len
        sign = "+" if mret >= 0 else " "
        print(f"  {m}: {sign}{mret:.2%}  {bar}")

# ── Bottom Line ──
print("\n\n" + "=" * 130)
print("BOTTOM LINE")
print("=" * 130)

for name, r in all_results.items():
    eq = np.array(r["equity_curve"])
    eq_dates_arr = pd.DatetimeIndex(r["eq_dates"])
    apr_mask = (eq_dates_arr >= "2026-04-01") & (eq_dates_arr <= "2026-06-26")
    apr_dates = eq_dates_arr[apr_mask]
    if len(apr_dates) >= 2:
        s_idx = list(eq_dates_arr).index(apr_dates[0])
        e_idx = list(eq_dates_arr).index(apr_dates[-1])
        ret = eq[e_idx] / eq[s_idx] - 1
        pnl = eq[e_idx] - eq[s_idx]
        n_tr = len([o for o in r["orders"] if HOLDINGS_START <= pd.Timestamp(o["date"]) <= HOLDINGS_END])

        print(f"\n  {name}:")
        print(f"    Apr 1 Equity:   {eq[s_idx]:>14,.0f} CNY")
        print(f"    Jun 25 Equity:  {eq[e_idx]:>14,.0f} CNY")
        print(f"    Period Return:  {ret:>+14.2%}")
        print(f"    Period P&L:     {pnl:>+14,.0f} CNY")
        print(f"    Trades:         {n_tr}")

# ── Save full trade log to file ──
outdir = Path("results/bt_trade_log_20260627")
outdir.mkdir(parents=True, exist_ok=True)

for name, r in all_results.items():
    df_orders = pd.DataFrame(r["orders"]) if r["orders"] else pd.DataFrame()
    fname = name.replace("#", "no").replace(" ", "_")
    if not df_orders.empty:
        df_orders.to_csv(outdir / f"{fname}_trades.csv", index=False)
    # Save summary JSON
    summary = {k: v for k, v in r.items() if k not in ("equity_curve", "eq_dates", "orders")}
    json.dump(summary, open(outdir / f"{fname}_summary.json", "w"), indent=2, default=str)

print(f"\n\nFull trade logs saved to: {outdir}")
print("Done.")
