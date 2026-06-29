#!/usr/bin/env python3
"""BT trade-by-trade: #2 vs v8.0 composite_1, Apr-Jun 2026.

Calls run_bt_backtest (proven) + extracts strat.orders from cerebro.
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
from etf_strategy.core.cost_model import load_cost_model, CostModel
from etf_strategy.core.frozen_params import FrozenETFPool
from etf_strategy.auditor.core.engine import GenericStrategy, PandasData, COMMISSION_RATE

# ── Strategies ──
TARGETS = [
    {"name": "v9.0_candidate_no2", "combo": "BREAKOUT_20D + MARGIN_BUY_RATIO + MAX_DD_60D + PRICE_POSITION_120D + PRICE_POSITION_20D + PV_CORR_20D"},
    {"name": "v8.0_composite_1", "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D"},
]

# ── Config ──
with open("configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"
bt_cfg = config.get("backtest", {})

FREQ = int(bt_cfg.get("freq", 5)); PS = int(bt_cfg.get("pos_size", 2))
COMM = float(bt_cfg.get("commission_rate", 0.0002)); CAP = float(bt_cfg.get("initial_capital", 1e6))
LKB = int(bt_cfg.get("lookback_window", 252))
DR = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
MH = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
USE_T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

# ── Load ──
print("Loading data...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
std_factors = cached["std_factors"]
all_dates = cached["dates"]
etf_codes = cached["etf_codes"]

first_f = std_factors[list(std_factors.keys())[0]]
dates = first_f.index
T = len(dates)
print(f"Data: {dates[0]} to {dates[-1]} ({T}d, {len(etf_codes)} ETFs)")

# ── Data Feeds ──
data_feeds = {}
for ticker in etf_codes:
    df = pd.DataFrame({"open": ohlcv["open"][ticker], "high": ohlcv["high"][ticker],
                       "low": ohlcv["low"][ticker], "close": ohlcv["close"][ticker],
                       "volume": ohlcv["volume"][ticker]})
    df = df.reindex(dates).ffill().fillna(0.01)
    data_feeds[ticker] = df

# ── Timing ──
timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(dates).fillna(1.0).values)
timing_series = pd.Series(timing_arr, index=dates)
# Regime
rg = bt_cfg.get("regime_gate", {})
gate_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=dates, backtest_config=bt_cfg)
if rg.get("enabled", False):
    timing_series = timing_series * pd.Series(gate_arr, index=dates)

vol_regime_series = pd.Series(1.0, index=dates)
rebalance_schedule = generate_rebalance_schedule(T, LKB, FREQ)

# ── Cost Model ──
cost_model = load_cost_model(config)
qdii_codes = set(FrozenETFPool().qdii_codes)

# ── WFO Metadata ──
wfo = pd.read_parquet("results/run_20260627_111250/wfo_combos_converted.parquet")
def get_meta(combo_str, nf):
    row = wfo[wfo["combo"] == combo_str]
    if len(row) > 0:
        r = row.iloc[0]; ss = r.get("factor_signs", ""); si = r.get("factor_icirs", "")
        if ss and pd.notna(ss):
            return [int(x) for x in str(ss).split(",")], [float(x) for x in str(si).split(",")]
    if "SHARE_CHG_5D" in combo_str and "ADX" in combo_str:
        return [1,1,-1,1,-1], [0.408,17.911,-4.912,4.760,-2.578]
    return [1]*nf, [1.0]*nf

# ── Cloned run_bt_backtest that also returns orders ──
def run_bt_with_orders(combined_score_df, timing_s, vol_regime_s, ec, data_feeds,
                       rebalance_sched, freq, ps, init_cap, comm, use_t1, cost_model, qdii):
    cerebro = bt.Cerebro(cheat_on_open=use_t1)
    cerebro.broker.setcash(init_cap)

    if cost_model is not None and cost_model.is_split_market:
        sizing_comm = max(cost_model.active_tier.a_share, cost_model.active_tier.qdii)
    else:
        sizing_comm = comm

    cost_rates = None
    if cost_model is not None and cost_model.is_split_market and qdii is not None:
        cost_rates = {tkr: cost_model.get_cost(tkr, qdii) for tkr in data_feeds}

    for ticker, df in data_feeds.items():
        rate = cost_rates[ticker] if cost_rates else comm
        cerebro.broker.setcommission(commission=rate, name=ticker, leverage=1.0)

    for ticker, df in data_feeds.items():
        cerebro.adddata(PandasData(dataname=df, name=ticker))

    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", timeframe=bt.TimeFrame.Days, riskfreerate=0.0, annualize=True)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

    cerebro.addstrategy(GenericStrategy, scores=combined_score_df, timing=timing_s,
                        vol_regime=vol_regime_s, etf_codes=ec, freq=freq, pos_size=ps,
                        rebalance_schedule=rebalance_sched, target_vol=0.20, vol_window=20,
                        dynamic_leverage_enabled=True, use_t1_open=use_t1,
                        sizing_commission_rate=sizing_comm, cost_rates=cost_rates,
                        delta_rank=DR, min_hold_days=MH)

    start_val = cerebro.broker.getvalue()
    results = cerebro.run()
    end_val = cerebro.broker.getvalue()
    strat = results[0]
    bt_return = (end_val / start_val) - 1.0

    # Risk metrics
    dd = strat.analyzers.drawdown.get_analysis()
    max_dd = abs(dd.get("max", {}).get("drawdown", 0.0)) / 100.0 if dd.get("max") else 0.0
    sr = strat.analyzers.sharpe.get_analysis()
    sharpe = sr.get("sharperatio", 0.0) if sr.get("sharperatio") is not None else 0.0

    # Trades
    ta = strat.analyzers.trades.get_analysis()
    total_trades = ta.get("total", {}).get("total", 0)
    win_trades = ta.get("won", {}).get("total", 0)
    win_rate = win_trades / total_trades if total_trades > 0 else 0.0
    pnl_total = ta.get("pnl", {}).get("net", {}).get("total", 0.0)

    # Orders (trade log)
    orders = getattr(strat, "orders", [])
    margin_fails = getattr(strat, "margin_failures", 0)

    # Daily returns (from TimeReturn)
    rt = strat.analyzers.timereturn.get_analysis()
    daily_rets = pd.Series({pd.Timestamp(k): v for k, v in rt.items()})

    # Train/Holdout split
    training_end_ts = pd.Timestamp(config["data"].get("training_end_date", "2025-04-30"))
    train_ret = np.nan; ho_ret = np.nan
    if len(daily_rets) > 0:
        train_mask = daily_rets.index <= training_end_ts
        ho_mask = daily_rets.index > training_end_ts
        if train_mask.any():
            train_ret = np.prod(1 + daily_rets[train_mask].values) - 1
        if ho_mask.any():
            ho_ret = np.prod(1 + daily_rets[ho_mask].values) - 1

    risk_metrics = {
        "max_drawdown": max_dd, "sharpe_ratio": sharpe, "total_return": bt_return,
        "annual_return": bt_return, "annual_volatility": 0.0,
        "total_trades": total_trades, "win_rate": win_rate,
        "profit_factor": 0.0, "avg_pnl": 0.0, "avg_len": 0.0, "max_len": 0,
    }
    return bt_return, margin_fails, risk_metrics, daily_rets, train_ret, ho_ret, orders, start_val

# ── Run ──
all_results = {}
for spec in TARGETS:
    name = spec["name"]; combo_str = spec["combo"]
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

    # Build combined scores
    combined = pd.DataFrame(0.0, index=dates, columns=etf_codes)
    for f, s, w in zip(factors_in, signs, weights):
        if f not in std_factors:
            print(f"   MISSING: {f}"); break
        combined = combined.add(s * w * nf * std_factors[f], fill_value=0)
    else:
        t0 = time.time()
        bt_ret, mf, risk, daily_rets, train_ret, ho_ret, orders, start_val = run_bt_with_orders(
            combined, timing_series, vol_regime_series, etf_codes, data_feeds,
            rebalance_schedule, FREQ, PS, CAP, COMM, USE_T1, cost_model, qdii_codes)
        elapsed = time.time() - t0

        print(f"   Full={bt_ret:+.2%}  Train={train_ret:+.2%}  HO={ho_ret:+.2%}  Sharpe={risk['sharpe_ratio']:.2f}  MDD={risk['max_drawdown']:.2%}  Trades={risk['total_trades']}  WinRate={risk['win_rate']:.1%}")
        print(f"   BT time: {elapsed:.1f}s  Orders: {len(orders)}  MarginFails: {mf}")

        all_results[name] = {
            "orders": orders, "bt_return": bt_ret, "train_return": train_ret,
            "holdout_return": ho_ret, "risk": risk, "start_val": start_val,
            "daily_rets": daily_rets, "mf": mf,
        }

# ── Trade Detail: Apr-Jun 2026 ──
print("\n\n" + "=" * 130)
print("TRADE-BY-TRADE: 2026-04-01 to 2026-06-25")
print("=" * 130)

APR = pd.Timestamp("2026-04-01"); JUN = pd.Timestamp("2026-06-27")

for name, r in all_results.items():
    orders = r["orders"]
    recent = [o for o in orders if APR <= pd.Timestamp(o["date"]) <= JUN]

    print(f"\n{'─' * 120}")
    print(f"  {name}")
    print(f"{'─' * 120}")

    if not recent:
        before = sorted([o for o in orders if pd.Timestamp(o["date"]) < APR], key=lambda o: str(o["date"]), reverse=True)
        if before:
            last = before[0]
            print(f"  (No trades in Apr-Jun. Last before: {last['date']} {last['type']} {last['ticker']} @ {last['price']:.3f})")
            # Show holdings at Mar 31
            held = set()
            for o in orders:
                dt = pd.Timestamp(o["date"])
                if dt < APR:
                    if o["type"] == "BUY":
                        held.add(o["ticker"])
                    else:
                        held.discard(o["ticker"])
            print(f"  Holdings at Mar 31: {sorted(held) if held else '(none)'}")
        else:
            print(f"  (No trades)")
        continue

    print(f"  {'Date':<12} {'Ticker':<8} {'B/S':<4} {'Price':>8} {'Shares':>9} {'Value':>13} {'Comm':>8}")
    print(f"  {'─' * 65}")
    total_b = 0; total_s = 0; total_c = 0
    for t in recent:
        dt = str(t["date"])[:10]; tkr = t["ticker"]; act = t["type"]
        pr = t["price"]; sh = t["size"]; val = t["value"]; cm = t["comm"]
        total_c += cm
        if act == "BUY":
            total_b += val + cm
        else:
            total_s += val - cm
        print(f"  {dt:<12} {tkr:<8} {act:<4} {pr:>8.3f} {sh:>9.0f} {val:>13,.0f} {cm:>8,.0f}")
    print(f"  {'─' * 65}")
    print(f"  Bought: {total_b:>13,.0f} | Sold: {total_s:>13,.0f} | Comm: {total_c:>8,.0f} | NetCF: {total_s-total_b:>+12,.0f}")
    print(f"  Trades in period: {len(recent)}")

# ── Monthly P&L ──
print("\n\n" + "=" * 130)
print("MONTHLY P&L: Apr-Jun 2026")
print("=" * 130)

for name, r in all_results.items():
    eq = r["start_val"]
    eq_curve = [eq]
    eq_dates = [dates[0]]
    for dt, ret in r["daily_rets"].items():
        eq *= 1 + ret
        eq_curve.append(eq)
        eq_dates.append(dt)

    eq_arr = np.array(eq_curve)
    eq_dt = pd.DatetimeIndex(eq_dates)

    print(f"\n── {name} ──")
    for m in ["2026-04", "2026-05", "2026-06"]:
        mm = eq_dt.astype(str).str.startswith(m)
        if mm.sum() < 2: continue
        m_dates = eq_dt[mm]
        si = list(eq_dt).index(m_dates[0]); ei = list(eq_dt).index(m_dates[-1])
        mret = eq_arr[ei] / eq_arr[si] - 1
        bar = "#" * max(1, int(abs(mret) * 50))
        print(f"  {m}: {mret:+.2%}  {bar}")

# ── Bottom Line ──
print("\n\n" + "=" * 130)
print("BOTTOM LINE: Apr 1 to Jun 25, 2026")
print("=" * 130)
for name, r in all_results.items():
    eq = r["start_val"]; eq_curve = [eq]; eq_dates_list = [dates[0]]
    for dt, ret in r["daily_rets"].items():
        eq *= 1 + ret; eq_curve.append(eq); eq_dates_list.append(dt)
    eq_arr = np.array(eq_curve); eq_dt = pd.DatetimeIndex(eq_dates_list)
    apr_mask = (eq_dt >= "2026-04-01") & (eq_dt <= "2026-06-27")
    if apr_mask.sum() >= 2:
        ad = eq_dt[apr_mask]; si = list(eq_dt).index(ad[0]); ei = list(eq_dt).index(ad[-1])
        ret = eq_arr[ei] / eq_arr[si] - 1; pnl = eq_arr[ei] - eq_arr[si]
        n_tr = len([o for o in r["orders"] if APR <= pd.Timestamp(o["date"]) <= JUN])
        print(f"\n  {name}:")
        print(f"    Equity: {eq_arr[si]:>14,.0f} -> {eq_arr[ei]:>14,.0f} CNY")
        print(f"    Return: {ret:>+14.2%}  |  P&L: {pnl:>+14,.0f} CNY  |  Trades: {n_tr}")

# ── Save ──
outdir = Path("results/bt_trade_log_20260627"); outdir.mkdir(parents=True, exist_ok=True)
for name, r in all_results.items():
    odf = pd.DataFrame(r["orders"])
    odf.to_csv(outdir / f"{name}_trades.csv", index=False)
    summary = {k: v for k, v in r.items() if k not in ("orders", "daily_rets")}
    summary["risk"] = {str(k): str(v) for k, v in summary.get("risk", {}).items()}
    with open(outdir / f"{name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

print(f"\n\nSaved to: {outdir}")
print("Done.")
