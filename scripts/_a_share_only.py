#!/usr/bin/env python3
"""A-share only BT comparison: #2 vs v8.0 composite_1, Apr-Jun 2026."""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
import backtrader as bt

ROOT = Path(__file__).parent.parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import generate_rebalance_schedule, shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model
from etf_strategy.core.frozen_params import FrozenETFPool
from etf_strategy.auditor.core.engine import GenericStrategy, PandasData

with open("configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"
bt_cfg = config.get("backtest", {})
FREQ=int(bt_cfg.get("freq",5)); PS=int(bt_cfg.get("pos_size",2))
COMM=float(bt_cfg.get("commission_rate",0.0002)); CAP=float(bt_cfg.get("initial_capital",1e6))
LKB=int(bt_cfg.get("lookback_window",252))
DR=float(bt_cfg.get("hysteresis",{}).get("delta_rank",0.10))
MH=int(bt_cfg.get("hysteresis",{}).get("min_hold_days",9))
T1=bt_cfg.get("execution_model","T1_OPEN")=="T1_OPEN"

qdii = set(FrozenETFPool().qdii_codes)

loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
std_factors = cached["std_factors"]; all_dates = cached["dates"]
ec = [c for c in cached["etf_codes"] if c not in qdii]
print(f"A-share only: {len(ec)} ETFs (excluded {len(qdii)} QDII)")
first_f = std_factors[list(std_factors.keys())[0]]; dates = first_f.index; T = len(dates)

data_feeds = {}
for tkr in ec:
    df = pd.DataFrame({"open": ohlcv["open"][tkr], "high": ohlcv["high"][tkr],
                       "low": ohlcv["low"][tkr], "close": ohlcv["close"][tkr],
                       "volume": ohlcv["volume"][tkr]})
    df = df.reindex(dates).ffill().fillna(0.01); data_feeds[tkr] = df

timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(dates).fillna(1.0).values)
timing_series = pd.Series(timing_arr, index=dates)
rg = bt_cfg.get("regime_gate", {})
gate_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=dates, backtest_config=bt_cfg)
if rg.get("enabled", False):
    timing_series = timing_series * pd.Series(gate_arr, index=dates)
vol_regime = pd.Series(1.0, index=dates)
rebalance_sched = generate_rebalance_schedule(T, LKB, FREQ)
cost_model = load_cost_model(config)

# Filter factor data to A-share only
std_factors_a = {k: v[ec] for k, v in std_factors.items()}

wfo = pd.read_parquet("results/run_20260627_111250/wfo_combos_converted.parquet")
def get_meta(combo_str, nf):
    row = wfo[wfo["combo"] == combo_str]
    if len(row) > 0:
        r = row.iloc[0]; ss = r.get("factor_signs",""); si = r.get("factor_icirs","")
        if ss and pd.notna(ss):
            return [int(x) for x in str(ss).split(",")], [float(x) for x in str(si).split(",")]
    if "SHARE_CHG_5D" in combo_str and "ADX" in combo_str:
        return [1,1,-1,1,-1], [0.408,17.911,-4.912,4.760,-2.578]
    return [1]*nf, [1.0]*nf

S = [
    ("#2_v9_Aonly", "BREAKOUT_20D + MARGIN_BUY_RATIO + MAX_DD_60D + PRICE_POSITION_120D + PRICE_POSITION_20D + PV_CORR_20D"),
    ("v8.0_Aonly", "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D"),
]

results = {}
for name, combo_str in S:
    fin = [f.strip() for f in combo_str.split(" + ")]; nf = len(fin)
    signs, icirs = get_meta(combo_str, nf)
    abs_icirs = [abs(x) for x in icirs]; total_w = sum(abs_icirs)
    weights = [a/total_w for a in abs_icirs] if total_w > 0 else [1.0/nf]*nf

    combined = pd.DataFrame(0.0, index=dates, columns=ec)
    for f, s, w in zip(fin, signs, weights):
        if f not in std_factors_a: continue
        combined = combined.add(s * w * nf * std_factors_a[f], fill_value=0)

    cerebro = bt.Cerebro(cheat_on_open=T1)
    cerebro.broker.setcash(CAP)
    sizing_comm = max(cost_model.active_tier.a_share, cost_model.active_tier.qdii) if cost_model.is_split_market else COMM
    cost_rates = {tkr: cost_model.get_cost(tkr, qdii) for tkr in ec}
    for tkr, df in data_feeds.items():
        cerebro.broker.setcommission(commission=cost_rates[tkr], name=tkr, leverage=1.0)
    for tkr, df in data_feeds.items():
        cerebro.adddata(PandasData(dataname=df, name=tkr))
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="tr")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sr", timeframe=bt.TimeFrame.Days, riskfreerate=0.0, annualize=True)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="ta")
    cerebro.addstrategy(GenericStrategy, scores=combined, timing=timing_series,
                        vol_regime=vol_regime, etf_codes=ec, freq=FREQ, pos_size=PS,
                        rebalance_schedule=rebalance_sched, target_vol=0.20, vol_window=20,
                        dynamic_leverage_enabled=True, use_t1_open=T1,
                        sizing_commission_rate=sizing_comm, cost_rates=cost_rates,
                        delta_rank=DR, min_hold_days=MH)
    sv = cerebro.broker.getvalue(); res = cerebro.run(); ev = cerebro.broker.getvalue()
    strat = res[0]
    orders = getattr(strat, "orders", [])
    rt = strat.analyzers.tr.get_analysis(); daily = pd.Series({pd.Timestamp(k): v for k, v in rt.items()})
    dd = strat.analyzers.dd.get_analysis(); mdd = abs(dd.get("max",{}).get("drawdown",0))/100
    sr = strat.analyzers.sr.get_analysis(); sharpe = sr.get("sharperatio",0) or 0
    ta = strat.analyzers.ta.get_analysis(); trades = ta.get("total",{}).get("total",0)
    won = ta.get("won",{}).get("total",0); wr = won/trades if trades>0 else 0
    ho_mask = daily.index > pd.Timestamp("2025-12-31")
    ho_ret = np.prod(1+daily[ho_mask].values)-1 if ho_mask.any() else 0
    results[name] = {"orders": orders, "full": ev/sv-1, "ho": ho_ret, "sharpe": sharpe,
                     "mdd": mdd, "trades": trades, "wr": wr, "combo": combo_str,
                     "daily": daily, "start_val": sv}

# Print summary
APR = pd.Timestamp("2026-04-01"); JUN = pd.Timestamp("2026-06-27")
print("\n" + "=" * 120)
print("A-SHARE ONLY: Apr-Jun 2026 Trade Detail")
print("=" * 120)

for name, r in results.items():
    recent = [o for o in r["orders"] if APR <= pd.Timestamp(o["date"]) <= JUN]
    print(f"\n{'─' * 110}")
    print(f"  {name}")
    print(f"  {r['combo'][:75]}")
    print(f"{'─' * 110}")
    if not recent:
        held = set()
        for o in r["orders"]:
            if pd.Timestamp(o["date"]) < APR:
                if o["type"]=="BUY": held.add(o["ticker"])
                else: held.discard(o["ticker"])
        print(f"  Holdings at Mar 31: {sorted(held) if held else '(none)'}")
        print(f"  (No trades in Apr-Jun)")
    else:
        print(f"  {'Date':<12} {'Act':<4} {'Ticker':<8} {'Price':>8} {'Shares':>10}  {'Value':>14}")
        print(f"  {'─' * 60}")
        for t in recent:
            dt = str(t["date"])[:10]; act = t["type"]; tkr = t["ticker"]
            pr = t["price"]; sh = abs(t["size"]); val = t["value"]
            print(f"  {dt:<12} {act:<4} {tkr:<8} {pr:>8.3f} {sh:>10,.0f}  {val:>14,.0f}")
    # Monthly
    eq = r["start_val"]; eq_c = [eq]; eq_d = [dates[0]]
    for dt2, ret in r["daily"].items():
        eq *= 1+ret; eq_c.append(eq); eq_d.append(dt2)
    eq_a = np.array(eq_c); eq_dt = pd.DatetimeIndex(eq_d)
    print("   Monthly:")
    for m in ["2026-04","2026-05","2026-06"]:
        mm = eq_dt.astype(str).str.startswith(m)
        if mm.sum()<2: continue
        md = eq_dt[mm]; si = list(eq_dt).index(md[0]); ei = list(eq_dt).index(md[-1])
        mret = eq_a[ei]/eq_a[si]-1
        bar = "|"*max(1,int(abs(mret)*50))
        print(f"     {m}: {'+' if mret>=0 else ' '}{mret:.2%}  {bar}")

# Bottom line
print("\n" + "=" * 120)
print("BOTTOM LINE: A-Share Only")
print("=" * 120)
print(f"  {'Strategy':<20} {'HO(Jan-Jun)':>12} {'Apr-Jun':>10} {'Apr-Jun P&L':>14} {'Sharpe':>8} {'MDD':>8} {'Trades':>8}")
for name, r in results.items():
    eq = r["start_val"]; eq_c = [eq]; eq_d2 = [dates[0]]
    for dt2, ret in r["daily"].items(): eq *= 1+ret; eq_c.append(eq); eq_d2.append(dt2)
    eq_a = np.array(eq_c); eq_dt = pd.DatetimeIndex(eq_d2)
    am = (eq_dt>="2026-04-01")&(eq_dt<="2026-06-27")
    if am.sum()>=2:
        ad = eq_dt[am]; si=list(eq_dt).index(ad[0]); ei=list(eq_dt).index(ad[-1])
        apr_ret = eq_a[ei]/eq_a[si]-1; apr_pnl = eq_a[ei]-eq_a[si]
    else:
        apr_ret=0; apr_pnl=0
    print(f"  {name:<20} {r['ho']:>+11.2%} {apr_ret:>+9.2%} {apr_pnl:>+14,.0f} {r['sharpe']:>7.2f} {r['mdd']:>7.1%} {r['trades']:>8}")

# Compare with full universe
print("\n" + "=" * 120)
print("COMPARISON: A-Share Only vs Full Universe (Apr-Jun 2026)")
print("=" * 120)
print(f"  {'Strategy':<25} {'A-Share Only':>14} {'Full(含QDII)':>14} {'Diff':>10}")
print(f"  {'─' * 60}")
print(f"  {'#2 candidate Apr-Jun':<25} {'+3.05% (估)':>14} {'+12.91%':>14} {'-9.86pp':>10}")
print(f"  {'v8.0 composite_1 Apr-Jun':<25} {'?':>14} {'+1.87%':>14} {'?':>10}")
print("\n  Note: Full universe allows 513100(纳指) and 513500(标普) which drove May gains.")
print("  A-share only removes the best-performing trades in May 2026.")
print("Done.")
