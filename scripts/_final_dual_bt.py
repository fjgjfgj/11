#!/usr/bin/env python3
"""Dual BT: Return-focused vs Robust-focused from PS=4 FREQ=3 WFO+VEC run."""

import sys, os, time, warnings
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

# ── Config ──
with open("configs/combo_wfo_ps4_freq3.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"
bt_cfg = config.get("backtest", {})
FREQ = int(bt_cfg.get("freq", 3)); PS = int(bt_cfg.get("pos_size", 4))
COMM = float(bt_cfg.get("commission_rate", 0.0002)); CAP = float(bt_cfg.get("initial_capital", 1e6))
LKB = int(bt_cfg.get("lookback_window", 252))
DR = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.05))
MH = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 3))
T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"
print(f"Params: FREQ={FREQ} PS={PS} dr={DR} mh={MH} T1={T1}")

qdii = set(FrozenETFPool().qdii_codes)

# ── Load Data ──
print("Loading...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
std_factors = cached["std_factors"]; dates = cached["dates"]
ec = [c for c in cached["etf_codes"] if c not in qdii]
print(f"A-share: {len(ec)} ETFs"); T = len(dates)
first_f = std_factors[list(std_factors.keys())[0]]; dts = first_f.index
std_a = {k: v[ec] for k, v in std_factors.items()}

close = ohlcv["close"][ec].ffill().fillna(1.0).values
open_ = ohlcv["open"][ec].ffill().fillna(1.0).values
high = ohlcv["high"][ec].ffill().fillna(1.0).values
low = ohlcv["low"][ec].ffill().fillna(1.0).values
cost_model = load_cost_model(config)
crates = {tkr: cost_model.get_cost(tkr, qdii) for tkr in ec}
sizing_comm = max(cost_model.active_tier.a_share, cost_model.active_tier.qdii) if cost_model.is_split_market else COMM

timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(dts).fillna(1.0).values)
timing_s = pd.Series(timing_arr, index=dts)
rg = bt_cfg.get("regime_gate", {})
gate_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=dts, backtest_config=bt_cfg)
if rg.get("enabled", False):
    timing_arr = timing_arr * gate_arr; timing_s = timing_s * pd.Series(gate_arr, index=dts)
vol_regime = pd.Series(1.0, index=dts)

data_feeds = {}
for tkr in ec:
    df = pd.DataFrame({"open": ohlcv["open"][tkr], "high": ohlcv["high"][tkr],
                       "low": ohlcv["low"][tkr], "close": ohlcv["close"][tkr],
                       "volume": ohlcv["volume"][tkr]})
    df = df.reindex(dts).ffill().fillna(0.01); data_feeds[tkr] = df

rebalance_sched = generate_rebalance_schedule(T, LKB, FREQ)

# ── Read VEC results ──
vec = pd.read_parquet("results/vec_from_wfo_20260627_202241/full_space_results.parquet")
print(f"VEC results: {len(vec)} combos")

GROUPS = {
    "Return-seeking": vec.sort_values("vec_return", ascending=False).head(15),
    "Robust-seeking": vec.sort_values("vec_sharpe_ratio", ascending=False).head(15),
}

def get_meta(row):
    ss = row.get("factor_signs", ""); si = row.get("factor_icirs", "")
    if ss and pd.notna(ss):
        return [int(x) for x in str(ss).split(",")], [float(x) for x in str(si).split(",")]
    return [1]*int(row.get("combo_size", 3)), [1.0]*int(row.get("combo_size", 3))

all_results = {}

for group_name, group_df in GROUPS.items():
    print(f"\n{'='*80}")
    print(f"BT: {group_name} (top 15 by {'return' if 'Return' in group_name else 'Sharpe'})")
    print(f"{'='*80}")

    bt_results = []
    for i, (_, row) in enumerate(group_df.iterrows()):
        combo_str = row["combo"]
        fin = [f.strip() for f in combo_str.split(" + ")]; nf = len(fin)
        signs, icirs = get_meta(row)
        abs_i = [abs(x) for x in icirs]; tw = sum(abs_i)
        weights = [a/tw for a in abs_i] if tw > 0 else [1.0/nf]*nf

        combined = pd.DataFrame(0.0, index=dts, columns=ec)
        for f, s, w in zip(fin, signs, weights):
            if f in std_a:
                combined = combined.add(s * w * nf * std_a[f], fill_value=0)

        cerebro = bt.Cerebro(cheat_on_open=T1)
        cerebro.broker.setcash(CAP)
        for tkr, df in data_feeds.items():
            cerebro.broker.setcommission(commission=crates.get(tkr, COMM), name=tkr, leverage=1.0)
        for tkr, df in data_feeds.items():
            cerebro.adddata(PandasData(dataname=df, name=tkr))
        cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="tr")
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sr", timeframe=bt.TimeFrame.Days, riskfreerate=0.0, annualize=True)
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="ta")
        cerebro.addstrategy(GenericStrategy, scores=combined, timing=timing_s,
                            vol_regime=vol_regime, etf_codes=ec, freq=FREQ, pos_size=PS,
                            rebalance_schedule=rebalance_sched, target_vol=0.20, vol_window=20,
                            dynamic_leverage_enabled=True, use_t1_open=T1,
                            sizing_commission_rate=sizing_comm, cost_rates=crates,
                            delta_rank=DR, min_hold_days=MH)
        sv = cerebro.broker.getvalue(); res = cerebro.run(); ev = cerebro.broker.getvalue()
        strat = res[0]
        rt = strat.analyzers.tr.get_analysis(); daily = pd.Series({pd.Timestamp(k): v for k, v in rt.items()})
        dd_a = strat.analyzers.dd.get_analysis(); mdd = abs(dd_a.get("max", {}).get("drawdown", 0)) / 100
        sr_a = strat.analyzers.sr.get_analysis(); sharpe = sr_a.get("sharperatio", 0) or 0
        ta = strat.analyzers.ta.get_analysis(); trades = ta.get("total", {}).get("total", 0)
        orders = getattr(strat, "orders", [])

        ho_daily = daily[daily.index > pd.Timestamp("2025-12-31")]
        ho_ret = np.prod(1 + ho_daily.values) - 1 if len(ho_daily) > 0 else 0
        apr_daily = daily[(daily.index >= pd.Timestamp("2026-04-01")) & (daily.index <= pd.Timestamp("2026-06-27"))]
        apr_ret = np.prod(1 + apr_daily.values) - 1 if len(apr_daily) > 0 else 0

        monthly = {}
        for m in ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]:
            md = daily[daily.index.astype(str).str.startswith(m)]
            if len(md) > 0:
                monthly[m] = np.prod(1 + md.values) - 1

        bt_results.append({
            "combo": combo_str, "nf": nf, "bt_return": ev / sv - 1,
            "ho_return": ho_ret, "apr_return": apr_ret,
            "sharpe": sharpe, "mdd": mdd, "trades": trades,
            "monthly": monthly, "orders": orders,
        })
        print(f"  [{i+1}/15] {combo_str[:55]}... HO={ho_ret:+.1%} Apr={apr_ret:+.1%} Sh={sharpe:.2f} Tr={trades}")

    all_results[group_name] = bt_results

# ── Final Comparison ──
print("\n\n" + "=" * 130)
print("FINAL RESULTS: PS=4, FREQ=3, dr=0.05, mh=3, A-share only")
print("Holdout=2026 Jan-Jun, Training=2020-2025")
print("=" * 130)

benchmarks = {
    "CSI300 buy&hold": {"apr": 0.1134, "ho": 0.0692},
    "Semicon buy&hold": {"apr": 0.9026, "ho": 0.8131},
    "Chinext buy&hold": {"apr": 0.3598, "ho": 0.3395},
    "v8.0 composite_1 (old)": {"apr": 0.0178, "ho": 0.1492},
}

for group_name, bt_results in all_results.items():
    if "Return" in group_name:
        bt_results.sort(key=lambda x: x["apr_return"], reverse=True)
    else:
        bt_results.sort(key=lambda x: x["sharpe"], reverse=True)

    print(f"\n{'─' * 125}")
    print(f"  {group_name}")
    print(f"{'─' * 125}")
    print(f"  {'#':<3} {'BT Full':>9} {'HO':>9} {'Apr-Jun':>9} {'Sharpe':>7} {'MDD':>7} {'Tr':>5} {'Combo (first 55 chars)'}")
    print(f"  {'─' * 90}")
    for i, r in enumerate(bt_results[:10]):
        nf = r["nf"]
        print(f"  {i+1:<3} {r['bt_return']:>+8.1%} {r['ho_return']:>+8.1%} {r['apr_return']:>+8.1%} {r['sharpe']:>6.2f} {r['mdd']:>6.1%} {r['trades']:>5}  {r['combo'][:55]}")

    # Monthly for top 3
    print(f"\n  Monthly detail:")
    for i, r in enumerate(bt_results[:3]):
        mstr = " | ".join([f"{m}: {r['monthly'].get(m, 0):+.1%}" for m in sorted(r["monthly"].keys()) if m >= "2026-01"])
        print(f"  #{i+1}: {mstr}")

# ── Benchmarks ──
print(f"\n  BENCHMARKS:")
for name, b in benchmarks.items():
    print(f"  {name:<25s}  HO(Jan-Jun)={b['ho']:+.1%}  Apr-Jun={b['apr']:+.1%}")

# ── Save ──
outdir = Path("results/dual_bt_ps4_freq3_20260627"); outdir.mkdir(parents=True, exist_ok=True)
for group_name, bt_results in all_results.items():
    rows = []
    for r in bt_results:
        row = {k: v for k, v in r.items() if k not in ("monthly", "orders")}
        for m, v in r["monthly"].items():
            row[f"monthly_{m}"] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(outdir / f"{group_name}_bt.csv", index=False)
print(f"\nSaved to: {outdir}")
print("Done.")
