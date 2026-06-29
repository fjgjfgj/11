#!/usr/bin/env python3
"""Dual experiment: Return-seeking vs Robustness-seeking.
POS_SIZE=4, A-share only, two FREQ/hysteresis configs.
"""

import sys, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
import backtrader as bt
from joblib import Parallel, delayed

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
from batch_vec_backtest import run_vec_backtest

# ── Experiment Configs ──
EXPERIMENTS = {
    "Exp1_Return": {
        "freq": 3, "pos_size": 4, "dr": 0.05, "mh": 3,
        "label": "Return-seeking (激进)",
    },
    "Exp2_Robust": {
        "freq": 5, "pos_size": 4, "dr": 0.10, "mh": 9,
        "label": "Robustness-seeking (稳健)",
    },
}

# ── Load Data ──
with open("configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"
COMM = float(config["backtest"].get("commission_rate", 0.0002))
CAP = float(config["backtest"].get("initial_capital", 1e6))
LKB = int(config["backtest"].get("lookback_window", 252))
T1 = config["backtest"].get("execution_model", "T1_OPEN") == "T1_OPEN"

qdii = set(FrozenETFPool().qdii_codes)

print("Loading data...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
std_factors = cached["std_factors"]; all_dates = cached["dates"]
ec = [c for c in cached["etf_codes"] if c not in qdii]
print(f"A-share: {len(ec)} ETFs")

first_f = std_factors[list(std_factors.keys())[0]]; dates = first_f.index; T = len(dates)

# Filter factors to A-share only
std_a = {k: v[ec] for k, v in std_factors.items()}

# Price arrays
close = ohlcv["close"][ec].ffill().fillna(1.0).values
open_ = ohlcv["open"][ec].ffill().fillna(1.0).values
high = ohlcv["high"][ec].ffill().fillna(1.0).values
low = ohlcv["low"][ec].ffill().fillna(1.0).values

# Cost
cost_model = load_cost_model(config)
crates = {tkr: cost_model.get_cost(tkr, qdii) for tkr in ec}
cost_arr = np.array([crates.get(tkr, COMM) for tkr in ec])

# Timing + Regime
timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(dates).fillna(1.0).values)
timing_s = pd.Series(timing_arr, index=dates)
bt_cfg = config.get("backtest", {})
rg = bt_cfg.get("regime_gate", {})
gate_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=dates, backtest_config=bt_cfg)
if rg.get("enabled", False):
    timing_arr = timing_arr * gate_arr
    timing_s = timing_s * pd.Series(gate_arr, index=dates)

vol_regime = pd.Series(1.0, index=dates)

# ── Load WFO combos ──
wfo = pd.read_parquet("results/run_20260627_111250/wfo_combos_converted.parquet")
# Sort by execution_score or decent proxy
sort_col = "execution_score" if "execution_score" in wfo.columns else "mean_oos_return"
if sort_col not in wfo.columns: sort_col = "cum_oos_return"
wfo = wfo.sort_values(sort_col, ascending=False)
print(f"WFO combos loaded: {len(wfo)}")

# ── Helper: build combined score ──
def get_signs_icirs(combo_str, nf):
    row = wfo[wfo["combo"] == combo_str]
    if len(row) > 0:
        r = row.iloc[0]; ss = r.get("factor_signs", ""); si = r.get("factor_icirs", "")
        if ss and pd.notna(ss):
            return [int(x) for x in str(ss).split(",")], [float(x) for x in str(si).split(",")]
    return [1]*nf, [1.0]*nf

def build_scores(combo_str):
    fin = [f.strip() for f in combo_str.split(" + ")]; nf = len(fin)
    signs, icirs = get_signs_icirs(combo_str, nf)
    abs_i = [abs(x) for x in icirs]; tw = sum(abs_i)
    weights = [a/tw for a in abs_i] if tw > 0 else [1.0/nf]*nf
    combined = np.zeros((T, len(ec)))
    for f, s, w in zip(fin, signs, weights):
        if f in std_a:
            combined += s * w * nf * std_a[f].values
    return combined, fin, signs, icirs, nf

# ── VEC runner ──
def run_vec(combo_str, freq, ps, dr, mh):
    combined, fin, signs, icirs, nf = build_scores(combo_str)
    fac_3d = np.zeros((T, len(ec), nf))
    for i in range(nf):
        if fin[i] in std_a:
            fac_3d[:,:,i] = std_a[fin[i]].values
    # Pre-multiply
    abs_i = [abs(x) for x in icirs]; tw = sum(abs_i)
    weights = [a/tw for a in abs_i] if tw > 0 else [1.0/nf]*nf
    for i, (s, w) in enumerate(zip(signs, weights)):
        mult = s * w * nf
        if abs(mult - 1.0) > 1e-6:
            fac_3d[:,:,i] *= mult
    try:
        eq, total_ret, wr, pf, nt, rd, risk = run_vec_backtest(
            fac_3d, close, open_, high, low, timing_arr, list(range(nf)),
            freq=freq, pos_size=ps, initial_capital=CAP, commission_rate=COMM,
            lookback=LKB, cost_arr=cost_arr, trailing_stop_pct=0.0,
            stop_on_rebalance_only=True, use_t1_open=T1,
            delta_rank=dr, min_hold_days=mh)
        # Extract holdout returns
        ho_mask = pd.Series(all_dates) >= "2026-01-01"
        ho_idx = pd.Series(all_dates)[ho_mask].index
        if len(ho_idx) >= 2:
            ho_start = ho_idx[0]; ho_eq = eq[ho_start:]
            ho_ret = ho_eq[-1] / ho_eq[0] - 1
            # Apr-Jun only
            apr_mask = pd.Series(all_dates) >= "2026-04-01"
            apr_idx = pd.Series(all_dates)[apr_mask].index
            if len(apr_idx) >= 2:
                apr_start = apr_idx[0]; apr_eq = eq[apr_start:]
                apr_ret = apr_eq[-1] / apr_eq[0] - 1
            else:
                apr_ret = 0.0
        else:
            ho_ret = 0.0; apr_ret = 0.0
        return {
            "combo": combo_str, "nf": nf, "total_return": total_ret,
            "ho_return": ho_ret, "apr_return": apr_ret,
            "sharpe": risk.get("sharpe_ratio", 0) if risk else 0,
            "mdd": risk.get("max_drawdown", 0) if risk else 0,
            "trades": nt, "win_rate": wr,
        }
    except Exception as e:
        return None

# ── BT runner ──
def run_bt_single(combo_str, freq, ps, dr, mh):
    combined, fin, signs, icirs, nf = build_scores(combo_str)
    combined_df = pd.DataFrame(combined, index=dates, columns=ec)
    # Build data feeds
    data_feeds = {}
    for tkr in ec:
        df = pd.DataFrame({"open": ohlcv["open"][tkr], "high": ohlcv["high"][tkr],
                           "low": ohlcv["low"][tkr], "close": ohlcv["close"][tkr],
                           "volume": ohlcv["volume"][tkr]})
        df = df.reindex(dates).ffill().fillna(0.01); data_feeds[tkr] = df

    rebalance_sched = generate_rebalance_schedule(T, LKB, freq)
    sizing_comm = max(cost_model.active_tier.a_share, cost_model.active_tier.qdii) if cost_model.is_split_market else COMM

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
    cerebro.addstrategy(GenericStrategy, scores=combined_df, timing=timing_s,
                        vol_regime=vol_regime, etf_codes=ec, freq=freq, pos_size=ps,
                        rebalance_schedule=rebalance_sched, target_vol=0.20, vol_window=20,
                        dynamic_leverage_enabled=True, use_t1_open=T1,
                        sizing_commission_rate=sizing_comm, cost_rates=crates,
                        delta_rank=dr, min_hold_days=mh)
    sv = cerebro.broker.getvalue(); res = cerebro.run(); ev = cerebro.broker.getvalue()
    strat = res[0]
    rt = strat.analyzers.tr.get_analysis(); daily = pd.Series({pd.Timestamp(k): v for k, v in rt.items()})
    dd_a = strat.analyzers.dd.get_analysis(); mdd = abs(dd_a.get("max",{}).get("drawdown",0))/100
    sr_a = strat.analyzers.sr.get_analysis(); sharpe = sr_a.get("sharperatio",0) or 0
    ta = strat.analyzers.ta.get_analysis(); trades = ta.get("total",{}).get("total",0)
    # Holdout
    ho_daily = daily[daily.index > pd.Timestamp("2025-12-31")]
    ho_ret = np.prod(1+ho_daily.values)-1 if len(ho_daily)>0 else 0
    apr_daily = daily[(daily.index >= pd.Timestamp("2026-04-01")) & (daily.index <= pd.Timestamp("2026-06-27"))]
    apr_ret = np.prod(1+apr_daily.values)-1 if len(apr_daily)>0 else 0
    return {"combo": combo_str, "nf": nf, "bt_return": ev/sv-1, "ho_return": ho_ret,
            "apr_return": apr_ret, "sharpe": sharpe, "mdd": mdd, "trades": trades}

# ── Run Experiments ──
TOP_N_WFO = 100  # How many WFO combos to VEC-test
TOP_N_BT = 15    # How many VEC to BT-test

all_bt_results = {}

for exp_name, params in EXPERIMENTS.items():
    freq = params["freq"]; ps = params["pos_size"]; dr = params["dr"]; mh = params["mh"]
    print(f"\n{'='*80}")
    print(f"EXPERIMENT: {params['label']}")
    print(f"  FREQ={freq} POS_SIZE={ps} dr={dr} mh={mh} (A-share only)")
    print(f"{'='*80}")

    # Step 1: VEC test top WFO combos
    print(f"  VEC testing top {TOP_N_WFO} WFO combos...")
    top_combos = wfo.head(TOP_N_WFO)
    vec_results = []
    for i, (_, row) in enumerate(top_combos.iterrows()):
        combo_str = row["combo"]
        r = run_vec(combo_str, freq, ps, dr, mh)
        if r:
            vec_results.append(r)
        if (i+1) % 20 == 0:
            print(f"    VEC: {i+1}/{TOP_N_WFO}...")
    print(f"    VEC done: {len(vec_results)} valid results")

    # Step 2: Select top by appropriate metric
    if "Return" in exp_name:
        vec_results.sort(key=lambda x: x["apr_return"], reverse=True)
        sort_metric = "Apr-Jun return"
    else:
        vec_results.sort(key=lambda x: x["sharpe"] / max(x["mdd"], 0.001), reverse=True)
        sort_metric = "Sharpe/MDD"

    bt_candidates = vec_results[:TOP_N_BT]

    # Step 3: BT test
    print(f"  BT testing top {len(bt_candidates)} (sorted by {sort_metric})...")
    bt_results = []
    for i, v in enumerate(bt_candidates):
        combo_str = v["combo"]
        print(f"    BT {i+1}/{len(bt_candidates)}: {combo_str[:60]}...")
        r = run_bt_single(combo_str, freq, ps, dr, mh)
        if r:
            bt_results.append(r)
    print(f"    BT done: {len(bt_results)} results")

    all_bt_results[exp_name] = bt_results

# ── Comparison Output ──
print("\n\n" + "=" * 130)
print("FINAL COMPARISON: Return-seeking vs Robustness-seeking")
print("POS_SIZE=4, A-share only, Holdout=2026 Jan-Jun, Apr-Jun focus")
print("=" * 130)

for exp_name, bt_results in all_bt_results.items():
    params = EXPERIMENTS[exp_name]
    print(f"\n{'─' * 120}")
    print(f"  {params['label']} (FREQ={params['freq']} PS={params['pos_size']} dr={params['dr']} mh={params['mh']})")
    print(f"{'─' * 120}")
    # Sort by appropriate metric
    if "Return" in exp_name:
        bt_results.sort(key=lambda x: x["apr_return"], reverse=True)
    else:
        bt_results.sort(key=lambda x: x["sharpe"], reverse=True)

    print(f"  {'Rank':<5} {'BT Full':>9} {'BT HO':>9} {'BT Apr-Jun':>10} {'Sharpe':>7} {'MDD':>7} {'Tr':>4} {'Combo (first 60 chars)'}")
    print(f"  {'─' * 85}")
    for i, r in enumerate(bt_results[:10]):
        print(f"  {i+1:<5} {r['bt_return']:>+8.1%} {r['ho_return']:>+8.1%} {r['apr_return']:>+9.2%} {r['sharpe']:>6.2f} {r['mdd']:>6.1%} {r['trades']:>4}  {r['combo'][:60]}")

# Save
outdir = Path("results/dual_experiment_20260627"); outdir.mkdir(parents=True, exist_ok=True)
for exp_name, bt_results in all_bt_results.items():
    pd.DataFrame(bt_results).to_csv(outdir / f"{exp_name}_bt_results.csv", index=False)
print(f"\nSaved to: {outdir}")
print("Done.")
