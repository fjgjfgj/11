#!/usr/bin/env python3
"""v8.0 strategies: Holdout 2026-01-01 to 2026-06-25 (VEC engine, production params)."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import warnings

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array
from etf_strategy.core.frozen_params import FrozenETFPool
from scripts.batch_vec_backtest import run_vec_backtest

warnings.filterwarnings("ignore")

# ── v8.0 strategies with WFO metadata ──
STRATEGIES = {
    "v8.0_composite_1": {
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D",
        "signs": [1, 1, -1, 1, -1],
        "icirs": [0.408, 17.911, -4.912, 4.760, -2.578],
    },
    "v8.0_core_4f": {
        "combo": "MARGIN_CHG_10D + PRICE_POSITION_120D + SHARE_CHG_20D + SLOPE_20D",
        "signs": [-1, 1, -1, 1],
        "icirs": [-5.781, 4.760, -1.058, 2.451],
    },
}

# ── Config ──
with open(ROOT / "configs" / "combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
# Extend to latest data
config["data"]["end_date"] = "2026-06-27"

# ── Load data ──
print("Loading data...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])

print("Computing factors...")
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)

fn = cached["factor_names"]
all_dates = cached["dates"]
ec = cached["etf_codes"]
f3d = cached["factors_3d"]
name_to_idx = {n: i for i, n in enumerate(fn)}

print(f"Data: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} days, {len(ec)} ETFs, {len(fn)} factors)")

# ── Params ──
bt_cfg = config["backtest"]
FREQ = int(bt_cfg.get("freq", 5))
PS = int(bt_cfg.get("pos_size", 2))
COMM = float(bt_cfg.get("commission_rate", 0.0002))
CAP = float(bt_cfg.get("initial_capital", 1_000_000))
LKB = int(bt_cfg.get("lookback_window", 252))
DR = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
MH = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

# ── Arrays ──
close = ohlcv["close"][ec].ffill().fillna(1.0).values
open_ = ohlcv["open"][ec].ffill().fillna(1.0).values
high = ohlcv["high"][ec].ffill().fillna(1.0).values
low = ohlcv["low"][ec].ffill().fillna(1.0).values

cost_model = load_cost_model(config)
cost_arr = build_cost_array(cost_model, ec, set(FrozenETFPool().qdii_codes))

timing_mod = LightTimingModule(extreme_threshold=-0.1, extreme_position=0.1)
ts = timing_mod.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(all_dates).fillna(1.0).values)

rg_cfg = bt_cfg.get("regime_gate", {})
if rg_cfg.get("enabled", False):
    gate_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=all_dates, backtest_config=bt_cfg)
    timing_arr = timing_arr * gate_arr
    print("Regime Gate: ON")
else:
    print("Regime Gate: OFF")

print(f"Params: FREQ={FREQ} PS={PS} dr={DR} mh={MH} T1={T1}")

# ── Run VEC ──
print("\n" + "=" * 90)
print("v8.0 STRATEGIES — Holdout 2026-01-01 to 2026-06-25")
print("=" * 90)

results = {}
for label, spec in STRATEGIES.items():
    fin = [f.strip() for f in spec["combo"].split(" + ")]
    nf = len(fin)
    indices = [name_to_idx[f] for f in fin]
    block = f3d[..., indices].copy()

    signs, icirs = spec["signs"], spec["icirs"]
    abs_icirs = [abs(x) for x in icirs]
    total = sum(abs_icirs)
    weights = [a/total for a in abs_icirs] if total > 0 else [1.0/nf]*nf
    for i, (s, w) in enumerate(zip(signs, weights)):
        mult = s * w * nf
        if abs(mult - 1.0) > 1e-6:
            block[:,:,i] *= mult

    eq, full_ret, wr, pf, nt, rd, risk = run_vec_backtest(
        block, close, open_, high, low, timing_arr, list(range(nf)),
        freq=FREQ, pos_size=PS, initial_capital=CAP, commission_rate=COMM,
        lookback=LKB, cost_arr=cost_arr, trailing_stop_pct=0.0,
        stop_on_rebalance_only=True, use_t1_open=T1, delta_rank=DR, min_hold_days=MH)

    # ── Full period ──
    total_sharpe = risk.get("sharpe_ratio", 0) if risk else 0
    total_mdd = risk.get("max_drawdown", 0) if risk else 0

    # ── Holdout: 2026-01-01 onwards ──
    ho_mask = pd.Series(all_dates) >= "2026-01-01"
    ho_idx = pd.Series(all_dates)[ho_mask].index
    ho_start = ho_idx[0]
    ho_eq = eq[ho_start:]
    ho_dates = all_dates[ho_start:]
    ho_ret = ho_eq[-1] / ho_eq[0] - 1

    ho_daily = np.diff(ho_eq) / ho_eq[:-1]
    ho_daily = ho_daily[np.isfinite(ho_daily)]
    ho_sh = np.mean(ho_daily) / max(np.std(ho_daily), 1e-12) * np.sqrt(252) if len(ho_daily) > 1 else 0
    ho_ann = (1 + ho_ret) ** (252 / len(ho_eq)) - 1

    peak = np.maximum.accumulate(ho_eq)
    dd = (ho_eq - peak) / np.where(peak == 0, np.nan, peak)
    ho_mdd = float(abs(np.nanmin(dd[np.isfinite(dd)]))) if len(dd) > 0 else 0

    # Monthly
    monthly = {}
    for i in range(1, len(ho_eq)):
        m = str(ho_dates[i])[:7]
        if m not in monthly:
            monthly[m] = {"s": ho_eq[i-1]}
        monthly[m]["e"] = ho_eq[i]

    print(f"\n── {label} ({nf}F) ──")
    print(f"   {spec['combo']}")
    print(f"   全期 (2020-2026.6): Return={full_ret:+.1%}  Sharpe={total_sharpe:.2f}  MDD={total_mdd:.1%}  Trades={nt}")
    print(f"   Holdout (Jan-Jun 2026):")
    print(f"     Return={ho_ret:+.2%}  Ann={ho_ann:+.1%}  Sharpe={ho_sh:.2f}  MDD={ho_mdd:.1%}")
    print(f"     Equity: {ho_eq[0]:.4f} -> {ho_eq[-1]:.4f}")
    print(f"     Monthly:")
    for m in sorted(monthly.keys()):
        mret = monthly[m]["e"] / monthly[m]["s"] - 1
        bar = "█" * max(1, int(abs(mret) * 60))
        print(f"       {m}: {mret:+.2%}  {bar}")

    results[label] = {"ret": ho_ret, "sharpe": ho_sh, "mdd": ho_mdd, "full": full_ret,
                       "trades": nt, "combo": spec["combo"], "nf": nf,
                       "equity": ho_eq, "dates": ho_dates}

# ── Summary ──
print("\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)
for label, r in results.items():
    print(f"  {label:25s}  HO(Jan-Jun)={r['ret']:+.2%}  HO_Sharpe={r['sharpe']:.2f}  HO_MDD={r['mdd']:.1%}")

print("\nDone.")
