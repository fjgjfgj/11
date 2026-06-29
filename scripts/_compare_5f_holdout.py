#!/usr/bin/env python3
"""Compare two 5F strategies on 2026-03-01 to 2026-06-25 (extended data).

Uses WFO metadata (factor_signs + factor_icirs) for correct signal direction.
Production params: FREQ=5, hysteresis, T1, regime gate.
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

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array
from etf_strategy.core.frozen_params import FrozenETFPool
from scripts.batch_vec_backtest import run_vec_backtest

warnings.filterwarnings("ignore")

# ── Config ──
with open(ROOT / "configs" / "combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Extend end_date to actual available data (2026-06-25)
config["data"]["end_date"] = "2026-06-27"

# Two strategies with WFO metadata from Run 3
STRATEGIES = {
    "v8.0_composite_1": {
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D",
        "signs": [+1, +1, -1, +1, -1],
        "icirs": [0.408, 17.911, -4.912, 4.760, -2.578],
    },
    "best_5F_run3": {
        "combo": "AMIHUD_ILLIQUIDITY + BREAKOUT_20D + MAX_DD_60D + PRICE_POSITION_20D + PV_CORR_20D",
        "signs": [+1, +1, -1, +1, +1],
        "icirs": [-0.382, 17.911, -1.570, 22.373, 1.327],
    },
}

# ── Load Data ──
print("Loading OHLCV data (extended to 2026-06-27)...")
loader = DataLoader(
    data_dir=config["data"].get("data_dir"),
    cache_dir=config["data"].get("cache_dir"),
)
ohlcv = loader.load_ohlcv(
    etf_codes=config["data"]["symbols"],
    start_date=config["data"]["start_date"],
    end_date=config["data"]["end_date"],
)

# ── Compute Factors ──
print("Computing factors...")
factor_cache = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = factor_cache.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)

factor_names_list = cached["factor_names"]
all_dates = cached["dates"]
etf_codes = cached["etf_codes"]
factors_3d = cached["factors_3d"]

T, N, F = factors_3d.shape
print(f"Data: {all_dates[0]} to {all_dates[-1]} ({T} days, {N} ETFs, {F} factors)")

# ── Backtest Params ──
bt_cfg = config["backtest"]
FREQ = int(bt_cfg.get("freq", 5))
POS_SIZE = int(bt_cfg.get("pos_size", 2))
COMMISSION = float(bt_cfg.get("commission_rate", 0.0002))
INIT_CAP = float(bt_cfg.get("initial_capital", 1_000_000))
LOOKBACK = int(bt_cfg.get("lookback_window", 252))
DELTA_RANK = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
MIN_HOLD = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
USE_T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

print(f"Params: FREQ={FREQ} PS={POS_SIZE} dr={DELTA_RANK} mh={MIN_HOLD} T1={USE_T1}")
print(f"Training end: {config['data'].get('training_end_date')}")

# ── Price Arrays ──
close_prices = ohlcv["close"][etf_codes].ffill().fillna(1.0).values
open_prices = ohlcv["open"][etf_codes].ffill().fillna(1.0).values
high_prices = ohlcv["high"][etf_codes].ffill().fillna(1.0).values
low_prices = ohlcv["low"][etf_codes].ffill().fillna(1.0).values

# ── Cost Model ──
cost_model = load_cost_model(config)
qdii_set = set(FrozenETFPool().qdii_codes)
cost_arr = build_cost_array(cost_model, etf_codes, qdii_set)

# ── Timing + Regime Gate ──
timing_cfg = bt_cfg.get("timing", {})
timing_module = LightTimingModule(
    extreme_threshold=float(timing_cfg.get("extreme_threshold", -0.1)),
    extreme_position=float(timing_cfg.get("extreme_position", 0.1)),
)
ts = timing_module.compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(ts.reindex(all_dates).fillna(1.0).values)

rg_cfg = bt_cfg.get("regime_gate", {})
if rg_cfg.get("enabled", False):
    gate_arr = compute_regime_gate_arr(
        close_df=ohlcv["close"], dates=all_dates, backtest_config=bt_cfg
    )
    timing_arr = timing_arr * gate_arr
    print("Regime Gate: ON")
else:
    print("Regime Gate: OFF")

# ── Factor Index Map ──
name_to_idx = {name: i for i, name in enumerate(factor_names_list)}

# ── Helper: pre-multiply with signs and ICIR weights ────────
def build_combo_factors(factors_3d, combo_factors, signs, icirs):
    """Pre-multiply factor block by signs * ICIR weights.

    This replicates what process_combo() in run_holdout_validation.py does.
    """
    indices = [name_to_idx[f] for f in combo_factors]
    nf = len(indices)
    block = factors_3d[..., indices].copy()

    abs_icirs = [abs(x) for x in icirs]
    total = sum(abs_icirs)
    weights = [a / total for a in abs_icirs] if total > 0 else [1.0/nf] * nf

    for i, (sign, w) in enumerate(zip(signs, weights)):
        multiplier = sign * w * nf
        if abs(multiplier - 1.0) > 1e-6:
            block[:, :, i] *= multiplier

    return block, list(range(nf))

# ── Run ──
print("\n" + "=" * 80)
print("Running VEC backtest with WFO metadata...")
print("=" * 80)

results = {}
for label, spec in STRATEGIES.items():
    combo_str = spec["combo"]
    factors_in = [f.strip() for f in combo_str.split(" + ")]
    nf = len(factors_in)

    print(f"\n── {label} ({nf}F) ──")
    print(f"   {combo_str}")
    print(f"   signs: {spec['signs']}")
    print(f"   icirs: {spec['icirs']}")

    missing = [f for f in factors_in if f not in name_to_idx]
    if missing:
        print(f"   SKIP: missing {missing}")
        continue

    fac_block, idx_list = build_combo_factors(
        factors_3d, factors_in, spec["signs"], spec["icirs"]
    )

    try:
        equity, total_ret, win_rate, pf, n_trades, round_diag, risk = run_vec_backtest(
            fac_block, close_prices, open_prices, high_prices, low_prices,
            timing_arr, idx_list,
            freq=FREQ, pos_size=POS_SIZE, initial_capital=INIT_CAP,
            commission_rate=COMMISSION, lookback=LOOKBACK,
            cost_arr=cost_arr,
            trailing_stop_pct=0.0, stop_on_rebalance_only=True,
            use_t1_open=USE_T1,
            delta_rank=DELTA_RANK, min_hold_days=MIN_HOLD,
        )
        results[label] = {
            "equity": equity, "total_return": total_ret,
            "n_trades": n_trades, "win_rate": win_rate,
            "risk": risk, "combo_str": combo_str,
        }
        print(f"   Full period: Return={total_ret:+.2%}  Trades={n_trades}  WinRate={win_rate:.1%}")
        if risk:
            print(f"   Sharpe={risk.get('sharpe_ratio',0):.2f}  MDD={risk.get('max_drawdown',0):.2%}")

    except Exception as e:
        print(f"   ERROR: {e}")
        import traceback; traceback.print_exc()

# ── Holdout 2026-03-01 onwards ──
print("\n" + "=" * 80)
print(f"HOLDOUT: 2026-03-01 to {str(all_dates[-1])[:10]}")
print("=" * 80)

for label, r in results.items():
    eq = r["equity"]
    dates_series = pd.Series(all_dates)
    ho_mask = dates_series >= "2026-03-01"
    ho_idx_list = dates_series[ho_mask].index

    if len(ho_idx_list) < 2:
        print(f"\n{label}: no holdout data")
        continue

    start_i = ho_idx_list[0]
    ho_eq = eq[start_i:]
    ho_dates_arr = all_dates[start_i:]
    ho_ret = ho_eq[-1] / ho_eq[0] - 1

    # Sharpe
    daily = np.diff(ho_eq) / ho_eq[:-1]
    daily = daily[np.isfinite(daily)]
    ho_sharpe = np.mean(daily) / max(np.std(daily), 1e-12) * np.sqrt(252) if len(daily) > 1 else 0

    # MDD
    peak = np.maximum.accumulate(ho_eq)
    dd = (ho_eq - peak) / np.where(peak == 0, np.nan, peak)
    dd = dd[np.isfinite(dd)]
    ho_mdd = float(abs(np.min(dd))) if len(dd) > 0 else 0

    # Monthly returns
    monthly = {}
    for i in range(1, len(ho_eq)):
        m = str(ho_dates_arr[i])[:7]
        if m not in monthly:
            monthly[m] = {"s": ho_eq[i-1]}
        monthly[m]["e"] = ho_eq[i]

    print(f"\n── {label} ({r['combo_str'][:80]}...) ──")
    print(f"   {str(ho_dates_arr[0])[:10]} to {str(ho_dates_arr[-1])[:10]} ({len(ho_eq)} days)")
    print(f"   Holdout Return: {ho_ret:+.2%}")
    print(f"   Holdout Sharpe: {ho_sharpe:.2f}")
    print(f"   Holdout MaxDD:  {ho_mdd:.2%}")
    print(f"   Equity: {ho_eq[0]:.4f} -> {ho_eq[-1]:.4f}")
    print(f"   Monthly breakdown:")
    for m, v in sorted(monthly.items()):
        mret = v["e"] / v["s"] - 1
        bar = "█" * max(1, int(abs(mret) * 80))
        sign = "+" if mret >= 0 else " "
        print(f"     {m}: {sign}{mret:.2%}  {bar}")

# ── Comparison summary ──
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
for label, r in results.items():
    eq = r["equity"]
    dates_series = pd.Series(all_dates)
    ho_mask = dates_series >= "2026-03-01"
    ho_idx_list = dates_series[ho_mask].index
    if len(ho_idx_list) >= 2:
        start_i = ho_idx_list[0]
        ho_eq = eq[start_i:]
        ho_ret = ho_eq[-1] / ho_eq[0] - 1
        print(f"  {label}")
        print(f"    Full: {r['total_return']:+.2%}  |  HO (Mar-Jun): {ho_ret:+.2%}  |  Trades: {r['n_trades']}")

print("\nDone.")
