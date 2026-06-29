"""Test impact of POS_SIZE, pool_diversity, and trailing_stop on 3-month performance"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, yaml
from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array
from etf_strategy.core.frozen_params import FrozenETFPool
from batch_vec_backtest import run_vec_backtest

with open(ROOT / "configs/combo_wfo_config.yaml") as f:
    CONFIG = yaml.safe_load(f)
DATA_CFG = CONFIG["data"]; BT_CFG = CONFIG["backtest"]
FREQ = BT_CFG["freq"]
START, END = "2026-03-01", "2026-06-25"

# Our best strategy from 3-month holdout (Rank 1 by stable: BREAKOUT + GK_VOL + MARGIN_CHG + MAX_DD)
COMBO = "BREAKOUT_20D + GK_VOL_RATIO_20D + MARGIN_CHG_10D + MAX_DD_60D"

print(f"Testing: {COMBO}")
print(f"Period: {START} → {END}")
print("=" * 70)

# Load data once
loader = DataLoader(data_dir=DATA_CFG.get("data_dir"), cache_dir=DATA_CFG.get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=DATA_CFG["symbols"], start_date="2019-01-01", end_date=END)
codes = DATA_CFG["symbols"]

cache = FactorCache(cache_dir=ROOT / ".cache" / "factor_cache_sim")
result = cache.get_or_compute(ohlcv=ohlcv, config=CONFIG, data_dir=Path(DATA_CFG.get("data_dir", "raw/ETF/daily")), loader=loader)
factor_stack = result["factors_3d"]; factor_names = result["factor_names"]; dates = result["dates"]
fmap = {n: i for i, n in enumerate(factor_names)}

timing_raw = LightTimingModule().compute_position_ratios(ohlcv["close"])
timing_arr = shift_timing_signal(timing_raw)
vol_arr = compute_regime_gate_arr(close_df=ohlcv["close"], dates=dates, backtest_config=BT_CFG)
cost_model = load_cost_model(BT_CFG)
cost_arr = build_cost_array(cost_model, codes, set(FrozenETFPool().qdii_codes))

close = ohlcv["close"].ffill().fillna(1.0).values
open_p = ohlcv["open"].ffill().fillna(1.0).values
high_p = ohlcv["high"].ffill().fillna(1.0).values
low_p = ohlcv["low"].ffill().fillna(1.0).values

factors_in = [f.strip() for f in COMBO.split(" + ")]
idxs = [fmap[f] for f in factors_in]
fs = factor_stack[..., idxs].copy()
timing = np.minimum(timing_arr, vol_arr)

sim_start = 0
for i, d in enumerate(dates):
    if d >= pd.Timestamp(START):
        sim_start = i; break

def run_one(pos_size, label, **extra):
    equity, total_ret, wr, pf, nt, rd, risk = run_vec_backtest(
        fs, close, open_p, high_p, low_p, timing, list(range(len(idxs))),
        freq=FREQ, pos_size=pos_size,
        initial_capital=1_000_000, commission_rate=BT_CFG["commission_rate"],
        lookback=BT_CFG["lookback_window"], cost_arr=cost_arr,
        trailing_stop_pct=extra.get("trailing_stop", 0.0),
        stop_on_rebalance_only=True, use_t1_open=True,
        delta_rank=BT_CFG.get("hysteresis",{}).get("delta_rank",0.0),
        min_hold_days=BT_CFG.get("hysteresis",{}).get("min_hold_days",0),
    )
    sim_eq = equity[sim_start:]
    sim_ret = (sim_eq[-1] - sim_eq[0]) / sim_eq[0]
    rm = np.maximum.accumulate(sim_eq)
    sim_mdd = float(abs(np.nanmin((sim_eq - rm) / np.where(rm==0, np.nan, rm))))
    rets = np.diff(sim_eq) / sim_eq[:-1]; rets = rets[np.isfinite(rets)]
    sim_sharpe = float(np.mean(rets)/np.std(rets,ddof=1)*np.sqrt(252)) if len(rets)>1 and np.std(rets,ddof=1)>1e-12 else 0
    sim_calmar = sim_ret/sim_mdd if sim_mdd>1e-12 else 0
    print(f"  {label:<25}: {sim_ret*100:+6.2f}%  MDD={sim_mdd*100:.2f}%  Calmar={sim_calmar:.2f}  trades={nt}")
    return sim_ret, sim_mdd, nt

# Run all variants
print(f"\n{'Setting':<25}  {'Return':>7}  {'MDD':>6}  {'Calmar':>6}  {'Trades':>6}")
print("-" * 55)

# Baseline: POS_SIZE=2 (production)
run_one(2, "POS=2 (当前)")

# POS_SIZE variants
run_one(3, "POS=3")
run_one(4, "POS=4")
run_one(5, "POS=5")

# With trailing stop
run_one(2, "POS=2 + stop 5%", trailing_stop=0.05)
run_one(3, "POS=3 + stop 5%", trailing_stop=0.05)
run_one(4, "POS=4 + stop 5%", trailing_stop=0.05)

print(f"\n✅ Done")
