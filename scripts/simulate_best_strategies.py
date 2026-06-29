#!/usr/bin/env python3
"""
最优策略近期模拟：2026-03-01 → 2026-06-25，不同本金下的收益率

用法:
    uv run python scripts/simulate_best_strategies.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from datetime import datetime

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array

from batch_vec_backtest import run_vec_backtest

# ── Config ────────────────────────────────────────────────────────────────
with open(ROOT / "configs" / "combo_wfo_config.yaml") as f:
    CONFIG = yaml.safe_load(f)

DATA_CFG = CONFIG["data"]
BT_CFG = CONFIG["backtest"]

FREQ = BT_CFG["freq"]
POS_SIZE = BT_CFG["pos_size"]
COMMISSION = BT_CFG["commission_rate"]
LOOKBACK = BT_CFG["lookback_window"]
START_DATE = "2026-03-01"
END_DATE = "2026-06-25"

# Top strategies from our pipeline run
STRATEGIES = [
    (
        "Top1: 5F稳健",
        "AMIHUD_ILLIQUIDITY + BREAKOUT_20D + MAX_DD_60D + PRICE_POSITION_120D + VOL_RATIO_20D",
    ),
    (
        "Top2: 7F资金流",
        "BREAKOUT_20D + MARGIN_BUY_RATIO + MARGIN_CHG_10D + MAX_DD_60D + OBV_SLOPE_10D + PRICE_POSITION_120D + SHARE_CHG_20D",
    ),
    (
        "Top3: 5F份额",
        "BREAKOUT_20D + CORRELATION_TO_MARKET_20D + MAX_DD_60D + PRICE_POSITION_120D + SHARE_CHG_20D",
    ),
]

CAPITALS = [100_000, 500_000, 1_000_000, 5_000_000]


# ── Helpers ───────────────────────────────────────────────────────────────
def _max_dd(equity):
    if len(equity) <= 1:
        return 0.0
    running_max = np.maximum.accumulate(equity)
    denom = np.where(running_max == 0, np.nan, running_max)
    dd = (equity - running_max) / denom
    return float(abs(np.nanmin(dd)))


def _sharpe(equity):
    if len(equity) <= 2:
        return 0.0
    rets = np.diff(equity) / equity[:-1]
    rets = rets[np.isfinite(rets)]
    if len(rets) <= 1:
        return 0.0
    std = np.std(rets, ddof=1)
    if std <= 1e-12:
        return 0.0
    return float(np.mean(rets) / std * np.sqrt(252))


# ── Data Loading ──────────────────────────────────────────────────────────
def load_data():
    loader = DataLoader(data_dir=DATA_CFG.get("data_dir"), cache_dir=DATA_CFG.get("cache_dir"))

    # Load full range (need lookback before START_DATE)
    ohlcv = loader.load_ohlcv(
        etf_codes=DATA_CFG["symbols"],
        start_date="2019-01-01",
        end_date=END_DATE,
    )
    codes = DATA_CFG["symbols"]
    print(f"OHLCV: {len(ohlcv['close'])} dates, {len(codes)} ETFs")

    # Use FactorCache (handles OHLCV + non-OHLCV, caching, cross-section)
    cache = FactorCache(cache_dir=ROOT / ".cache" / "factor_cache")
    data_dir_path = Path(DATA_CFG.get("data_dir", "raw/ETF/daily"))
    result = cache.get_or_compute(
        ohlcv=ohlcv,
        config=CONFIG,
        data_dir=data_dir_path,
        loader=loader,
    )
    factor_stack = result["factors_3d"]  # (T, N, F)
    factor_names = result["factor_names"]
    dates = result["dates"]

    factor_index_map = {name: i for i, name in enumerate(factor_names)}
    print(f"Factors: {len(factor_names)}, shape={factor_stack.shape}")

    # Timing signal
    timing_module = LightTimingModule()
    timing_raw = timing_module.compute_position_ratios(ohlcv["close"])
    timing_arr = shift_timing_signal(timing_raw)

    # Regime gate
    gate_cfg = BT_CFG.get("regime_gate", {})
    try:
        vol_arr = compute_regime_gate_arr(
            close_df=ohlcv["close"], dates=dates, backtest_config=BT_CFG
        )
        print(f"Regime gate: mean={vol_arr.mean():.3f}")
    except Exception as e:
        vol_arr = np.ones(len(dates))
        print(f"Regime gate: DISABLED ({e})")

    # Cost array
    from etf_strategy.core.frozen_params import FrozenETFPool
    cost_model = load_cost_model(BT_CFG)
    qdii_set = set(FrozenETFPool().qdii_codes)
    cost_arr = build_cost_array(cost_model, codes, qdii_set)
    print(f"Cost: {cost_model.mode}, tier={cost_model.tier}")

    # Price matrices (ffill + fillna to handle late-IPO ETFs)
    close = ohlcv["close"].ffill().fillna(1.0).values
    open_p = ohlcv["open"].ffill().fillna(1.0).values
    high_p = ohlcv["high"].ffill().fillna(1.0).values
    low_p = ohlcv["low"].ffill().fillna(1.0).values

    # Find start index within the factor stack
    sim_start_idx = 0
    for i, d in enumerate(dates):
        if d >= pd.Timestamp(START_DATE):
            sim_start_idx = i
            break
    print(f"Sim start: index={sim_start_idx}, date={dates[sim_start_idx]}")

    return {
        "factor_stack": factor_stack,
        "factor_index_map": factor_index_map,
        "close": close, "open": open_p, "high": high_p, "low": low_p,
        "timing_arr": timing_arr,
        "vol_arr": vol_arr,
        "cost_arr": cost_arr,
        "sim_start_idx": sim_start_idx,
        "codes": codes,
        "dates": dates,
        "factor_names": factor_names,
    }


# ── Simulation ────────────────────────────────────────────────────────────
def simulate_one(data, combo_str, capital, label):
    fmap = data["factor_index_map"]
    factors_in_combo = [f.strip() for f in combo_str.split(" + ")]

    missing = [f for f in factors_in_combo if f not in fmap]
    if missing:
        return {"error": f"Missing: {missing}"}

    idxs = [fmap[f] for f in factors_in_combo]
    nf = len(idxs)
    fs = data["factor_stack"][..., idxs].copy()

    timing = np.minimum(data["timing_arr"], data["vol_arr"])

    try:
        equity, total_ret, win_rate, pf, n_trades, rdiag, risk = run_vec_backtest(
            fs, data["close"], data["open"], data["high"], data["low"],
            timing, list(range(nf)),
            freq=FREQ, pos_size=POS_SIZE,
            initial_capital=float(capital),
            commission_rate=COMMISSION,
            lookback=LOOKBACK,
            cost_arr=data["cost_arr"],
            trailing_stop_pct=0.0,
            stop_on_rebalance_only=True,
            use_t1_open=True,
            delta_rank=BT_CFG.get("hysteresis", {}).get("delta_rank", 0.0),
            min_hold_days=BT_CFG.get("hysteresis", {}).get("min_hold_days", 0),
        )

        # Window from START_DATE to end
        s = data["sim_start_idx"]
        sim_equity = equity[s:]
        sim_ret = (sim_equity[-1] - sim_equity[0]) / sim_equity[0] if sim_equity[0] != 0 else 0
        sim_mdd = _max_dd(sim_equity)
        sim_sharpe = _sharpe(sim_equity)
        sim_calmar = sim_ret / sim_mdd if sim_mdd > 1e-12 else 0.0

        return {
            "label": label, "combo": combo_str,
            "capital": capital, "n_factors": nf, "n_trades": int(n_trades),
            "return_pct": round(sim_ret * 100, 2),
            "profit": round(sim_ret * capital, 0),
            "final_value": round(capital * (1 + sim_ret), 0),
            "mdd_pct": round(sim_mdd * 100, 2),
            "sharpe": round(sim_sharpe, 2),
            "calmar": round(sim_calmar, 2),
            "full_return_pct": round(total_ret * 100, 2),
        }
    except Exception as e:
        return {"error": str(e), "label": label, "capital": capital}


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print(f"最优策略模拟: {START_DATE} → {END_DATE}")
    print(f"执行: FREQ={FREQ}, POS={POS_SIZE}, T+1, hysteresis, regime gate")
    print("=" * 72)

    data = load_data()

    results = []
    for label, combo in STRATEGIES:
        for capital in CAPITALS:
            r = simulate_one(data, combo, capital, label)
            results.append(r)
            if "error" in r:
                print(f"  ❌ {label} ¥{capital:,.0f}: {r['error']}")
            else:
                print(
                    f"  {r['label']} ¥{capital:,.0f}: "
                    f"{r['return_pct']:+.2f}% "
                    f"({r['profit']:+,.0f}元) "
                    f"终值¥{r['final_value']:,.0f} "
                    f"MDD {r['mdd_pct']:.2f}% "
                    f"Calmar {r['calmar']:.2f}"
                )

    # Summary table
    print("\n" + "=" * 72)
    print("收益汇总 (%)")
    print("=" * 72)

    valid = [r for r in results if "error" not in r]
    if valid:
        header = f"{'策略':<20}"
        for c in CAPITALS:
            header += f"  ¥{c//10000:>3}万"
        print(header)
        print("-" * len(header))

        for label, _ in STRATEGIES:
            short = label[:20]
            row = f"{short:<20}"
            for c in CAPITALS:
                hits = [r for r in valid if r["label"] == label and r["capital"] == c]
                if hits:
                    row += f"  {hits[0]['return_pct']:>+6.2f}%"
                else:
                    row += "     N/A"
            print(row)

    print(f"\n✅ 完成 {datetime.now().strftime('%H:%M:%S')}")


if __name__ == "__main__":
    main()
