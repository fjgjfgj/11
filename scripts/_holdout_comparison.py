#!/usr/bin/env python3
"""Holdout comparison: pipeline candidates + author's v8.0 strategies.

Runs VEC backtest on all candidates with holdout from 2026-01-01 to 2026-06-25.
Input: pipeline WFO output + author's sealed v8.0 strategies.
"""

import sys, os, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import warnings
from joblib import Parallel, delayed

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

# ── Author's v8.0 sealed strategies ──
AUTHOR_STRATEGIES = {
    "v8.0_composite_1": {
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D",
        "signs": [+1, +1, -1, +1, -1],
        "icirs": [0.408, 17.911, -4.912, 4.760, -2.578],
    },
    "v8.0_core_4f": {
        "combo": "MARGIN_CHG_10D + PRICE_POSITION_120D + SHARE_CHG_20D + SLOPE_20D",
        "signs": [-1, +1, -1, +1],
        "icirs": [-5.781, 4.760, -1.058, 2.451],
    },
}


def load_pipeline_combos(pipeline_wfo_dir, top_n=30):
    """Load top combos from pipeline WFO output."""
    wfo_files = list(Path(pipeline_wfo_dir).glob("wfo_combos_converted.parquet"))
    if not wfo_files:
        # Try run_* dirs
        run_dirs = sorted(Path("results").glob("run_*"))
        if run_dirs:
            wfo_files = list(run_dirs[-1].glob("wfo_combos_converted.parquet"))
    if not wfo_files:
        print("WARNING: no WFO combos found, using only author strategies")
        return {}

    df = pd.read_parquet(wfo_files[0])
    # Sort by execution_score if available
    sort_col = "execution_score" if "execution_score" in df.columns else "mean_oos_ic"
    if sort_col not in df.columns:
        sort_col = "stability_score"
    df = df.sort_values(sort_col, ascending=False)
    top = df.head(top_n)

    strategies = {}
    for i, (_, row) in enumerate(top.iterrows()):
        name = f"pipeline_{i+1:02d}"
        combo_str = row["combo"]
        # Parse signs and icirs
        signs_str = row.get("factor_signs", "")
        icirs_str = row.get("factor_icirs", "")
        factors = [f.strip() for f in combo_str.split(" + ")]
        nf = len(factors)

        if signs_str and pd.notna(signs_str):
            signs = [int(s) for s in str(signs_str).split(",")]
        else:
            signs = [1] * nf

        if icirs_str and pd.notna(icirs_str):
            icirs = [float(s) for s in str(icirs_str).split(",")]
        else:
            icirs = [1.0] * nf

        strategies[name] = {"combo": combo_str, "signs": signs, "icirs": icirs}

    print(f"Loaded {len(strategies)} pipeline combos from {wfo_files[0]}")
    return strategies


def build_factors(factors_3d, name_to_idx, combo_factors, signs, icirs):
    """Pre-multiply factor block with signs and ICIR weights."""
    indices = [name_to_idx[f] for f in combo_factors]
    nf = len(indices)
    block = factors_3d[..., indices].copy()
    abs_icirs = [abs(x) for x in icirs]
    total = sum(abs_icirs)
    weights = [a / total for a in abs_icirs] if total > 0 else [1.0 / nf] * nf
    for i, (sign, w) in enumerate(zip(signs, weights)):
        multiplier = sign * w * nf
        if abs(multiplier - 1.0) > 1e-6:
            block[:, :, i] *= multiplier
    return block, list(range(nf))


def run_one(label, spec, factors_3d, name_to_idx, close, open_, high, low,
            timing_arr, freq, pos_size, init_cap, comm, lookback, cost_arr,
            use_t1, delta_rank, min_hold):
    """Run VEC backtest for one strategy."""
    combo_str = spec["combo"]
    factors_in = [f.strip() for f in combo_str.split(" + ")]

    missing = [f for f in factors_in if f not in name_to_idx]
    if missing:
        print(f"  SKIP {label}: missing {missing}")
        return None

    fac_block, idx_list = build_factors(
        factors_3d, name_to_idx, factors_in, spec["signs"], spec["icirs"]
    )

    try:
        equity, total_ret, wr, pf, nt, rd, risk = run_vec_backtest(
            fac_block, close, open_, high, low,
            timing_arr, idx_list,
            freq=freq, pos_size=pos_size, initial_capital=init_cap,
            commission_rate=comm, lookback=lookback,
            cost_arr=cost_arr,
            trailing_stop_pct=0.0, stop_on_rebalance_only=True,
            use_t1_open=use_t1,
            delta_rank=delta_rank, min_hold_days=min_hold,
        )
        return {
            "label": label,
            "combo": combo_str,
            "nf": len(factors_in),
            "equity": equity,
            "total_return": total_ret,
            "sharpe": risk.get("sharpe_ratio", 0) if risk else 0,
            "mdd": risk.get("max_drawdown", 0) if risk else 0,
            "n_trades": nt,
            "win_rate": wr,
        }
    except Exception as e:
        print(f"  ERROR {label}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/combo_wfo_config_jan2026_holdout.yaml")
    parser.add_argument("--pipeline-wfo", default=None,
                        help="Pipeline WFO dir (auto-detect latest if not given)")
    parser.add_argument("--top-n", type=int, default=30,
                        help="Number of pipeline combos to include")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--holdout-start", default="2026-01-01")
    args = parser.parse_args()

    # ── Config ──
    config_path = ROOT / args.config
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # ── Load Data ──
    print("Loading data...")
    loader = DataLoader(
        data_dir=config["data"].get("data_dir"),
        cache_dir=config["data"].get("cache_dir"),
    )
    ohlcv = loader.load_ohlcv(
        etf_codes=config["data"]["symbols"],
        start_date=config["data"]["start_date"],
        end_date=config["data"]["end_date"],
    )

    print("Computing factors...")
    factor_cache = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
    cached = factor_cache.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)

    factor_names = cached["factor_names"]
    all_dates = cached["dates"]
    etf_codes = cached["etf_codes"]
    factors_3d = cached["factors_3d"]

    T = len(all_dates)
    print(f"Data: {all_dates[0]} to {all_dates[-1]} ({T} days)")
    print(f"Holdout from: {args.holdout_start}")
    ho_mask = pd.Series(all_dates) >= args.holdout_start
    ho_days = ho_mask.sum()
    print(f"Holdout days: {ho_days}")

    # ── Backtest Params ──
    bt_cfg = config["backtest"]
    FREQ = int(bt_cfg.get("freq", 5))
    POS_SIZE = int(bt_cfg.get("pos_size", 2))
    COMM = float(bt_cfg.get("commission_rate", 0.0002))
    INIT_CAP = float(bt_cfg.get("initial_capital", 1_000_000))
    LOOKBACK = int(bt_cfg.get("lookback_window", 252))
    DELTA_RANK = float(bt_cfg.get("hysteresis", {}).get("delta_rank", 0.10))
    MIN_HOLD = int(bt_cfg.get("hysteresis", {}).get("min_hold_days", 9))
    USE_T1 = bt_cfg.get("execution_model", "T1_OPEN") == "T1_OPEN"

    # ── Price Arrays ──
    close = ohlcv["close"][etf_codes].ffill().fillna(1.0).values
    open_ = ohlcv["open"][etf_codes].ffill().fillna(1.0).values
    high = ohlcv["high"][etf_codes].ffill().fillna(1.0).values
    low = ohlcv["low"][etf_codes].ffill().fillna(1.0).values

    # ── Cost ──
    cost_model = load_cost_model(config)
    qdii_set = set(FrozenETFPool().qdii_codes)
    cost_arr = build_cost_array(cost_model, etf_codes, qdii_set)

    # ── Timing + Regime ──
    timing_cfg = bt_cfg.get("timing", {})
    timing_mod = LightTimingModule(
        extreme_threshold=float(timing_cfg.get("extreme_threshold", -0.1)),
        extreme_position=float(timing_cfg.get("extreme_position", 0.1)),
    )
    ts = timing_mod.compute_position_ratios(ohlcv["close"])
    timing_arr = shift_timing_signal(ts.reindex(all_dates).fillna(1.0).values)

    rg_cfg = bt_cfg.get("regime_gate", {})
    if rg_cfg.get("enabled", False):
        gate_arr = compute_regime_gate_arr(
            close_df=ohlcv["close"], dates=all_dates, backtest_config=bt_cfg
        )
        timing_arr = timing_arr * gate_arr

    # ── Prepare strategies ──
    name_to_idx = {name: i for i, name in enumerate(factor_names)}
    strategies = {}

    # Author's strategies
    for k, v in AUTHOR_STRATEGIES.items():
        strategies[k] = v

    # Pipeline combos
    if args.pipeline_wfo:
        pipeline_dir = args.pipeline_wfo
    else:
        run_dirs = sorted(Path("results").glob("run_20260627*"))
        if run_dirs:
            pipeline_dir = str(run_dirs[-1])
        else:
            pipeline_dir = None

    if pipeline_dir:
        pipeline_strats = load_pipeline_combos(pipeline_dir, top_n=args.top_n)
        # Avoid duplicates
        existing_combos = {s["combo"] for s in strategies.values()}
        for k, v in pipeline_strats.items():
            if v["combo"] not in existing_combos:
                strategies[k] = v
                existing_combos.add(v["combo"])

    print(f"\nTotal strategies to test: {len(strategies)}")
    author_count = len(AUTHOR_STRATEGIES)
    pipeline_count = len(strategies) - author_count
    print(f"  Author (v8.0): {author_count}")
    print(f"  Pipeline: {pipeline_count}")

    # ── Run VEC ──
    print(f"\nRunning VEC with n_jobs={args.n_jobs}...")
    all_labels = list(strategies.keys())

    # Sequential for clarity, parallel if many
    if len(strategies) <= 10:
        results_list = []
        for label in all_labels:
            r = run_one(label, strategies[label], factors_3d, name_to_idx,
                        close, open_, high, low, timing_arr,
                        FREQ, POS_SIZE, INIT_CAP, COMM, LOOKBACK, cost_arr,
                        USE_T1, DELTA_RANK, MIN_HOLD)
            if r:
                results_list.append(r)
                print(f"  {label}: full={r['total_return']:+.2%}")
    else:
        results_list = Parallel(n_jobs=args.n_jobs, verbose=3, batch_size=4)(
            delayed(run_one)(label, strategies[label], factors_3d, name_to_idx,
                             close, open_, high, low, timing_arr,
                             FREQ, POS_SIZE, INIT_CAP, COMM, LOOKBACK, cost_arr,
                             USE_T1, DELTA_RANK, MIN_HOLD)
            for label in all_labels
        )
        results_list = [r for r in results_list if r is not None]

    if not results_list:
        print("No results!")
        return

    # ── Extract holdout ──
    ho_start_idx = pd.Series(all_dates)[pd.Series(all_dates) >= args.holdout_start].index[0]
    ho_end_idx = len(all_dates)
    ho_n_days = ho_end_idx - ho_start_idx

    for r in results_list:
        ho_eq = r["equity"][ho_start_idx:]
        r["ho_return"] = ho_eq[-1] / ho_eq[0] - 1 if ho_eq[0] > 0 else 0
        # HO Sharpe
        ho_daily = np.diff(ho_eq) / ho_eq[:-1]
        ho_daily = ho_daily[np.isfinite(ho_daily)]
        r["ho_sharpe"] = np.mean(ho_daily) / max(np.std(ho_daily), 1e-12) * np.sqrt(252) if len(ho_daily) > 1 else 0
        # HO MDD
        peak = np.maximum.accumulate(ho_eq)
        dd = (ho_eq - peak) / np.where(peak == 0, np.nan, peak)
        dd = dd[np.isfinite(dd)]
        r["ho_mdd"] = float(abs(np.min(dd))) if len(dd) > 0 else 0

    # ── Sort by holdout return ──
    results_list.sort(key=lambda x: x["ho_return"], reverse=True)

    # ── Print Report ──
    print("\n" + "=" * 120)
    print(f"HOLDOUT PERFORMANCE: {args.holdout_start} to {str(all_dates[-1])[:10]} ({ho_n_days} days)")
    print("=" * 120)
    print(f"{'Rank':<5} {'Strategy':<30} {'#F':<3} {'Full Ret':>10} {'HO Ret':>10} {'HO Sharpe':>10} {'HO MDD':>10} {'Trades':>8} {'Combo (first 50 chars)'}")
    print("-" * 120)

    for i, r in enumerate(results_list):
        marker = " ◀ AUTHOR" if r["label"] in AUTHOR_STRATEGIES else ""
        combo_short = r["combo"][:50]
        print(f"{i+1:<5} {r['label']:<30} {r['nf']:<3} {r['total_return']:>10.2%} {r['ho_return']:>10.2%} {r['ho_sharpe']:>10.2f} {r['ho_mdd']:>10.2%} {r['n_trades']:>8} {combo_short}{marker}")

    # ── Monthly breakdown for top strategies ──
    print("\n" + "=" * 120)
    print("MONTHLY BREAKDOWN (Top strategies)")
    print("=" * 120)

    top_n_show = min(8, len(results_list))
    ho_dates = all_dates[ho_start_idx:]

    for i in range(top_n_show):
        r = results_list[i]
        ho_eq = r["equity"][ho_start_idx:]
        monthly = {}
        for j in range(1, len(ho_eq)):
            m = str(ho_dates[j])[:7]
            if m not in monthly:
                monthly[m] = {"s": ho_eq[j-1]}
            monthly[m]["e"] = ho_eq[j]

        print(f"\n── #{i+1} {r['label']} ({r['combo'][:60]}...) ──")
        line = ""
        for m in sorted(monthly.keys()):
            mret = monthly[m]["e"] / monthly[m]["s"] - 1
            line += f"  {m}: {mret:+.2%}"
        print(line)

    print("\nDone.")


if __name__ == "__main__":
    main()
