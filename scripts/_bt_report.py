#!/usr/bin/env python3
"""BT综合报告: 15策略 + 作者v8.0， Holdout 2026-01 to 2026-06."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import warnings

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

BT_PARQUET = ROOT / "results/bt_backtest_top15_20260627_190558/bt_results.parquet"
OUTDIR = ROOT / "results/bt_report_20260627"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── Load BT results ──
bt = pd.read_parquet(BT_PARQUET)
bt = bt.sort_values("bt_holdout_return", ascending=False)

# ── Run VEC for equity curves (to get monthly breakdowns) ──
from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model, build_cost_array
from etf_strategy.core.frozen_params import FrozenETFPool
from batch_vec_backtest import run_vec_backtest

with open(ROOT / "configs/combo_wfo_config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"

loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)

fn = cached["factor_names"]; all_dates = cached["dates"]; ec = cached["etf_codes"]; f3d = cached["factors_3d"]
name_to_idx = {n: i for i, n in enumerate(fn)}

bt_cfg = config["backtest"]
FREQ, PS = int(bt_cfg.get("freq",5)), int(bt_cfg.get("pos_size",2))
COMM, CAP = float(bt_cfg.get("commission_rate",0.0002)), float(bt_cfg.get("initial_capital",1e6))
LKB = int(bt_cfg.get("lookback_window",252))
DR = float(bt_cfg.get("hysteresis",{}).get("delta_rank",0.10))
MH = int(bt_cfg.get("hysteresis",{}).get("min_hold_days",9))
T1 = bt_cfg.get("execution_model","T1_OPEN") == "T1_OPEN"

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

# WFO metadata lookup from pipeline
def get_metadata(combo_str):
    """Get factor_signs and factor_icirs from pipeline output or use defaults."""
    # Try pipeline WFO
    wfo_path = ROOT / "results/run_20260627_111250/wfo_combos_converted.parquet"
    if wfo_path.exists():
        wfo = pd.read_parquet(wfo_path)
        row = wfo[wfo["combo"] == combo_str]
        if len(row) > 0:
            ss = row.iloc[0].get("factor_signs", "")
            si = row.iloc[0].get("factor_icirs", "")
            return ss, si
    # Author strategies - hardcoded
    if "ADX_14D" in combo_str and "MARGIN_BUY_RATIO" in combo_str and "SHARE_CHG_5D" in combo_str:
        return "+1,+1,-1,+1,-1", "0.408,17.911,-4.912,4.760,-2.578"
    if "MARGIN_CHG_10D" in combo_str and "SLOPE_20D" in combo_str and "SHARE_CHG_20D" in combo_str and "PRICE_POSITION_120D" in combo_str:
        return "-1,+1,-1,+1", "-5.781,4.760,-1.058,2.451"
    return "", ""

def compute_monthly(equity, dates, start_dt="2026-01-01"):
    """Compute monthly returns from equity curve."""
    mask = pd.Series(dates) >= start_dt
    idx = pd.Series(dates)[mask].index
    if len(idx) < 2:
        return {}, 0, 0, 0
    ho_start = idx[0]
    ho_eq = equity[ho_start:]
    ho_dates = dates[ho_start:]

    ho_ret = ho_eq[-1] / ho_eq[0] - 1
    ho_daily = np.diff(ho_eq) / ho_eq[:-1]
    ho_daily = ho_daily[np.isfinite(ho_daily)]
    ho_sh = np.mean(ho_daily)/max(np.std(ho_daily),1e-12)*np.sqrt(252) if len(ho_daily)>1 else 0
    peak = np.maximum.accumulate(ho_eq)
    dd = (ho_eq-peak)/np.where(peak==0,np.nan,peak)
    ho_mdd = float(abs(np.nanmin(dd[np.isfinite(dd)]))) if len(dd)>0 else 0

    monthly = {}
    for i in range(1, len(ho_eq)):
        m = str(ho_dates[i])[:7]
        if m not in monthly:
            monthly[m] = {"s": ho_eq[i-1]}
        monthly[m]["e"] = ho_eq[i]
    return monthly, ho_ret, ho_sh, ho_mdd

# ── Process each strategy ──
print(f"Processing {len(bt)} strategies...")
results = []
for i, (_, row) in enumerate(bt.iterrows()):
    combo_str = row["combo"]
    factors_in = [f.strip() for f in combo_str.split(" + ")]
    nf = len(factors_in)

    # Get WFO metadata
    ss, si = get_metadata(combo_str)
    if ss and pd.notna(ss):
        signs = [int(s) for s in str(ss).split(",")]
    else:
        signs = [1]*nf
    if si and pd.notna(si):
        icirs = [float(s) for s in str(si).split(",")]
    else:
        icirs = [1.0]*nf

    missing = [f for f in factors_in if f not in name_to_idx]
    if missing:
        print(f"  SKIP {combo_str[:50]}: missing {missing}")
        continue

    indices = [name_to_idx[f] for f in factors_in]
    block = f3d[..., indices].copy()

    abs_icirs = [abs(x) for x in icirs]
    total = sum(abs_icirs)
    weights = [a/total for a in abs_icirs] if total > 0 else [1.0/nf]*nf
    for j, (s, w) in enumerate(zip(signs, weights)):
        mult = s * w * nf
        if abs(mult - 1.0) > 1e-6:
            block[:,:,j] *= mult

    try:
        eq, full_ret, wr, pf, nt_vec, rd, risk_vec = run_vec_backtest(
            block, close, open_, high, low, timing_arr, list(range(nf)),
            freq=FREQ, pos_size=PS, initial_capital=CAP, commission_rate=COMM,
            lookback=LKB, cost_arr=cost_arr, trailing_stop_pct=0.0,
            stop_on_rebalance_only=True, use_t1_open=T1, delta_rank=DR, min_hold_days=MH)

        monthly, ho_ret_vec, ho_sh_vec, ho_mdd_vec = compute_monthly(eq, all_dates, "2026-01-01")

        # Mark author strategies
        is_author = False
        name_tag = ""
        if "ADX_14D" in combo_str and "MARGIN_BUY_RATIO" in combo_str and "PRICE_POSITION_120D" in combo_str and "SHARE_CHG_5D" in combo_str:
            is_author = True; name_tag = " [v8.0 composite_1]"
        if "MARGIN_CHG_10D" in combo_str and "SLOPE_20D" in combo_str and "SHARE_CHG_20D" in combo_str and "PRICE_POSITION_120D" in combo_str and "ADX" not in combo_str:
            is_author = True; name_tag = " [v8.0 core_4f]"

        results.append({
            "combo": combo_str, "nf": nf, "is_author": is_author, "name_tag": name_tag,
            "bt_return": row["bt_return"], "bt_train": row["bt_train_return"],
            "bt_ho": row["bt_holdout_return"], "bt_sharpe": row["bt_sharpe_ratio"],
            "bt_mdd": row["bt_max_drawdown"], "bt_trades": int(row["bt_total_trades"]),
            "bt_winrate": row["bt_win_rate"], "bt_profit_factor": row["bt_profit_factor"],
            "ho_ret": ho_ret_vec, "ho_sh": ho_sh_vec, "ho_mdd": ho_mdd_vec,
            "monthly": monthly,
        })
        print(f"  [{i+1}/{len(bt)}] {combo_str[:55]}... HO={ho_ret_vec:+.2%}")
    except Exception as e:
        print(f"  ERROR [{i+1}/{len(bt)}] {combo_str[:50]}: {e}")

# Sort by BT holdout
results.sort(key=lambda x: x["bt_ho"], reverse=True)

# ── Generate Markdown Report ──
report = OUTDIR / "BT_COMPREHENSIVE_REPORT.md"
with open(report, "w", encoding="utf-8") as f:
    f.write("# BT Ground Truth Comprehensive Report\n\n")
    f.write(f"**Generated**: 2026-06-27\n\n")
    f.write("**Config**: training=2020-01-02 to 2025-12-31, holdout=2026-01-01 to 2026-06-25\n\n")
    f.write("**Params**: FREQ=5, POS_SIZE=2, Hysteresis(dr=0.10,mh=9), Regime Gate ON, T+1, Commission=20bp(A)/50bp(QDII)\n\n")
    f.write(f"**Strategies tested**: {len(results)} (13 pipeline + 2 author v8.0)\n\n")

    # Main ranking table
    f.write("## 1. Overall Ranking (sorted by BT Holdout Return Jan-Jun 2026)\n\n")
    f.write("| Rank | Strategy | #F | BT Full | BT Train | **BT Holdout** | BT Sharpe | BT MDD | Trades | Win% |\\n")
    f.write("|:----:|----------|:--:|-------:|--------:|:----------:|:--------:|:-----:|:-----:|:---:|\\n")

    for i, r in enumerate(results):
        author_mark = " **(v8.0)**" if r["is_author"] else ""
        short = r["combo"][:70]
        f.write(f"| {i+1} | {short}{author_mark} | {r['nf']} | {r['bt_return']:+.1%} | {r['bt_train']:+.1%} | **{r['bt_ho']:+.1%}** | {r['bt_sharpe']:.2f} | {r['bt_mdd']:.1%} | {r['bt_trades']} | {r['bt_winrate']:.0%} |\\n")

    # Monthly breakdown (VEC-based)
    f.write("\n## 2. Monthly Breakdown (Jan-Jun 2026, VEC engine)\n\n")
    months = sorted(set().union(*[set(r["monthly"].keys()) for r in results if r["monthly"]]))
    if months:
        f.write("| Strategy | " + " | ".join(months) + " | **Total** | **Sharpe** | **MDD** |\\n")
        f.write("|" + "----------|" * (len(months)+4) + "\\n")
        for r in results[:15]:
            if r["monthly"]:
                mrets = []
                for m in months:
                    if m in r["monthly"]:
                        mrets.append(f"{r['monthly'][m]['e']/r['monthly'][m]['s']-1:+.2%}")
                    else:
                        mrets.append("-")
                tag = r["name_tag"]
                short = r["combo"][:40]
                f.write(f"| {short}{tag} | " + " | ".join(mrets) + f" | **{r['ho_ret']:+.2%}** | {r['ho_sh']:.2f} | {r['ho_mdd']:.1%} |\\n")

    # Top 5 detailed monthly
    f.write("\n## 3. Top 5 Strategies — Detailed Monthly Breakdown\n\n")
    for i, r in enumerate(results[:5]):
        author_mark = r["name_tag"]
        f.write(f"### #{i+1}: {r['combo']}{author_mark} ({r['nf']}F)\\n\\n")
        f.write(f"- BT Full: {r['bt_return']:+.1%}, BT Holdout: **{r['bt_ho']:+.1%}**, BT Sharpe: {r['bt_sharpe']:.2f}, BT MDD: {r['bt_mdd']:.1%}\\n")
        f.write(f"- Trades: {r['bt_trades']}, WinRate: {r['bt_winrate']:.0%}, ProfitFactor: {r['bt_profit_factor']:.2f}\\n")
        if r["monthly"]:
            f.write("\\n| Month | Return | Cumulative |\\n")
            f.write("|-------|--------|------------|\\n")
            cum = 1.0
            for m in sorted(r["monthly"].keys()):
                mret = r["monthly"][m]["e"]/r["monthly"][m]["s"] - 1
                cum *= 1+mret
                bar = "#" * max(1, int(abs(mret)*50))
                f.write(f"| {m} | {mret:+.2%} | {cum-1:+.2%} |\\n")
        f.write("\\n")

    # Turnover summary
    f.write("## 4. Turnover Summary\n\n")
    f.write("| Strategy | BT Trades | Turnover/yr | WinRate | AvgHoldDays |\\n")
    f.write("|----------|:--------:|:---------:|:------:|:----------:|\\n")
    for r in results[:10]:
        short = r["combo"][:45]
        # Rough turnover: trades over ~6.5 years
        turnover_annual = r["bt_trades"] / 6.5
        avg_hold = 252 / max(turnover_annual, 0.1)
        tag = r["name_tag"]
        f.write(f"| {short}{tag} | {r['bt_trades']} | {turnover_annual:.1f}x | {r['bt_winrate']:.0%} | {avg_hold:.0f}d |\\n")

    f.write("\n---\n\n")
    f.write("*BT = Backtrader event-driven backtest with integer lots. VEC monthly data uses float shares (~1-2pp optimistic bias).*\\n")
    f.write("*Generated by scripts/_bt_report.py*\\n")

# Also save CSV
csv_path = OUTDIR / "bt_ranking.csv"
rows = []
for i, r in enumerate(results):
    rows.append({
        "Rank": i+1, "Combo": r["combo"], "NumFactors": r["nf"],
        "BT_Full_Return": r["bt_return"], "BT_Train_Return": r["bt_train"],
        "BT_Holdout_Return": r["bt_ho"], "BT_Sharpe": r["bt_sharpe"],
        "BT_MaxDD": r["bt_mdd"], "BT_Trades": r["bt_trades"],
        "BT_WinRate": r["bt_winrate"], "BT_ProfitFactor": r["bt_profit_factor"],
        "VEC_HO_Return": r["ho_ret"], "VEC_HO_Sharpe": r["ho_sh"],
        "Is_Author_v8": r["is_author"],
    })
pd.DataFrame(rows).to_csv(csv_path, index=False)

print(f"\nReport saved to: {report}")
print(f"CSV saved to: {csv_path}")

# Print summary to console
print("\n" + "=" * 95)
print("BT RANKING: Holdout Jan-Jun 2026 (Ground Truth, Integer Lots)")
print("=" * 95)
for i, r in enumerate(results):
    tag = r["name_tag"]
    print(f'{i+1:2d}. {r["combo"][:60]}{tag}')
    print(f'    BT_HO={r["bt_ho"]:+.1%}  BT_Sharpe={r["bt_sharpe"]:.2f}  BT_MDD={r["bt_mdd"]:.1%}  BT_Trades={r["bt_trades"]}  WinRate={r["bt_winrate"]:.0%}  VEC_HO={r["ho_ret"]:+.2%}')
    if r["monthly"]:
        ms = " | ".join([f'{m}: {r["monthly"][m]["e"]/r["monthly"][m]["s"]-1:+.2%}' for m in sorted(r["monthly"].keys())])
        print(f'    Monthly: {ms}')
    print()
