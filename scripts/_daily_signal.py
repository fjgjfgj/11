#!/usr/bin/env python3
"""每日交易信号: 收益策略 + 稳健策略, 各1000元, A股专用."""

import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
from datetime import datetime, timedelta

ROOT = Path(__file__).parent.parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.frozen_params import FrozenETFPool

# ── ETF中文名 ──
ETF_CN = {
    "159801":"芯片ETF","159819":"人工智能ETF","159859":"大数据ETF","159883":"医疗器械ETF",
    "159915":"创业板ETF","159928":"消费ETF","159949":"创业板50","159985":"豆粕ETF",
    "159992":"创新药ETF","159995":"芯片ETF","159998":"计算机ETF","510050":"上证50ETF",
    "510300":"沪深300ETF","510500":"中证500ETF","511010":"国债ETF","511260":"十年国债ETF",
    "511380":"可转债ETF","512010":"医药ETF","512100":"中证1000ETF","512200":"房地产ETF",
    "512400":"有色金属ETF","512480":"半导体ETF","512660":"军工ETF","512690":"酒ETF",
    "512720":"计算机ETF","512800":"银行ETF","512880":"证券ETF","512980":"传媒ETF",
    "515030":"新能源汽车ETF","515180":"红利ETF","515210":"钢铁ETF","515220":"煤炭ETF",
    "515650":"新材料ETF","515790":"光伏ETF","516090":"新能源ETF","516160":"新能源车ETF",
    "516520":"智能驾驶ETF","518850":"黄金ETF","518880":"黄金ETF","588000":"科创50ETF",
    "588200":"科创芯片ETF",
}

# ── 两个冠军策略 ──
STRATEGIES = {
    "收益策略": {
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PV_CORR_20D + SHARE_CHG_10D + SHARE_CHG_20D",
        "signs": [1, 1, -1, 1, -1, -1],
        "icirs": [0.408, 17.911, -4.912, 1.327, -2.671, -2.018],
        "capital": 1000,
    },
    "稳健策略": {
        "combo": "AMIHUD_ILLIQUIDITY + BREAKOUT_20D + MARGIN_CHG_10D + PV_CORR_20D + SHARE_CHG_20D",
        "signs": [1, 1, -1, 1, -1],
        "icirs": [-0.382, 17.911, -2.552, 1.327, -2.018],
        "capital": 1000,
    },
}

# ── 参数 ──
FREQ = 3; PS = 4; LOT = 100

# ── 加载数据 ──
with open("configs/combo_wfo_ps4_freq3.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"

loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)

std = cached["std_factors"]; all_dates = cached["dates"]
ec = [c for c in cached["etf_codes"] if c not in set(FrozenETFPool().qdii_codes)]
last_date = all_dates[-1]
print(f"数据日期: {all_dates[0]} ~ {last_date} ({len(all_dates)}天, {len(ec)}只A股ETF)")

# ── 获取最新一天的因子 ──
idx = len(all_dates) - 1
latest_close = ohlcv["close"][ec].iloc[idx]

print(f"\n{'=' * 70}")
print(f"每日交易信号 — 基于 {str(last_date)[:10]} 收盘数据")
print(f"调仓频率: 每{FREQ}个交易日 | 持仓数: {PS}只 | A股专用")
print(f"{'=' * 70}")

for name, spec in STRATEGIES.items():
    fin = [f.strip() for f in spec["combo"].split(" + ")]
    signs, icirs, nf = spec["signs"], spec["icirs"], len(fin)
    capital = spec["capital"]

    abs_i = [abs(x) for x in icirs]; tw = sum(abs_i)
    weights = [a / tw for a in abs_i] if tw > 0 else [1.0 / nf] * nf

    # 计算综合得分
    scores = np.zeros(len(ec))
    for f, s, w in zip(fin, signs, weights):
        if f in std:
            arr = std[f].iloc[idx][ec].values  # filter to A-share only
            scores += s * w * nf * arr

    # 选Top-PS
    df_scores = pd.DataFrame({"ticker": ec, "score": scores, "price": latest_close.values})
    df_scores = df_scores.sort_values("score", ascending=False)
    top = df_scores.head(PS)

    print(f"\n── {name} (资金: {capital:,}元) ──")
    print(f"   因子: {spec['combo'][:80]}")
    print(f"   {'代码':<8} {'名称':<15} {'得分':>8} {'现价':>8} {'建议股数':>10} {'预估金额':>10}")
    print(f"   {'─' * 55}")

    total_cost = 0
    for _, row in top.iterrows():
        tkr = row["ticker"]
        price = row["price"]
        shares = int(capital / PS / price / LOT) * LOT
        cost = shares * price
        total_cost += cost
        name_cn = ETF_CN.get(tkr, tkr)
        print(f"   {tkr:<8} {name_cn:<15} {row['score']:>+8.4f} {price:>8.3f} {shares:>10,} {cost:>10,.0f}")

    print(f"   {'─' * 55}")
    print(f"   预估总投入: {total_cost:,.0f}元 (剩余: {capital - total_cost:,.0f}元)")
    print(f"   注意: 实际交易以整手(100股)为单位, 部分资金可能闲置")

    # 显示因子得分前10
    top10 = df_scores.head(10)
    print(f"\n   信号最强的10只ETF:")
    for i, (_, row) in enumerate(top10.iterrows()):
        tkr = row["ticker"]; name_cn = ETF_CN.get(tkr, tkr)
        marker = " ← 买入" if i < PS else ""
        print(f"   {i+1:2d}. {tkr} {name_cn:<12s} 得分={row['score']:+.4f}  现价={row['price']:.3f}{marker}")

print(f"\n{'=' * 70}")
print("⚠️ 以上信号基于最新可用数据。实盘前请确认数据已更新至最新交易日。")
print("⚠️ 本信号仅供参考，不构成投资建议。")
