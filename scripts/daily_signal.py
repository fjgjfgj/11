#!/usr/bin/env python3
"""
每日交易信号 — 收益策略 (A股专用, PS=4, FREQ=3).

用法:
  uv run python scripts/daily_signal.py                  # 默认3000元
  uv run python scripts/daily_signal.py --capital 5000   # 自定义资金
  uv run python scripts/daily_signal.py --help           # 帮助

第一次运行: 输出买入清单。之后每次运行: 对比上次持仓, 告诉你该卖什么、该买什么。
状态保存在 data/live/daily_signal_state.json
"""

import sys, os, warnings, argparse, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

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

# ── 收益策略 (A股冠军) ──
FACTORS = ["ADX_14D","BREAKOUT_20D","MARGIN_BUY_RATIO","PV_CORR_20D","SHARE_CHG_10D","SHARE_CHG_20D"]
SIGNS  = [1, 1, -1, 1, -1, -1]
ICIRS  = [0.408, 17.911, -4.912, 1.327, -2.671, -2.018]

FREQ = 3       # 每3个交易日调仓
PS   = 4       # 持有4只
LOT  = 100     # A股1手=100股

STATE_FILE = ROOT / "data" / "live" / "daily_signal_state.json"
CONFIG_FILE = ROOT / "configs" / "combo_wfo_ps4_freq3.yaml"

def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"holdings": {}, "last_signal_date": None}

def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="每日交易信号 - 收益策略")
    parser.add_argument("--capital", type=int, default=3000, help="资金量 (元)")
    args = parser.parse_args()
    CAPITAL = args.capital

    # ── 加载数据 ──
    with open(CONFIG_FILE, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["end_date"] = "2026-12-31"  # Load all available data

    loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
    ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
    fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
    cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir, loader=loader)
    std = cached["std_factors"]; all_dates = cached["dates"]
    ec = [c for c in cached["etf_codes"] if c not in set(FrozenETFPool().qdii_codes)]

    idx = len(all_dates) - 1
    signal_date = str(all_dates[idx])[:10]
    prices = ohlcv["close"][ec].iloc[idx]

    # ── 计算得分 ──
    nf = len(FACTORS)
    abs_i = [abs(x) for x in ICIRS]; tw = sum(abs_i)
    weights = [a/tw for a in abs_i] if tw > 0 else [1.0/nf]*nf

    scores = np.zeros(len(ec))
    for f, s, w in zip(FACTORS, SIGNS, weights):
        scores += s * w * nf * std[f].iloc[idx][ec].values

    df = pd.DataFrame({"ticker":ec,"score":scores,"price":prices.values}).sort_values("score",ascending=False)

    # ── 选股 ──
    per_pos = CAPITAL / PS
    target = []
    remaining = CAPITAL
    for _, row in df.iterrows():
        tkr = row["ticker"]; price = row["price"]
        shares = int(per_pos / price / LOT) * LOT
        if shares > 0 and len(target) < PS:
            cost = shares * price
            if cost <= remaining:
                target.append({"ticker":tkr,"shares":shares,"price":float(price),"cost":float(cost)})
                remaining -= cost
            elif len(target) == 0:
                # Can't even buy 1 lot of top pick — not enough capital
                pass

    # ── 对比上次持仓 ──
    state = load_state()
    old_holdings = state.get("holdings", {})
    old_date = state.get("last_signal_date", "")

    target_tickers = {t["ticker"] for t in target}
    old_tickers = set(old_holdings.keys())

    to_buy = target_tickers - old_tickers
    to_sell = old_tickers - target_tickers
    to_hold = target_tickers & old_tickers

    # ── 输出 ──
    print(f"╔══════════════════════════════════════════════════════════╗")
    print(f"║  每日交易信号 — 收益策略 (A股专用)                       ║")
    print(f"║  数据日期: {signal_date} | 资金: {CAPITAL:,}元 | 持仓{PS}只        ║")
    print(f"╚══════════════════════════════════════════════════════════╝")
    print()

    if old_date:
        print(f"上次信号: {old_date} | 持有: {', '.join(old_holdings.keys()) if old_holdings else '空仓'}")
        if to_sell:
            print(f"\n🔴 需要卖出 ({len(to_sell)}只):")
            for tkr in to_sell:
                old_shares = old_holdings[tkr]
                price = prices[tkr]
                val = old_shares * float(price)
                print(f"   卖出 {tkr} {ETF_CN.get(tkr,tkr):12s} {old_shares:,}股 @ {float(price):.3f} ≈ {val:,.0f}元")
        if to_hold:
            print(f"\n🟡 继续持有 ({len(to_hold)}只):")
            for tkr in to_hold:
                print(f"   持有 {tkr} {ETF_CN.get(tkr,tkr):12s} {old_holdings[tkr]:,}股")
    else:
        print("📌 首次运行，建议买入以下组合：")
        print()

    if to_buy:
        print(f"\n🟢 需要买入 ({len(to_buy)}只):")
        for t in target:
            if t["ticker"] in to_buy:
                print(f"   买入 {t['ticker']} {ETF_CN.get(t['ticker'],t['ticker']):12s} {t['shares']:,}股 @ {t['price']:.3f} = {t['cost']:,.0f}元")

    print(f"\n📊 目标持仓:")
    total_cost = 0
    for t in target:
        total_cost += t["cost"]
        print(f"   {t['ticker']} {ETF_CN.get(t['ticker'],t['ticker']):12s} {t['shares']:,}股 @ {t['price']:.3f} = {t['cost']:,.0f}元")
    print(f"   总投入: {total_cost:,.0f}元 | 剩余现金: {CAPITAL - total_cost:,.0f}元")

    # ── 信号Top10 ──
    print(f"\n📈 因子信号排名 (前10):")
    for i, (_, row) in enumerate(df.head(10).iterrows()):
        tkr = row["ticker"]; name = ETF_CN.get(tkr,tkr)
        mark = " ←" if tkr in target_tickers else ""
        print(f"   {i+1:2d}. {tkr} {name:<12s} 得分={row['score']:+.4f}{mark}")

    # ── 保存状态 ──
    new_holdings = {t["ticker"]: t["shares"] for t in target}
    save_state({"holdings": new_holdings, "last_signal_date": signal_date, "capital": CAPITAL})
    print(f"\n✅ 状态已保存到 {STATE_FILE}")

    tips = [
        "周一开盘买入: 使用涨停价委托确保成交，或开盘后限价买入",
        "下次调仓日: 3个交易日后 (FREQ=3)",
        "每天早上运行此脚本查看最新信号",
        "实际交易费用约 0.02% (佣金) + 0.01% (印花税, 仅卖出)",
        "本信号仅供参考，不构成投资建议",
    ]
    print(f"\n💡 提示:")
    for tip in tips:
        print(f"   {tip}")

if __name__ == "__main__":
    main()
