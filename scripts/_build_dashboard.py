#!/usr/bin/env python3
"""Build strategy dashboard HTML with charts, trades, CSI300 comparison."""

import sys, os, json, warnings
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
FREQ=3;PS=4;DR=0.05;MH=3;COMM=0.0002;CAP=1e6;LKB=252;T1=True
qdii=set(FrozenETFPool().qdii_codes)

# ── Two strategies ──
AUTHOR = {
    "Return": {
        "combo": "BREAKOUT_20D + CORRELATION_TO_MARKET_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_ACCEL",
        "signs": None, "icirs": None,  # auto from WFO
    },
    "Robust": {
        "combo": "BREAKOUT_20D + MARGIN_CHG_10D + SHARE_CHG_5D",
        "signs": [1, -1, -1], "icirs": [17.911, -2.552, -2.578],
    },
}

# ── Load data ──
print("Loading...")
loader = DataLoader(data_dir=config["data"].get("data_dir"), cache_dir=config["data"].get("cache_dir"))
ohlcv = loader.load_ohlcv(etf_codes=config["data"]["symbols"], start_date=config["data"]["start_date"], end_date=config["data"]["end_date"])
fc = FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached = fc.get_or_compute(ohlcv=ohlcv, config=config, data_dir=loader.data_dir)
std=cached["std_factors"]; dates=cached["dates"]; ec=[c for c in cached["etf_codes"] if c not in qdii]
dts=std[list(std.keys())[0]].index; std_a={k:v[ec] for k,v in std.items()}

close=ohlcv["close"][ec].ffill().fillna(1.0).values
open_=ohlcv["open"][ec].ffill().fillna(1.0).values
high=ohlcv["high"][ec].ffill().fillna(1.0).values
low=ohlcv["low"][ec].ffill().fillna(1.0).values
cm=load_cost_model(config); crates={tkr:cm.get_cost(tkr,qdii) for tkr in ec}
sc=max(cm.active_tier.a_share,cm.active_tier.qdii) if cm.is_split_market else COMM

tm=LightTimingModule(extreme_threshold=-0.1,extreme_position=0.1)
ts=tm.compute_position_ratios(ohlcv["close"])
ta=shift_timing_signal(ts.reindex(dts).fillna(1.0).values); ts2=pd.Series(ta,index=dts)
rg=config.get("backtest",{}).get("regime_gate",{})
gate=compute_regime_gate_arr(close_df=ohlcv["close"],dates=dts,backtest_config=config.get("backtest",{}))
if rg.get("enabled",False): ta=ta*gate; ts2=ts2*pd.Series(gate,index=dts)

df_feeds={}
for tkr in ec:
    df=pd.DataFrame({"open":ohlcv["open"][tkr],"high":ohlcv["high"][tkr],"low":ohlcv["low"][tkr],"close":ohlcv["close"][tkr],"volume":ohlcv["volume"][tkr]})
    df=df.reindex(dts).ffill().fillna(0.01); df_feeds[tkr]=df

wfo=pd.read_parquet("results/run_20260627_201159/wfo_combos_converted.parquet")

# ── CSI300 benchmark ──
csi300_file = list(Path("raw/ETF/daily").glob("510300*"))[0]
csi = pd.read_parquet(csi300_file).set_index("trade_date")
csi["dt"] = pd.to_datetime(csi.index.astype(str), format="%Y%m%d")
csi_ho = csi[(csi["dt"] >= "2026-01-01") & (csi["dt"] <= "2026-06-25")]
csi_equity = (csi_ho["adj_close"] / csi_ho["adj_close"].iloc[0]).tolist()
csi_dates_str = [str(d)[:10] for d in csi_ho["dt"].tolist()]

# ── Run BT for each strategy ──
all_data = {}
for name, spec in AUTHOR.items():
    print(f"\nRunning BT: {name}...")
    fin=[f.strip() for f in spec["combo"].split(" + ")]; nf=len(fin)

    if spec["signs"] is not None:
        signs, icirs = spec["signs"], spec["icirs"]
    else:
        row=wfo[wfo["combo"]==spec["combo"]]
        signs=[int(x) for x in str(row.iloc[0]["factor_signs"]).split(",")]
        icirs=[float(x) for x in str(row.iloc[0]["factor_icirs"]).split(",")]

    abs_i=[abs(x) for x in icirs]; tw=sum(abs_i)
    weights=[a/tw for a in abs_i] if tw>0 else [1.0/nf]*nf
    combined=pd.DataFrame(0.0,index=dts,columns=ec)
    for f,s,w in zip(fin,signs,weights):
        if f in std_a: combined=combined.add(s*w*nf*std_a[f],fill_value=0)

    rb=generate_rebalance_schedule(len(dts),LKB,FREQ)
    cerebro=bt.Cerebro(cheat_on_open=T1); cerebro.broker.setcash(CAP)
    for tkr,df2 in df_feeds.items(): cerebro.broker.setcommission(commission=crates.get(tkr,COMM),name=tkr,leverage=1.0)
    for tkr,df2 in df_feeds.items(): cerebro.adddata(PandasData(dataname=df2,name=tkr))
    cerebro.addanalyzer(bt.analyzers.TimeReturn,_name="tr")
    cerebro.addanalyzer(bt.analyzers.DrawDown,_name="dd")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio,_name="sr",timeframe=bt.TimeFrame.Days,riskfreerate=0.0,annualize=True)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer,_name="ta")
    cerebro.addstrategy(GenericStrategy,scores=combined,timing=ts2,vol_regime=pd.Series(1.0,index=dts),etf_codes=ec,freq=FREQ,pos_size=PS,rebalance_schedule=rb,target_vol=0.20,vol_window=20,dynamic_leverage_enabled=True,use_t1_open=T1,sizing_commission_rate=sc,cost_rates=crates,delta_rank=DR,min_hold_days=MH)
    cerebro.run()
    strat=cerebro.run()[0]
    rt=strat.analyzers.tr.get_analysis()
    daily=pd.Series({pd.Timestamp(k):v for k,v in rt.items()})
    dd_a=strat.analyzers.dd.get_analysis(); mdd=abs(dd_a.get("max",{}).get("drawdown",0))/100
    sr_a=strat.analyzers.sr.get_analysis(); sharpe=sr_a.get("sharperatio",0) or 0
    ta_a=strat.analyzers.ta.get_analysis(); trades=ta_a.get("total",{}).get("total",0)
    orders=getattr(strat,"orders",[])

    # Build equity curve
    eq=CAP; eq_curve=[eq]; eq_dates_list=[str(dts[0])[:10]]
    for dt2,ret in daily.items():
        eq*=1+ret; eq_curve.append(eq); eq_dates_list.append(str(dt2)[:10])

    # Focus on Jan-Jun 2026
    ho_daily=daily[daily.index>=pd.Timestamp("2026-01-01")]
    ho_eq=CAP
    ho_curve=[ho_eq]
    for dt2,ret in ho_daily.items(): ho_eq*=1+ret; ho_curve.append(ho_eq)

    ho_dates_list=[str(d)[:10] for d in ho_daily.index]

    # Monthly
    monthly={}
    for m in ["2026-01","2026-02","2026-03","2026-04","2026-05","2026-06"]:
        md=daily[daily.index.astype(str).str.startswith(m)]
        if len(md)>0: monthly[m]=float(np.prod(1+md.values)-1)

    # Recent trades (Apr-Jun)
    recent_trades=[]
    for o in orders:
        if "2026-04"<=str(o["date"])<="2026-06":
            recent_trades.append({"date":str(o["date"])[:10],"ticker":o["ticker"],
                                  "type":o["type"],"price":round(float(o["price"]),3),
                                  "shares":int(o["size"]),"value":round(float(o["value"]),0)})

    all_data[name]={
        "combo":spec["combo"],"nf":nf,"signs":signs,"icirs":[round(x,3) for x in icirs],
        "bt_return":float(cerebro.broker.getvalue()/CAP-1),
        "ho_return":float(np.prod(1+ho_daily.values)-1),
        "sharpe":float(sharpe),"mdd":float(mdd),"trades":int(trades),
        "equity":ho_curve,"equity_dates":ho_dates_list,
        "full_equity":eq_curve,"full_eq_dates":eq_dates_list,
        "monthly":monthly,"recent_trades":recent_trades,
    }

# ── Build HTML ──
print("\nBuilding HTML...")
html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ETF Rotation Strategy Dashboard — PS=4 FREQ=3 A-share</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0d1117;color:#c9d1d9;padding:20px}}
h1{{color:#58a6ff;margin-bottom:5px}}
h2{{color:#f0f6fc;margin:30px 0 15px;border-bottom:1px solid #30363d;padding-bottom:8px}}
.subtitle{{color:#8b949e;margin-bottom:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(500px,1fr));gap:20px;margin:20px 0}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:20px}}
.card h3{{color:#58a6ff;margin-bottom:15px}}
canvas{{max-height:350px}}
.stats{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:15px 0}}
.stat{{background:#0d1117;padding:10px;border-radius:4px;border:1px solid #21262d}}
.stat .label{{color:#8b949e;font-size:12px}}
.stat .value{{color:#f0f6fc;font-size:18px;font-weight:bold}}
.stat .value.up{{color:#3fb950}}
.stat .value.down{{color:#f85149}}
table{{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}}
th{{background:#21262d;padding:8px 10px;text-align:left;color:#c9d1d9}}
td{{padding:6px 10px;border-bottom:1px solid #21262d}}
tr:hover{{background:#1c2128}}
.buy{{color:#3fb950}} .sell{{color:#f85149}}
.badge{{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:bold}}
.badge.ret{{background:#1b3a1b;color:#3fb950}}
.badge.rob{{background:#1a2e3a;color:#58a6ff}}
.note{{color:#8b949e;font-size:12px;margin-top:20px}}
</style></head><body>
<h1>ETF Rotation Strategy Dashboard</h1>
<p class="subtitle">POS_SIZE=4 | FREQ=3 | Hysteresis(dr=0.05,mh=3) | A-share only | Regime Gate ON | T+1 Open</p>
<p class="subtitle">Training: 2020-01 to 2025-12 | Holdout: 2026-01-01 to 2026-06-25 | BT Ground Truth</p>

<div class="grid">
<div class="card">
<h3><span class="badge ret">RETURN</span> Return-Focused Strategy</h3>
<p style="color:#8b949e;margin-bottom:10px">{all_data['Return']['combo']} ({all_data['Return']['nf']}F)</p>
<canvas id="chartReturn"></canvas>
<div class="stats">
<div class="stat"><div class="label">Holdout Return (Jan-Jun)</div><div class="value up">{all_data['Return']['ho_return']:+.1%}</div></div>
<div class="stat"><div class="label">BT Sharpe</div><div class="value">{all_data['Return']['sharpe']:.2f}</div></div>
<div class="stat"><div class="label">BT Max DD</div><div class="value down">{all_data['Return']['mdd']:.1%}</div></div>
<div class="stat"><div class="label">Total Trades</div><div class="value">{all_data['Return']['trades']}</div></div>
<div class="stat"><div class="label">Monthly: Apr</div><div class="value {"up" if all_data['Return']['monthly'].get("2026-04",0)>=0 else "down"}">{all_data['Return']['monthly'].get("2026-04",0):+.1%}</div></div>
<div class="stat"><div class="label">Monthly: May</div><div class="value {"up" if all_data['Return']['monthly'].get("2026-05",0)>=0 else "down"}">{all_data['Return']['monthly'].get("2026-05",0):+.1%}</div></div>
<div class="stat"><div class="label">Monthly: Jun</div><div class="value {"up" if all_data['Return']['monthly'].get("2026-06",0)>=0 else "down"}">{all_data['Return']['monthly'].get("2026-06",0):+.1%}</div></div>
<div class="stat"><div class="label">ICIR signs</div><div class="value" style="font-size:12px">{','.join(str(s) for s in all_data['Return']['signs'])}</div></div>
</div>
</div>

<div class="card">
<h3><span class="badge rob">ROBUST</span> Robust Growth Strategy</h3>
<p style="color:#8b949e;margin-bottom:10px">{all_data['Robust']['combo']} ({all_data['Robust']['nf']}F)</p>
<canvas id="chartRobust"></canvas>
<div class="stats">
<div class="stat"><div class="label">Holdout Return (Jan-Jun)</div><div class="value up">{all_data['Robust']['ho_return']:+.1%}</div></div>
<div class="stat"><div class="label">BT Sharpe</div><div class="value">{all_data['Robust']['sharpe']:.2f}</div></div>
<div class="stat"><div class="label">BT Max DD</div><div class="value down">{all_data['Robust']['mdd']:.1%}</div></div>
<div class="stat"><div class="label">Total Trades</div><div class="value">{all_data['Robust']['trades']}</div></div>
<div class="stat"><div class="label">Monthly: Apr</div><div class="value {"up" if all_data['Robust']['monthly'].get("2026-04",0)>=0 else "down"}">{all_data['Robust']['monthly'].get("2026-04",0):+.1%}</div></div>
<div class="stat"><div class="label">Monthly: May</div><div class="value {"up" if all_data['Robust']['monthly'].get("2026-05",0)>=0 else "down"}">{all_data['Robust']['monthly'].get("2026-05",0):+.1%}</div></div>
<div class="stat"><div class="label">Monthly: Jun</div><div class="value {"up" if all_data['Robust']['monthly'].get("2026-06",0)>=0 else "down"}">{all_data['Robust']['monthly'].get("2026-06",0):+.1%}</div></div>
<div class="stat"><div class="label">ICIR signs</div><div class="value" style="font-size:12px">{','.join(str(s) for s in all_data['Robust']['signs'])}</div></div>
</div>
</div>
</div>

<div class="grid">
<div class="card">
<h3>CSI 300 Benchmark vs Strategies (Jan-Jun 2026)</h3>
<canvas id="chartCompare"></canvas>
</div>
</div>

<div class="grid">
<div class="card">
<h3>Return Strategy — Recent Trades (Apr-Jun 2026)</h3>
<table>
<tr><th>Date</th><th>Ticker</th><th>Action</th><th>Price</th><th>Shares</th><th>Value (CNY)</th></tr>
"""
for t in all_data["Return"]["recent_trades"][:30]:
    cls="buy" if t["type"]=="BUY" else "sell"
    html+=f'<tr><td>{t["date"]}</td><td>{t["ticker"]}</td><td class="{cls}">{t["type"]}</td><td>{t["price"]:.3f}</td><td>{t["shares"]:,}</td><td>{t["value"]:,.0f}</td></tr>\n'
html+=f'<tr><td colspan="6" style="color:#8b949e">Total: {len(all_data["Return"]["recent_trades"])} trades in Apr-Jun</td></tr>'

html+="""</table>
</div>
<div class="card">
<h3>Robust Strategy — Recent Trades (Apr-Jun 2026)</h3>
<table>
<tr><th>Date</th><th>Ticker</th><th>Action</th><th>Price</th><th>Shares</th><th>Value (CNY)</th></tr>
"""
for t in all_data["Robust"]["recent_trades"][:30]:
    cls="buy" if t["type"]=="BUY" else "sell"
    html+=f'<tr><td>{t["date"]}</td><td>{t["ticker"]}</td><td class="{cls}">{t["type"]}</td><td>{t["price"]:.3f}</td><td>{t["shares"]:,}</td><td>{t["value"]:,.0f}</td></tr>\n'
html+=f'<tr><td colspan="6" style="color:#8b949e">Total: {len(all_data["Robust"]["recent_trades"])} trades in Apr-Jun</td></tr>'

html+="""</table>
</div>
</div>

<script>
// Return chart
new Chart(document.getElementById('chartReturn'),{type:'line',data:{labels:"""
html+=json.dumps(all_data["Return"]["equity_dates"])
html+=""",datasets:[{label:'Return Strategy',data:"""
html+=json.dumps([round(x,2) for x in all_data["Return"]["equity"]])
html+=""",borderColor:'#3fb950',backgroundColor:'rgba(63,185,80,0.1)',fill:true,tension:0.1}]},options:{responsive:true,plugins:{title:{display:true,text:'Equity Curve (Jan-Jun 2026)',color:'#c9d1d9'}},scales:{x:{ticks:{color:'#8b949e',maxTicksLimit:10}},y:{ticks:{color:'#8b949e',callback:function(v){return (v/1000000).toFixed(2)+'M'}}}}}});

// Robust chart
new Chart(document.getElementById('chartRobust'),{type:'line',data:{labels:"""
html+=json.dumps(all_data["Robust"]["equity_dates"])
html+=""",datasets:[{label:'Robust Strategy',data:"""
html+=json.dumps([round(x,2) for x in all_data["Robust"]["equity"]])
html+=""",borderColor:'#58a6ff',backgroundColor:'rgba(88,166,255,0.1)',fill:true,tension:0.1}]},options:{responsive:true,plugins:{title:{display:true,text:'Equity Curve (Jan-Jun 2026)',color:'#c9d1d9'}},scales:{x:{ticks:{color:'#8b949e',maxTicksLimit:10}},y:{ticks:{color:'#8b949e',callback:function(v){return (v/1000000).toFixed(2)+'M'}}}}}});

// Comparison chart
new Chart(document.getElementById('chartCompare'),{type:'line',data:{labels:"""
html+=json.dumps(csi_dates_str)
html+=""",datasets:[{label:'CSI 300',data:"""
html+=json.dumps([round(x*CAP,2) for x in csi_equity])
html+=""",borderColor:'#d2a854',borderDash:[5,5],tension:0.1},{label:'Return Strategy',data:"""
html+=json.dumps([round(x,2) for x in all_data["Return"]["equity"]])
html+=""",borderColor:'#3fb950',tension:0.1},{label:'Robust Strategy',data:"""
html+=json.dumps([round(x,2) for x in all_data["Robust"]["equity"]])
html+=""",borderColor:'#58a6ff',tension:0.1}]},options:{responsive:true,plugins:{title:{display:true,text:'Equity Comparison (Jan-Jun 2026, normalized to 1M CNY)',color:'#c9d1d9'}},scales:{x:{ticks:{color:'#8b949e',maxTicksLimit:10}},y:{ticks:{color:'#8b949e',callback:function(v){return (v/1000000).toFixed(2)+'M'}}}}}});
</script>
<p class="note">Generated: 2026-06-27 | BT Ground Truth (Backtrader, integer lots) | A-share only (41 ETFs) | Commission: A-share 20bp, QDII 50bp</p>
</body></html>"""

outpath = "results/dashboard_20260627.html"
with open(outpath, "w", encoding="utf-8") as f:
    f.write(html)
print(f"\nDashboard saved to: {outpath}")
print(f"Return: HO={all_data['Return']['ho_return']:+.1%} Sharpe={all_data['Return']['sharpe']:.2f}")
print(f"Robust: HO={all_data['Robust']['ho_return']:+.1%} Sharpe={all_data['Robust']['sharpe']:.2f}")
print("Open in browser to view.")
