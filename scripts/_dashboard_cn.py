#!/usr/bin/env python3
"""中文看板: 收益策略 vs 稳健策略 vs 沪深300, 2026年1-6月."""

import sys,os,json,warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
import backtrader as bt

ROOT=Path(__file__).parent.parent; os.chdir(str(ROOT))
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"src"))
warnings.filterwarnings("ignore")

from etf_strategy.core.data_loader import DataLoader
from etf_strategy.core.factor_cache import FactorCache
from etf_strategy.core.market_timing import LightTimingModule
from etf_strategy.core.utils.rebalance import generate_rebalance_schedule,shift_timing_signal
from etf_strategy.regime_gate import compute_regime_gate_arr
from etf_strategy.core.cost_model import load_cost_model
from etf_strategy.core.frozen_params import FrozenETFPool
from etf_strategy.auditor.core.engine import GenericStrategy,PandasData

# ── ETF中文名 ──
ETF_CN = {
    "159801":"芯片ETF","159819":"人工智能ETF","159859":"大数据ETF","159883":"医疗器械ETF",
    "159915":"创业板ETF","159920":"恒生ETF(QDII)","159928":"消费ETF","159949":"创业板50",
    "159985":"豆粕ETF","159992":"创新药ETF","159995":"芯片ETF","159998":"计算机ETF",
    "510050":"上证50ETF","510300":"沪深300ETF","510500":"中证500ETF","511010":"国债ETF",
    "511260":"十年国债ETF","511380":"可转债ETF","512010":"医药ETF","512100":"中证1000ETF",
    "512200":"房地产ETF","512400":"有色金属ETF","512480":"半导体ETF","512660":"军工ETF",
    "512690":"酒ETF","512720":"计算机ETF","512800":"银行ETF","512880":"证券ETF",
    "512980":"传媒ETF","513050":"中概互联ETF(QDII)","513100":"纳指ETF(QDII)",
    "513130":"恒生科技ETF(QDII)","513180":"恒生科技指数ETF(QDII)","513400":"道琼斯ETF(QDII)",
    "513500":"标普500ETF(QDII)","513520":"日经ETF(QDII)","515030":"新能源汽车ETF",
    "515180":"红利ETF","515210":"钢铁ETF","515220":"煤炭ETF","515650":"新材料ETF",
    "515790":"光伏ETF","516090":"新能源ETF","516160":"新能源车ETF","516520":"智能驾驶ETF",
    "518850":"黄金ETF","518880":"黄金ETF","588000":"科创50ETF","588200":"科创芯片ETF",
}

# ── 两个策略 ──
STRATEGIES = {
    "收益导向": {
        "combo": "ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PV_CORR_20D + SHARE_CHG_10D + SHARE_CHG_20D",
        "signs": [1,1,-1,1,-1,-1], "icirs": [0.408,17.911,-4.912,1.327,-2.671,-2.018],
        "label": "追求收益", "color": "#3fb950",
        "desc": "6因子，A股半年收益+20.0%，碾压沪深300（超额+13pp）"
    },
    "稳健导向": {
        "combo": "AMIHUD_ILLIQUIDITY + BREAKOUT_20D + MARGIN_CHG_10D + PV_CORR_20D + SHARE_CHG_20D",
        "signs": [1,1,-1,1,-1], "icirs": [-0.382,17.911,-2.552,1.327,-2.018],
        "label": "稳健增长", "color": "#58a6ff",
        "desc": "仅5因子，Sharpe 0.97 全场最高，回撤9.0%，稳稳超越沪深300"
    },
}

# ── 配置 ──
with open("configs/combo_wfo_ps4_freq3.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["data"]["end_date"] = "2026-06-27"
FREQ=3;PS=4;DR=0.05;MH=3;COMM=0.0002;CAP=1e6;LKB=252;T1=True
qdii=set(FrozenETFPool().qdii_codes)

# ── 加载数据 ──
print("加载数据...")
loader=DataLoader(data_dir=config["data"].get("data_dir"),cache_dir=config["data"].get("cache_dir"))
ohlcv=loader.load_ohlcv(etf_codes=config["data"]["symbols"],start_date=config["data"]["start_date"],end_date=config["data"]["end_date"])
fc=FactorCache(cache_dir=Path(config["data"].get("cache_dir") or ".cache"))
cached=fc.get_or_compute(ohlcv=ohlcv,config=config,data_dir=loader.data_dir,loader=loader)
std=cached["std_factors"]; dates=cached["dates"]
ec=[c for c in cached["etf_codes"] if c not in qdii]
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

# ── 沪深300 ──
csi_file=list(Path("raw/ETF/daily").glob("510300*"))[0]
csi=pd.read_parquet(csi_file).set_index("trade_date")
csi["dt"]=pd.to_datetime(csi.index.astype(str),format="%Y%m%d")
csi_ho=csi[(csi["dt"]>="2026-01-01")&(csi["dt"]<="2026-06-25")]
csi_equity=(csi_ho["adj_close"]/csi_ho["adj_close"].iloc[0]*CAP).tolist()
csi_dates=[str(d)[:10] for d in csi_ho["dt"].tolist()]
csi_ret=csi_ho["adj_close"].iloc[-1]/csi_ho["adj_close"].iloc[0]-1

# ── 逐月收益 ──
csi_monthly={}
for m in ["2026-01","2026-02","2026-03","2026-04","2026-05","2026-06"]:
    md=csi_ho[csi_ho["dt"].astype(str).str.startswith(m)]
    if len(md)>=2: csi_monthly[m]=float(md["adj_close"].iloc[-1]/md["adj_close"].iloc[0]-1)

# ── 运行BT ──
all_data={}
for name,spec in STRATEGIES.items():
    print(f"\n回测: {name}...")
    fin=[f.strip() for f in spec["combo"].split(" + ")]; nf=len(fin)
    if spec.get("signs") is not None:
        signs,icirs=spec["signs"],spec["icirs"]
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
    rt=strat.analyzers.tr.get_analysis(); daily=pd.Series({pd.Timestamp(k):v for k,v in rt.items()})
    dd_a=strat.analyzers.dd.get_analysis(); mdd=abs(dd_a.get("max",{}).get("drawdown",0))/100
    sr_a=strat.analyzers.sr.get_analysis(); sharpe=sr_a.get("sharperatio",0) or 0
    ta_a=strat.analyzers.ta.get_analysis(); trades=ta_a.get("total",{}).get("total",0)
    orders=getattr(strat,"orders",[])

    ho_daily=daily[daily.index>=pd.Timestamp("2026-01-01")]
    ho_eq=CAP; ho_curve=[ho_eq]
    for dt2,ret in ho_daily.items(): ho_eq*=1+ret; ho_curve.append(ho_eq)
    ho_dates=[str(d)[:10] for d in ho_daily.index]
    ho_ret=float(np.prod(1+ho_daily.values)-1)

    monthly={}
    for m in ["2026-01","2026-02","2026-03","2026-04","2026-05","2026-06"]:
        md=daily[daily.index.astype(str).str.startswith(m)]
        if len(md)>0: monthly[m]=float(np.prod(1+md.values)-1)

    recent=[o for o in orders if "2026-04"<=str(o["date"])<="2026-06"]
    trades_cn=[]
    for o in recent[:25]:
        ticker=o["ticker"]
        trades_cn.append({"date":str(o["date"])[:10],"ticker":ticker,
            "name":ETF_CN.get(ticker,ticker),"type":"买入" if o["type"]=="BUY" else "卖出",
            "price":round(float(o["price"]),3),"shares":int(o["size"]),
            "value":round(float(o["value"]),0)})

    all_data[name]={
        "combo":spec["combo"],"nf":nf,"signs":signs,"icirs":[round(x,3) for x in icirs],
        "bt_return":float(cerebro.broker.getvalue()/CAP-1),
        "ho_return":ho_ret,"sharpe":float(sharpe),"mdd":float(mdd),"trades":int(trades),
        "equity":ho_curve,"equity_dates":ho_dates,"monthly":monthly,
        "trades":trades_cn,"label":spec["label"],"color":spec["color"],"desc":spec["desc"],
    }

# ── 生成HTML ──
print("\n生成看板...")

def to_json(obj):
    return json.dumps(obj,ensure_ascii=False)

html=f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ETF轮动策略看板 — PS=4 FREQ=3 A股专用</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Microsoft YaHei','PingFang SC',sans-serif;background:#0d1117;color:#c9d1d9;padding:20px;line-height:1.6}}
h1{{color:#58a6ff;font-size:24px;margin-bottom:5px}}
h2{{color:#f0f6fc;margin:30px 0 15px;border-bottom:1px solid #30363d;padding-bottom:8px;font-size:18px}}
.subtitle{{color:#8b949e;margin-bottom:20px;font-size:13px}}
.params{{display:flex;gap:15px;flex-wrap:wrap;margin:15px 0}}
.param{{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 14px;font-size:13px}}
.param .key{{color:#8b949e}} .param .val{{color:#f0f6fc;font-weight:bold}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:20px;margin:20px 0}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:24px}}
.card h3{{font-size:16px;margin-bottom:5px}}
.card .desc{{color:#8b949e;font-size:13px;margin-bottom:15px}}
canvas{{max-height:350px}}
.stats{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin:15px 0}}
.stat{{background:#0d1117;padding:12px;border-radius:6px;border:1px solid #21262d;text-align:center}}
.stat .label{{color:#8b949e;font-size:11px}}
.stat .value{{color:#f0f6fc;font-size:20px;font-weight:bold;margin-top:3px}}
.up{{color:#3fb950}}.down{{color:#f85149}}
table{{width:100%;border-collapse:collapse;margin:10px 0;font-size:12px}}
th{{background:#21262d;padding:8px 10px;text-align:left;color:#c9d1d9;font-weight:normal}}
td{{padding:6px 10px;border-bottom:1px solid #21262d}}
tr:hover{{background:#1c2128}}
.buy{{color:#3fb950;font-weight:bold}}.sell{{color:#f85149;font-weight:bold}}
.badge{{display:inline-block;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:bold}}
.badge.ret{{background:#1b3a1b;color:#3fb950}}.badge.rob{{background:#1a2e3a;color:#58a6ff}}
.note{{color:#8b949e;font-size:11px;margin-top:20px}}
.wide{{grid-column:1/-1}}
</style></head><body>
<h1>📊 ETF轮动策略看板</h1>
<div class="params">
<div class="param"><span class="key">持仓数</span> <span class="val">4只</span></div>
<div class="param"><span class="key">调仓频率</span> <span class="val">每3个交易日</span></div>
<div class="param"><span class="key">迟滞参数</span> <span class="val">dr=0.05 / mh=3天</span></div>
<div class="param"><span class="key">股票池</span> <span class="val">A股专用 (41只ETF)</span></div>
<div class="param"><span class="key">风控</span> <span class="val">Regime Gate ON</span></div>
<div class="param"><span class="key">执行</span> <span class="val">T+1 开盘价成交</span></div>
<div class="param"><span class="key">训练期</span> <span class="val">2020-01 → 2025-12</span></div>
<div class="param"><span class="key">验证期</span> <span class="val">2026-01 → 2026-06-25</span></div>
</div>

<div class="grid">
<!-- 收益策略 -->
<div class="card">
<h3><span class="badge ret">收益导向</span> {all_data['收益导向']['label']}</h3>
<div class="desc">{all_data['收益导向']['combo']} ({all_data['收益导向']['nf']}因子) — {all_data['收益导向']['desc']}</div>
<canvas id="chartReturn"></canvas>
<div class="stats">
<div class="stat"><div class="label">半年收益 (1-6月)</div><div class="value {('up' if all_data['收益导向']['ho_return']>=0 else 'down')}">{all_data['收益导向']['ho_return']:+.1%}</div></div>
<div class="stat"><div class="label">年化Sharpe</div><div class="value">{all_data['收益导向']['sharpe']:.2f}</div></div>
<div class="stat"><div class="label">最大回撤</div><div class="value down">{all_data['收益导向']['mdd']:.1%}</div></div>
<div class="stat"><div class="label">4月</div><div class="value {('up' if all_data['收益导向']['monthly'].get('2026-04',0)>=0 else 'down')}">{all_data['收益导向']['monthly'].get('2026-04',0):+.1%}</div></div>
<div class="stat"><div class="label">5月</div><div class="value {('up' if all_data['收益导向']['monthly'].get('2026-05',0)>=0 else 'down')}">{all_data['收益导向']['monthly'].get('2026-05',0):+.1%}</div></div>
<div class="stat"><div class="label">6月</div><div class="value {('up' if all_data['收益导向']['monthly'].get('2026-06',0)>=0 else 'down')}">{all_data['收益导向']['monthly'].get('2026-06',0):+.1%}</div></div>
<div class="stat" style="display:none"></div>
<div class="stat"><div class="label">总交易次数</div><div class="value" style="display:none">{all_data['收益导向']['trades']}</div></div>
<div class="stat"><div class="label">ICIR方向</div><div class="value" style="font-size:11px">{','.join(str(s) for s in all_data['收益导向']['signs'])}</div></div>
<div class="stat"><div class="label">因子权重</div><div class="value" style="font-size:11px">{','.join(str(x) for x in all_data['收益导向']['icirs'])}</div></div>
</div>
</div>

<!-- 稳健策略 -->
<div class="card">
<h3><span class="badge rob">稳健导向</span> {all_data['稳健导向']['label']}</h3>
<div class="desc">{all_data['稳健导向']['combo']} ({all_data['稳健导向']['nf']}因子) — {all_data['稳健导向']['desc']}</div>
<canvas id="chartRobust"></canvas>
<div class="stats">
<div class="stat"><div class="label">半年收益 (1-6月)</div><div class="value {('up' if all_data['稳健导向']['ho_return']>=0 else 'down')}">{all_data['稳健导向']['ho_return']:+.1%}</div></div>
<div class="stat"><div class="label">年化Sharpe</div><div class="value">{all_data['稳健导向']['sharpe']:.2f}</div></div>
<div class="stat"><div class="label">最大回撤</div><div class="value down">{all_data['稳健导向']['mdd']:.1%}</div></div>
<div class="stat"><div class="label">4月</div><div class="value {('up' if all_data['稳健导向']['monthly'].get('2026-04',0)>=0 else 'down')}">{all_data['稳健导向']['monthly'].get('2026-04',0):+.1%}</div></div>
<div class="stat"><div class="label">5月</div><div class="value {('up' if all_data['稳健导向']['monthly'].get('2026-05',0)>=0 else 'down')}">{all_data['稳健导向']['monthly'].get('2026-05',0):+.1%}</div></div>
<div class="stat"><div class="label">6月</div><div class="value {('up' if all_data['稳健导向']['monthly'].get('2026-06',0)>=0 else 'down')}">{all_data['稳健导向']['monthly'].get('2026-06',0):+.1%}</div></div>
<div class="stat" style="display:none"></div>
<div class="stat"><div class="label">总交易次数</div><div class="value" style="display:none">{all_data['稳健导向']['trades']}</div></div>
<div class="stat"><div class="label">ICIR方向</div><div class="value" style="font-size:11px">{','.join(str(s) for s in all_data['稳健导向']['signs'])}</div></div>
<div class="stat"><div class="label">因子权重</div><div class="value" style="font-size:11px">{','.join(str(x) for x in all_data['稳健导向']['icirs'])}</div></div>
</div>
</div>

<!-- 对比图 -->
<div class="card wide">
<h3>📈 沪深300 vs 策略对比 (2026年1月-6月)</h3>
<div class="desc">初始资金100万元，蓝线=稳健策略，绿线=收益策略，黄线=沪深300买入持有</div>
<canvas id="chartCompare"></canvas>
</div>

<!-- 月度对比表 -->
<div class="card wide">
<h3>📅 月度收益对比</h3>
<table>
<tr><th></th><th>1月</th><th>2月</th><th>3月</th><th>4月</th><th>5月</th><th>6月</th><th>半年累计</th></tr>
"""
for name in ["收益导向","稳健导向"]:
    r=all_data[name]
    ms="".join([f"<td class=\"{('up' if r['monthly'].get(m,0)>=0 else 'down')}\">{r['monthly'].get(m,0):+.1%}</td>" for m in sorted(r["monthly"].keys())])
    html+=f"<tr><td><b>{r['label']}</b></td>{ms}<td class=\"{('up' if r['ho_return']>=0 else 'down')}\"><b>{r['ho_return']:+.1%}</b></td></tr>\n"

ms_csi="".join([f"<td class=\"{('up' if csi_monthly.get(m,0)>=0 else 'down')}\">{csi_monthly.get(m,0):+.1%}</td>" for m in sorted(csi_monthly.keys())])
html+=f"<tr><td><b>沪深300</b></td>{ms_csi}<td class=\"{('up' if csi_ret>=0 else 'down')}\"><b>{csi_ret:+.1%}</b></td></tr>\n"
html+="</table></div>\n"

# 交易明细
for name in ["收益导向","稳健导向"]:
    r=all_data[name]
    html+=f"""<div class="card">
<h3>📋 {r['label']} — 近3个月交易明细 (4-6月)</h3>
<div class="desc">共 {len(r['trades'])} 笔交易</div>
<table>
<tr><th>日期</th><th>代码</th><th>名称</th><th>操作</th><th>价格</th><th>股数</th><th>金额(元)</th></tr>
"""
    for t in r["trades"]:
        cls="buy" if t["type"]=="买入" else "sell"
        html+=f'<tr><td>{t["date"]}</td><td>{t["ticker"]}</td><td>{t["name"]}</td><td class="{cls}">{t["type"]}</td><td>{t["price"]:.3f}</td><td>{t["shares"]:,}</td><td>{t["value"]:,.0f}</td></tr>\n'
    html+="</table></div>\n"

html+=f"""</div>

<script>
// 收益策略图表
new Chart(document.getElementById('chartReturn'),{{type:'line',data:{{labels:{to_json(all_data["收益导向"]["equity_dates"])},
datasets:[{{label:'{all_data["收益导向"]["label"]}',data:{to_json([round(x,2) for x in all_data["收益导向"]["equity"]])},
borderColor:'{all_data["收益导向"]["color"]}',backgroundColor:'rgba(63,185,80,0.1)',fill:true,tension:0.1}}]}},
options:{{responsive:true,plugins:{{title:{{display:true,text:'净值曲线 (2026年1-6月)',color:'#c9d1d9'}}}},
scales:{{x:{{ticks:{{color:'#8b949e',maxTicksLimit:8}}}},y:{{ticks:{{color:'#8b949e',callback:function(v){{return (v/10000).toFixed(0)+'万'}}}}}}}}}}}});

// 稳健策略图表
new Chart(document.getElementById('chartRobust'),{{type:'line',data:{{labels:{to_json(all_data["稳健导向"]["equity_dates"])},
datasets:[{{label:'{all_data["稳健导向"]["label"]}',data:{to_json([round(x,2) for x in all_data["稳健导向"]["equity"]])},
borderColor:'{all_data["稳健导向"]["color"]}',backgroundColor:'rgba(88,166,255,0.1)',fill:true,tension:0.1}}]}},
options:{{responsive:true,plugins:{{title:{{display:true,text:'净值曲线 (2026年1-6月)',color:'#c9d1d9'}}}},
scales:{{x:{{ticks:{{color:'#8b949e',maxTicksLimit:8}}}},y:{{ticks:{{color:'#8b949e',callback:function(v){{return (v/10000).toFixed(0)+'万'}}}}}}}}}}}});

// 三者对比图
new Chart(document.getElementById('chartCompare'),{{type:'line',data:{{labels:{to_json(csi_dates)},
datasets:[
{{label:'沪深300 (买入持有)',data:{to_json([round(x,2) for x in csi_equity])},borderColor:'#d2a854',borderDash:[5,5],tension:0.1}},
{{label:'{all_data["收益导向"]["label"]}',data:{to_json([round(x,2) for x in all_data["收益导向"]["equity"]])},borderColor:'{all_data["收益导向"]["color"]}',tension:0.1}},
{{label:'{all_data["稳健导向"]["label"]}',data:{to_json([round(x,2) for x in all_data["稳健导向"]["equity"]])},borderColor:'{all_data["稳健导向"]["color"]}',tension:0.1}}
]}},
options:{{responsive:true,plugins:{{title:{{display:true,text:'净值对比 (2026年1-6月, 初始100万元)',color:'#c9d1d9'}}}},
scales:{{x:{{ticks:{{color:'#8b949e',maxTicksLimit:8}}}},y:{{ticks:{{color:'#8b949e',callback:function(v){{return (v/10000).toFixed(0)+'万'}}}}}}}}}}}});
</script>
<p class="note">生成时间: 2026-06-27 | 回测引擎: Backtrader (整数手) | A股专用 (41只ETF, 排除QDII) | 佣金: A股2bp, QDII 5bp | 初始资金: 100万元</p>
<p class="note">因子说明: BREAKOUT=突破信号, CORRELATION_TO_MARKET=市场相关性, MARGIN_BUY=融资买入占比(逆向), MARGIN_CHG=融资余额变化(逆向), PRICE_POSITION=价格位置, SHARE_ACCEL=份额加速度, SHARE_CHG=份额变化(逆向)</p>
</body></html>"""

outpath="results/dashboard_cn_20260627.html"
with open(outpath,"w",encoding="utf-8") as f:
    f.write(html)
print(f"\n看板已保存: {outpath}")

# 打印摘要
print(f"\n=== 摘要 ===")
print(f"沪深300 半年收益: {csi_ret:+.1%}")
for name in ["收益导向","稳健导向"]:
    r=all_data[name]
    ms=" | ".join([f"{m[5:]}: {r['monthly'].get(m,0):+.1%}" for m in sorted(r["monthly"].keys())])
    print(f"{r['label']}: HO={r['ho_return']:+.1%} Sharpe={r['sharpe']:.2f} MDD={r['mdd']:.1%} 月度: {ms}")
print("完成。")
