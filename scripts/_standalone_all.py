#!/usr/bin/env python3
"""Standalone BT for ALL survivors, pick best return and best Sharpe."""
import sys,os,json,warnings,time
from pathlib import Path
import numpy as np,pandas as pd,yaml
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

# Config
with open("configs/combo_wfo_ps4_freq3.yaml",encoding="utf-8") as f: config=yaml.safe_load(f)
config["data"]["end_date"]="2026-06-27"
FREQ=3;PS=4;DR=0.05;MH=3;COMM=0.0002;CAP=1e6;LKB=252;T1=True
qdii=set(FrozenETFPool().qdii_codes)

print("Loading data...")
loader=DataLoader(data_dir=config["data"].get("data_dir"),cache_dir=config["data"].get("cache_dir"))
ohlcv=loader.load_ohlcv(etf_codes=config["data"]["symbols"],start_date=config["data"]["start_date"],end_date=config["data"]["end_date"])
fc=FactorCache(cache_dir=Path(".cache"))
cached=fc.get_or_compute(ohlcv=ohlcv,config=config,data_dir=loader.data_dir)
std=cached["std_factors"]; dates=cached["dates"]; ec=[c for c in cached["etf_codes"] if c not in qdii]
dts=std[list(std.keys())[0]].index; std_a={k:v[ec] for k,v in std.items()}

close=ohlcv["close"][ec].ffill().fillna(1.0).values; open_=ohlcv["open"][ec].ffill().fillna(1.0).values
high=ohlcv["high"][ec].ffill().fillna(1.0).values; low=ohlcv["low"][ec].ffill().fillna(1.0).values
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

# Get ALL survivors (not just those with BT data)
csv_df=pd.read_csv("results/clean_survivors_final.csv")
survivors=csv_df[(~csv_df["Combo"].str.startswith("=",na=False))&(csv_df["Combo"].notna())]
print(f"Survivors to test: {len(survivors)}")

# Get WFO metadata
wfo=pd.read_parquet("results/run_20260627_201159/wfo_combos_converted.parquet")
# Also check VEC for combos not in WFO
vec=pd.read_parquet("results/vec_from_wfo_20260627_202241/full_space_results.parquet")

results=[]
for i,(_,row) in enumerate(survivors.iterrows()):
    combo_str=row["Combo"]
    fin=[f.strip() for f in combo_str.split(" + ")]; nf=len(fin)

    # Get signs/icirs: try WFO first, then VEC
    wfo_row=wfo[wfo["combo"]==combo_str]
    if len(wfo_row)>0:
        signs=[int(x) for x in str(wfo_row.iloc[0]["factor_signs"]).split(",")]
        icirs=[float(x) for x in str(wfo_row.iloc[0]["factor_icirs"]).split(",")]
    else:
        vec_row=vec[vec["combo"]==combo_str]
        if len(vec_row)>0:
            signs=[int(x) for x in str(vec_row.iloc[0]["factor_signs"]).split(",")]
            icirs=[float(x) for x in str(vec_row.iloc[0]["factor_icirs"]).split(",")]
        else:
            # Fallback for v8.0
            if "ADX_14D" in combo_str and "SHARE_CHG_5D" in combo_str and "PRICE_POSITION_120D" in combo_str:
                nf=len(fin); signs=[1,1,-1,1,-1]; icirs=[0.408,17.911,-4.912,4.760,-2.578]
            else:
                print(f"  SKIP {combo_str[:50]}: no metadata")
                continue

    abs_i=[abs(x) for x in icirs]; tw=sum(abs_i)
    weights=[a/tw for a in abs_i] if tw>0 else [1.0/nf]*nf

    combined=pd.DataFrame(0.0,index=dts,columns=ec)
    valid=True
    for f,s,w in zip(fin,signs,weights):
        if f not in std_a: valid=False; break
        combined=combined.add(s*w*nf*std_a[f],fill_value=0)
    if not valid: continue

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

    ho_daily=daily[daily.index>=pd.Timestamp("2026-01-01")]
    ho_ret=float(np.prod(1+ho_daily.values)-1) if len(ho_daily)>0 else 0

    monthly={}
    for m in ["2026-01","2026-02","2026-03","2026-04","2026-05","2026-06"]:
        md=daily[daily.index.astype(str).str.startswith(m)]
        if len(md)>0: monthly[m]=float(np.prod(1+md.values)-1)

    results.append({
        "combo":combo_str,"nf":nf,"signs":signs,"icirs":[round(x,3) for x in icirs],
        "ho_return":ho_ret,"sharpe":float(sharpe),"mdd":float(mdd),"trades":int(trades),
        "monthly":monthly,"orders":orders,
    })
    print(f"  [{i+1}/{len(survivors)}] {combo_str[:55]}... HO={ho_ret:+.1%} Sh={sharpe:.2f}")

# Pick best
results.sort(key=lambda x: x["ho_return"], reverse=True)
best_ret=results[0]
results.sort(key=lambda x: x["sharpe"], reverse=True)
best_sh=results[0]

print(f"\n=== BEST BY RETURN ===")
print(f"{best_ret['combo']} ({best_ret['nf']}F)")
print(f"HO={best_ret['ho_return']:+.1%} Sharpe={best_ret['sharpe']:.2f} MDD={best_ret['mdd']:.1%}")
print(f"signs={best_ret['signs']} icirs={best_ret['icirs']}")
ms=" | ".join([f"{m[5:]}: {best_ret['monthly'].get(m,0):+.1%}" for m in sorted(best_ret["monthly"].keys())])
print(f"Monthly: {ms}")

print(f"\n=== BEST BY SHARPE ===")
print(f"{best_sh['combo']} ({best_sh['nf']}F)")
print(f"HO={best_sh['ho_return']:+.1%} Sharpe={best_sh['sharpe']:.2f} MDD={best_sh['mdd']:.1%}")
print(f"signs={best_sh['signs']} icirs={best_sh['icirs']}")
ms2=" | ".join([f"{m[5:]}: {best_sh['monthly'].get(m,0):+.1%}" for m in sorted(best_sh["monthly"].keys())])
print(f"Monthly: {ms2}")

# Save to JSON for dashboard
out={"best_return":best_ret,"best_sharpe":best_sh,"all":results}
json.dump(out,open("results/standalone_all_results.json","w"),ensure_ascii=False,indent=2,default=str)
print(f"\nSaved {len(results)} results to results/standalone_all_results.json")
