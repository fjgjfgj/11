# ETF Rotation Strategy — 架构总览

## 三大块 + 六子系统

```
┌──────────────────────────────────────────────────────────┐
│              三层验证引擎 (Three-Tier Engine)               │
├─────────────┬──────────────────┬────────────────────────┤
│  ① WFO     → │  ② VEC         → │  ③ BT                │
│  因子组合筛选 │  向量化回测       │  事件驱动审计           │
│  ~2分钟     │  ~5分钟          │  ~30-60分钟            │
│  12,597组合  │  Numba JIT内核   │  Backtrader整手约束    │
│  IC门控+评分 │  Top-N精确模拟   │  Ground Truth生产口径   │
└─────────────┴──────────────────┴────────────────────────┘
```

---

## 第一大块 — 策略核心 (src/etf_strategy/core/)

**「大脑」** — 23 个因子的计算、筛选、排序、交易决策

| 文件 | 功能 |
|------|------|
| `data_loader.py` | 从 Parquet 加载 OHLCV 日线数据 (~5年) |
| `precise_factor_library_v2.py` | **23 个精选因子**逐日计算 (ADX, RSI, 动量, 资金流...) |
| `factor_registry.py` | **44 个因子元数据**注册表 |
| `cross_section_processor.py` | **横截面标准化** — 每天对 49 只 ETF 做截面排名 |
| `combo_wfo_optimizer.py` | **组合 WFO 优化器** — 12,597 组合中挑最优 |
| `ic_calculator_numba.py` | IC (信息系数) 计算，Numba 加速 |
| `hysteresis.py` | **迟滞状态机** — `@njit`，控制换仓频率 |
| `frozen_params.py` | **冻结参数系统** — 防配置漂移 |
| `regime_detector.py` | **波动率门控** — 动态仓位调节 |
| `cost_model.py` | **分市场成本模型** (A股2bp, QDII 5bp) |
| `execution_model.py` | **T+1 执行模型** |
| `market_timing.py` | 轻量择时 |
| `factor_buckets.py` | 因子分桶分析 |
| `factor_cache.py` | 因子缓存 |
| `data_contract.py` | 数据格式校验 |
| `etf_pool_mapper.py` | 49 只 ETF 代码映射 |

**utils/** 子模块:
- `rebalance.py` — 统一调仓日程 (防前视)
- `position_sizing.py` — 仓位计算
- `run_meta.py` — 运行元数据

**factor_mining/** 子模块:
- `discovery.py` / `prefilter.py` / `quality.py` / `selection.py` / `registry.py` / `vec_integration.py`

---

## 第二大块 — 运行入口 + 脚本

| 文件 | 作用 |
|------|------|
| `run_combo_wfo.py` | WFO 筛选入口 |
| `run_robust_combo_wfo.py` | 鲁棒版 WFO |

**scripts/** 可执行脚本:

| 脚本 | 作用 |
|------|------|
| `run_full_pipeline.py` | **一键全流程** — WFO → VEC → BT → Rolling → Holdout |
| `batch_vec_backtest.py` | 批量 VEC 回测 (Numba JIT) |
| `batch_bt_backtest.py` | 批量 BT 审计 (Backtrader) |
| `generate_today_signal.py` | **每日盘中信号** — 有状态，跨日持久化 |
| `update_daily_from_qmt_bridge.py` | 从 QMT 更新每日数据 |
| `precompute_non_ohlcv_factors.py` | 预计算非 OHLCV 因子 |

---

## 第三大块 — 审计引擎 + GPU 加速

**Backtrader 审计 (auditor/)**
- `core/engine.py` — 策略引擎，整手约束 + 真实资金限制
- `runners/parallel_audit.py` — 并行审计

**GPU 加速 (gpu/)**
- `ic_calculator_cupy.py` — CuPy GPU IC 计算
- `ic_calculator_torch.py` — PyTorch GPU IC 计算
- `vec_gpu_batch.py` — GPU 版 VEC 批量回测

---

## 执行流程

```
原始数据 (Parquet)
    ↓
data_loader 加载 → 49 只 ETF 日线
    ↓
precise_factor_library_v2 → 逐日算 23 个因子
    ↓
cross_section_processor → 截面排名 / 标准化
    ↓
┌─ WFO ────────────────────────┐
│ IC 门控 (≥0.05 才进)          │
│ 12,597 组合逐个评分 → Top-N   │
└────────┬──────────────────────┘
         ↓
┌─ VEC ────────────────────────┐
│ Numba JIT 向量化回测          │
│ 含迟滞 + 波动率门控           │
│ float 份额模拟                │
└────────┬──────────────────────┘
         ↓
┌─ BT ─────────────────────────┐
│ Backtrader 事件驱动           │
│ 整数手 + 资金限制             │
│ Ground Truth 生产口径         │
└────────┬──────────────────────┘
         ↓
┌─ 三重验证 ───────────────────┐
│ Train + Rolling + Holdout    │
│ gap < 2pp 才算 clean seal    │
└──────────────────────────────┘
         ↓
   封版 → sealed_strategies/v8.0/
         ↓
   每日 → generate_today_signal.py
         (有状态，持仓跨日持久化)
```

---

## 设计哲学

**执行设计 > 信号质量**

- 同一信号，执行优化 +11.8% → **+42.7%** (回报乘数 3.6x)
- 换不同信号只提升 1.25x
- 因子空间已饱和 (PC1=59.8%, 有效维度 5/17)

精力花在: **迟滞控制、波动率门控、冻结参数、三层验证对齐**
而不是挖更多因子。

---

## 生产参数 (v8.0)

| 参数 | 值 | 说明 |
|------|-----|------|
| FREQ | 5 | 每 5 交易日调仓 |
| POS_SIZE | 2 | 同时持有 2 只 ETF |
| COMMISSION | 0.0002 | 手续费 2bp |
| LOOKBACK | 252 | 回看窗口 1 年 |
| delta_rank | 0.10 | 迟滞 rank01 差值门槛 |
| min_hold_days | 9 | 最小持仓天数 |
| ETF 池 | 49 只 | 41 A股 + 8 QDII (仅监控) |
| Regime Gate | ON | 波动率模式 |

**当前选中的策略 (v8.0):**
- 主力 `composite_1`: `ADX_14D + BREAKOUT_20D + MARGIN_BUY_RATIO + PRICE_POSITION_120D + SHARE_CHG_5D` (5因子)
- 回退 `core_4f`: `MARGIN_CHG_10D + PRICE_POSITION_120D + SHARE_CHG_20D + SLOPE_20D` (4因子)

---

## 实盘表现

上线 2025-12-18 | 前 6 周:
- 累计收益: **+6.37%** (+49,178 CNY)
- 交易次数: 22 笔
- 胜率: **83.3%**
- 盈亏比: 2.33
