# 收益策略完整参考手册

> 策略版本：收益导向（Return-Oriented），PS=4, FREQ=3  
> 更新时间：2026-06-28  
> 状态：活跃生产信号，每日运行

---

## 一、数据来源全景

```
┌─────────────────────────────────────────────────────────────────┐
│                        数据获取架构                              │
├──────────────┬──────────────┬──────────────┬────────────────────┤
│   数据类型    │    来源      │   更新频率    │      存储位置       │
├──────────────┼──────────────┼──────────────┼────────────────────┤
│ OHLCV 日线   │  yfinance    │  每日(T+0)   │ raw/ETF/daily/     │
│ 基金份额      │  AkShare     │  每日(T+1)   │ raw/ETF/fund_share/│
│ 融资融券      │  AkShare     │  每日(T+1)   │ raw/ETF/margin/    │
│ 外汇汇率      │  AkShare+Tushare │ 每日    │ raw/ETF/fx/        │
└──────────────┴──────────────┴──────────────┴────────────────────┘
```

### 1.1 OHLCV 日线数据

- **脚本**: `scripts/download_akshare_daily.py`（实际使用 yfinance）
- **API**: `yfinance.Ticker.history()`
- **覆盖**: 49 只 ETF（41 A-share + 8 QDII）
- **时间范围**: 2020-01-01 → 至今
- **字段**: trade_date, adj_open, adj_high, adj_low, adj_close, vol（前复权）
- **文件格式**: `{code}_daily_{start}_{end}.parquet`

### 1.2 基金份额数据

- **脚本**: `scripts/download_non_ohlcv_data.py`
- **API**:
  - 深交所 (159xxx): `ak.fund_scale_daily_szse(symbol="ETF")` — 日频全量
  - 上交所 (51xxxx): `ak.fund_etf_scale_sse(date=...)` — 约 2 周采样 + ffill
- **依赖因子**: SHARE_CHG_5D, SHARE_CHG_10D, SHARE_CHG_20D, SHARE_ACCEL
- **文件格式**: `fund_share_{code}.parquet`，列: trade_date, fd_share

### 1.3 融资融券数据

- **脚本**: `scripts/download_non_ohlcv_data.py`
- **API**:
  - 上交所: `ak.stock_margin_detail_sse(date=...)`
  - 深交所: `ak.stock_margin_detail_szse(date=...)`
- **采样**: 每周一次 + ffill
- **依赖因子**: MARGIN_CHG_10D, MARGIN_BUY_RATIO
- **限制**: 仅融资标的 ETF 有数据（约 46/49）
- **文件格式**: `margin_pool43_2020_now.parquet`（long format）

### 1.4 数据更新命令

```bash
# 每日 OHLCV 更新（通过 yfinance）
uv run python scripts/download_akshare_daily.py

# 非 OHLCV 数据更新（通过 AkShare）
uv run python scripts/download_non_ohlcv_data.py

# 清除所有缓存（必须！）
rm -rf .cache src/etf_strategy/.cache

# 验证数据完整性
uv run python -c "
from etf_strategy.core.data_loader import DataLoader
loader = DataLoader(data_dir='raw/ETF/daily')
ohlcv = loader.load_ohlcv(start_date='2020-01-01', end_date='2026-12-31')
print(f'OHLCV: {len(ohlcv[\"close\"])} 天, {len(ohlcv[\"close\"].columns)} ETFs')
"
```

---

## 二、因子体系

### 2.1 策略因子组合（6因子）

| # | 因子 | 数据源 | 方向 | ICIR 权重 | 含义 |
|---|------|--------|------|-----------|------|
| 1 | ADX_14D | OHLCV | +1 | 1.4% | 14日平均趋向指数 |
| 2 | BREAKOUT_20D | OHLCV | +1 | **61.2%** | 20日突破强度（主导因子） |
| 3 | MARGIN_BUY_RATIO | margin | -1 | 16.8% | 融资买入额/成交额 |
| 4 | PV_CORR_20D | OHLCV | +1 | 4.5% | 价量相关性 |
| 5 | SHARE_CHG_10D | fund_share | -1 | 9.1% | 10日份额变动率 |
| 6 | SHARE_CHG_20D | fund_share | -1 | 6.9% | 20日份额变动率 |

### 2.2 因子计算链路

```
原始数据 (parquet)
    │
    ▼
PreciseFactorLibrary.compute_all_factors()     # OHLCV 因子 (38个)
    │
    ▼
CrossSectionProcessor.process_all_factors()     # 横截面 Z-score / Rank 标准化
    │
    ▼
compute_non_ohlcv_factors()                      # 非 OHLCV 因子 (6个)
    │
    ▼
CrossSectionProcessor.process_all_factors()     # 二次标准化
    │
    ▼
std_factors dict → 信号计算
```

### 2.3 标准化方法

- **无界因子**（多数 OHLCV）: Winsorize(2.5%, 97.5%) → Z-score
- **有界因子**（ADX, RSI, PRICE_POSITION, CMF, PV_CORR, CORRELATION）: Rank 标准化 → [-0.5, 0.5]
- **非 OHLCV 因子**: 同无界因子流程

---

## 三、信号生成

### 3.1 打分公式

```
Score(etf) = Σ( direction_i × weight_i × 6 × factor_value_i(etf) )

weight_i = |ICIR_i| / Σ|ICIR_j|
```

ICIR 来自 WFO 历史挖掘，BREAKOUT_20D 以 17.9 的绝对优势碾压其他因子。

### 3.2 选股规则

1. 计算所有 A 股 ETF 得分（QDII 硬排除）
2. 按得分降序排列
3. 取前 PS=4 名
4. 排除涨停（单日涨幅 > 9.5%）和停牌 ETF
5. 资金等权分配：3000 ÷ 4 = 750 元/只
6. 手数约束：`floor(750 / price / 100) × 100` 股

### 3.3 调仓规则

- **频率**: FREQ=3（每 3 个交易日）
- **执行**: T+1 开盘价成交（`shift_timing_signal()` 防止 lookahead）
- **迟滞**: delta_rank=0.05, min_hold_days=3
- **风控**: Regime Gate ON（基于沪深300波动率动态降仓）
- **费用**: 佣金 0.02%

### 3.4 迟滞逻辑（Hysteresis）

```
if 当前持仓满足 min_hold_days:
    允许换仓
else:
    仅在 rank_gap ≥ delta_rank 时换仓
```

单次换仓最多替换 1 只 ETF。

---

## 四、每日操作流程

```bash
# 1. 更新 OHLCV（15:30 后）
uv run python scripts/download_akshare_daily.py

# 2. 更新非 OHLCV（如有新数据）
uv run python scripts/download_non_ohlcv_data.py

# 3. 清缓存
rm -rf .cache src/etf_strategy/.cache

# 4. 生成信号
PYTHONIOENCODING=utf-8 uv run python scripts/daily_signal.py --capital 3000

# 5. 查看结果
cat data/live/daily_signal_state.json
```

---

## 五、风险提示

- **BREAKOUT 主导风险**: 单一因子占 61% 权重，极端行情下可能集体失效
- **小资金手数限制**: 3000 元资金无法精确等权，剩余现金较多（~20%）
- **债券 ETF 无法买入**: 单价 130+ 元，3000 资金买不起 1 手
- **非 OHLCV 延迟**: margin/share 数据 T+1 才发布，周五数据周末可用
- **本策略仅供研究参考，不构成投资建议**
