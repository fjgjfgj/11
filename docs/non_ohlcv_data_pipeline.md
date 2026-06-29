# Non-OHLCV 数据获取方案

## 概述

项目共有 **6 个非 OHLCV 因子**，依赖两类底层数据：基金份额（fund_share）和融资融券（margin）。
所有数据通过 **AkShare** 免费 API 获取，**不依赖 Tushare**。

## 因子与数据源映射

| 因子 | 底层数据 | 数据源 | AkShare API |
|------|----------|--------|-------------|
| `SHARE_CHG_5D` | 基金份额 | 深交所 + 上交所 | `fund_scale_daily_szse()` / `fund_etf_scale_sse()` |
| `SHARE_CHG_10D` | 基金份额 | 同上 | 同上 |
| `SHARE_CHG_20D` | 基金份额 | 同上 | 同上 |
| `SHARE_ACCEL` | 基金份额 | 同上 | 同上（= SHARE_CHG_5D - SHARE_CHG_20D） |
| `MARGIN_CHG_10D` | 融资余额 | 沪深交易所 | `stock_margin_detail_sse()` / `stock_margin_detail_szse()` |
| `MARGIN_BUY_RATIO` | 融资买入额 | 同上 | 同上 |

## 文件结构

```
raw/ETF/
├── fund_share/                          # 49 个 parquet，每只 ETF 一个
│   ├── fund_share_159801.parquet        # columns: trade_date, fd_share
│   ├── fund_share_510300.parquet
│   └── ...
└── margin/
    └── margin_pool43_2020_now.parquet   # 单文件 long format
                                         # columns: trade_date, ts_code, rzye, rzmre, ...
```

## 数据更新

### 全量下载（首次或补全历史）

```bash
uv run python scripts/download_non_ohlcv_data.py
```

该脚本：
1. **深交所 ETF 份额**（159xxx）：`ak.fund_scale_daily_szse(symbol="ETF", start_date=..., end_date=...)`
   - 按年批量获取，一次调用返回当日所有深交所 ETF
   - 过滤到策略池内，分拆保存为 per-ETF parquet

2. **上交所 ETF 份额**（51xxxx）：`ak.fund_etf_scale_sse(date=YYYYMMDD)`
   - 单日快照，无历史批量接口
   - 采样频率：约每 2 周一次（半满月采样）
   - 通过 DataLoader 的 `ffill()` 填补非采样日

3. **融资融券**：`ak.stock_margin_detail_sse(date=...)` + `ak.stock_margin_detail_szse(date=...)`
   - 单日快照，每周采样一次
   - SSE 提供完整字段（rzye, rzmre, rzche, rqyl, rqmcl, rqchl）
   - SZSE 字段较少（rzye, rzmre, rqyl, rqmcl, rqye）
   - 合并保存为单一 parquet 文件

### 增量更新（每日收盘后）

目前暂无自动化增量脚本。推荐做法：

```bash
# 1. 更新 OHLCV（已有 yfinance 方案）
uv run python scripts/download_akshare_daily.py    # yfinance 全量

# 2. 更新非 OHLCV 原始数据
uv run python scripts/download_non_ohlcv_data.py   # AkShare 全量（幂等）

# 3. 预计算非 OHLCV 因子（可选，FactorCache 默认走 inline 路径）
uv run python scripts/precompute_non_ohlcv_factors.py

# 4. 清除缓存（强制重新计算）
rm -rf .cache src/etf_strategy/.cache
```

## 计算链路（运行时）

```
DataLoader.load_fund_share()
  → 读取 raw/ETF/fund_share/fund_share_{code}.parquet
  → reindex(trading_dates).ffill()  # 对齐交易日历 + 前向填充
  
DataLoader.load_margin(field="rzye"|"rzmre")
  → 读取 raw/ETF/margin/margin_pool43_2020_now.parquet
  → pivot 为 ETF × date 矩阵
  → reindex(trading_dates).ffill()

compute_non_ohlcv_factors()
  → SHARE_CHG_XD = (share_panel - share_panel.shift(X)) / share_panel.shift(X).abs()
  → MARGIN_CHG_10D = (rzye - rzye.shift(10)) / rzye.shift(10).abs()
  → MARGIN_BUY_RATIO = rzmre / (close × volume)

FactorCache（默认 inline 路径）
  → 检测 loader ≠ None → 调用 compute_non_ohlcv_factors()
  → reindex 到 OHLCV 因子日期/列维度
  → CrossSectionProcessor.process_all_factors() 标准化
  → 合并到 std_factors dict
```

## 已知限制

1. **上交所份额数据不是日频**：`fund_etf_scale_sse` 基于两周采样 + ffill，极端行情下份额突变可能滞后数日
2. **融资融券非全覆盖**：49 只 ETF 中约 46 只有 margin 数据（豆粕ETF 159985、科创50ETF 588000、科创芯片ETF 588200 无融资标的资格）
3. **AkShare 接口稳定性**：免费接口偶有波动，失败时静默跳过，不阻塞主流程
4. **T+1 延迟**：融资融券数据通常 T+1 日发布（周五数据周六/周一可用）
5. **缓存陷阱**：更新底层 parquet 后必须清除 `.cache/` 和 `src/etf_strategy/.cache/`，否则 FactorCache 和 DataLoader 缓存会返回旧数据

## 数据更新日期

- OHLCV (yfinance): 截至 2026-06-26
- fund_share (AkShare): 截至 2026-06-26
- margin (AkShare): 截至 2026-06-26

更新时间：2026-06-28
