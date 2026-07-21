# 100 技术因子 — 系统存量对照

> 分析 100 个经典技术因子在当前系统中的存在状态、注册名、数据字段及来源表。
>
> 生成时间: 2026-07-21
> 分析方式: 静态源码扫描（`analysis_v2/factors/`）

---

## 统计速览

| 状态 | 数量 |
|:----|:---:|
| ✅ **直接存在** | 30 |
| ✅ **部分存在**（概念相近但参数/定义有差异） | 9 |
| ❌ **不存在** | 61 |

---

## 对照总表

### 1–11: 移动平均线

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 1 | SMA(n) | ✅ | `ma_5/10/20/60/120` (别名 `MA5/MA10...`); `talib_SMA_5/10/20/60` | `technical.py`; `technical_talib.py` | `close` |
| 2 | EMA(n) | ✅ | `ema_10/12/20/26` (别名 `EMA10/EMA12...`); `talib_EMA_12/26` | `technical.py`; `technical_talib.py` | `close` |
| 3 | DEMA | ✅ | `talib_DEMA` | `technical_talib.py` | `close` |
| 4 | TEMA | ✅ | `talib_TEMA` | `technical_talib.py` | `close` |
| 5 | Hull MA | ❌ | — | — | `close` |
| 6 | Adaptive MA (AMA) | ✅ 部分 | `talib_KAMA` (Kaufman); `talib_MAMA` (MESA) | `technical_talib.py` | `close` |
| 7 | Variable MA (VMA) | ✅ 部分 | `qlib_alpha158_VMA*` | `qlib_factors.py` | `close`, `volume` |
| 8 | BullBear MA | ❌ | — | — | `close` |
| 9 | 多周期均线平均 (BBI) | ✅ | `bbic` (BBI/Close 比价, 别名 `BBIC`) | `momentum.py:588` | `close` |
| 10 | 三重均线 | ❌ | — | — | `close` |
| 11 | VWMA | ✅ | `vwma_20` (别名 `VWMA_20`) | `money_flow.py:118` | `close`, `volume` |

### 12–14: MACD 系列

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 12 | MACD | ✅ | `macd` (别名 `MACD`, 含 dif/dea/hist); `talib_MACD/MACDEXT/MACDFIX` | `technical.py:508`; `technical_talib.py` | `close` |
| 13 | 成交量 MACD | ✅ | `vosc` (量能异同, 别名 `VOSC`) | `volume.py:549` | `volume` 或 `turnover_rate` |
| 14 | 零延迟 MACD | ❌ | — | — | `close` |

### 15–21: 随机指标 & RSI

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 15 | KDJ | ✅ | `kdj` (别名 `KDJ`, 含 K/D/J 三列) | `technical.py:604` | `high`, `low`, `close` |
| 16 | 慢速随机 | ✅ | `talib_STOCH` (K/D); `talib_STOCHF` (快) | `technical_talib.py` | `high`, `low`, `close` |
| 17 | RSI(n) | ✅ | `rsi_6/14` (别名 `RSI6/RSI14`); `talib_RSI_6/14/21` | `technical.py:544,574`; `technical_talib.py` | `close` |
| 18 | RSI 累计版 | ❌ | — | — | `close` |
| 19 | RSI 均线平滑 | ❌ | — | — | `close` |
| 20 | RSI 长短偏离 | ❌ | — | — | `close` |
| 21 | 成交量 RSI | ❌ | — | — | `close`, `volume` |

### 22–24: 布林带

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 22 | 布林线 (BOLL) | ✅ | `boll` (别名 `BOLL`, 含上/中/下轨); `talib_BBANDS_20` | `technical.py:641`; `technical_talib.py` | `close` |
| 23 | 布林带宽 | ✅ | `boll_width` (别名 `BOLL_WIDTH`) | `technical.py` | `close` |
| 24 | 布林带宽度 | ✅ | 同上 (4×STD/MA) | `technical.py` | `close` |

### 25: TD 序列

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 25 | 德马克 TD Sequential | ❌ | — | — | `close`, `high`, `low` |

### 26–30: CCI & 威廉 & AR/BR

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 26 | CCI | ✅ | `cci_10/15/20/88`; `talib_CCI_20` | `momentum.py`; `technical_talib.py` | `high`, `low`, `close` |
| 27 | CCI 变体 | ❌ | — | — | `high`, `low`, `close` |
| 28 | 威廉 %R | ✅ | `talib_WILLR_14` | `technical_talib.py` | `high`, `low`, `close` |
| 29 | AR (人气指标) | ✅ 部分 | `cr_20` (CR 中间意愿指标, 同类非精确 AR) | `momentum.py:514` | `high`, `low`, `close` |
| 30 | BR (意愿指标) | ✅ 部分 | `cr_20` (同上, 同类非精确 BR) | `momentum.py:514` | `high`, `low`, `close` |

### 31–42: 动量振荡器

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 31 | 多空力量 (Bull/Bear Power) | ✅ | `bull_power` / `bear_power` (别名 `BULL_POWER`/`BEAR_POWER`) | `momentum.py:653,705` | `high`, `low`, `close` |
| 32 | CMO | ✅ | `talib_CMO_5/10/14/20/21/26/30/50/60` | `technical_talib.py` | `close` |
| 33 | DPO | ❌ | — | — | `close` |
| 34 | Fisher Transform | ❌ | — | — | `high`, `low`, `close` |
| 35 | EMV | ❌ | — | — | `high`, `low`, `volume` |
| 36 | 市场能量 | ❌ | — | — | `turnover_rate` |
| 37 | PSY | ❌ | — | — | `close` |
| 38 | MFI | ✅ | `talib_MFI_14` (别名 `MFI14_TALIB`) | `technical_talib.py` | `high`, `low`, `close`, `volume` |
| 39 | 梅斯线 (MASS) | ✅ | `mass` (别名 `MASS`, N1=9,N2=9,M=25) | `momentum.py:171` | `high`, `low` |
| 40 | TRIX | ✅ | `trix_5/10`; `talib_TRIX_5~60` | `momentum.py`; `technical_talib.py` | `close` |
| 41 | 施图卡振荡 | ❌ | — | — | `high`, `low`, `close` |
| 42 | 终极振荡 (UO) | ❌ | — | — | `high`, `low`, `close` |

### 43–48: 特殊指标

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 43 | 科波指标 (Coppock) | ❌ | — | — | `close` |
| 44 | 知了指标 | ❌ | — | — | 复合 |
| 45 | Demaker | ❌ | — | — | `high`, `low`, `open` |
| 46 | 海龟通道 | ❌ | — | — | `open`, `close` |
| 47 | 阻力支撑比 | ❌ | — | — | 复合 |
| 48 | 九转神奇 (TD9) | ❌ | — | — | `close` |

### 49–50: K 线

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 49 | K 线力量 | ❌ 近似 | 上下影线存在但非 K 线力量 | — | `open`, `high`, `low`, `close` |
| 50 | 上下影线 | ✅ | `upper_shadow_ratio` / `lower_shadow_ratio` / `shadow_imbalance` | `candlestick_shadow.py` | `open`, `high`, `low`, `close` |

### 51–55: 通道

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 51 | APZ | ❌ | — | — | `close` |
| 52 | 环境通道 (Envelope) | ❌ | — | — | `close` |
| 53 | 斐波那契通道 | ❌ | — | — | 价格区间 |
| 54 | 肯通纳通道 (Keltner) | ❌ | — | — | `high`, `low`, `close`, `volume` |
| 55 | 唐奇安通道 (Donchian) | ❌ | — | — | `high`, `low` |

### 56–58: 趋势强度

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 56 | ADX | ✅ | `talib_ADX_14/21`; `talib_ADXR_14/21`; `talib_DX_14/21` | `technical_talib.py` | `high`, `low`, `close` |
| 57 | 一目均衡 (Ichimoku) | ❌ | — | — | `high`, `low`, `close` |
| 58 | 均线标准化变化 | ❌ | — | — | `close` |

### 59: RSI 变体

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 59 | 双重平滑 RSI | ❌ | — | — | `close` |

### 60–68: 价格-MA 偏离

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 60 | 高低收盘价偏离 | ✅ 部分 | `bear_power` = (Low-EMA13)/Close; `bull_power` = (High-EMA13)/Close | `momentum.py:653,705` | `high`, `low`, `close` |
| 61 | 最低价均线偏离 | ✅ 部分 | 同上 bear_power | `momentum.py:653` | `low`, `close` |
| 62 | 最高价均线偏离 | ✅ 部分 | 同上 bull_power | `momentum.py:705` | `high`, `close` |
| 63 | 均线标准化信号 | ❌ | — | — | `close` |
| 64 | 收盘价均线偏离 | ✅ | `bias_5/10/20/60/6/12/24` (别名 `BIAS*`); `MAC5/10/20/60/120` (MA/Close 比, 别名 `mac5/10...`) | `technical.py` | `close` |
| 65 | 位移均线信号 | ❌ | — | — | `close` |
| 66 | 典型价格 EMA 偏离 | ❌ | — | — | `high`, `low`, `close` |
| 67 | 加权中心 EMA 偏离 | ❌ | — | — | `high`, `low`, `close` |
| 68 | 资金趋势因子 | ❌ | — | — | `volume`, `high`, `low`, `close` |

### 69–78: 资金流向 & 量价

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 69 | ADL | ✅ | `talib_AD` (别名 `AD_TALIB`); `talib_ADOSC` | `technical_talib.py` | `high`, `low`, `close`, `volume` |
| 70 | CMF | ✅ | `cmf_20` (别名 `CMF_20`, Chaikin Money Flow) | `money_flow.py:29` | `high`, `low`, `close`, `volume` |
| 71 | 效率比率 (ER) | ❌ | — | — | `close` |
| 72 | 指数平滑偏离 | ❌ | — | — | `close` |
| 73 | 多周期均线差 | ✅ 部分 | `momentum_acceleration` (5-20日动量差); `macdc` (MACD/Close) | `return_derived.py`; `technical.py` | `close` |
| 74 | 四价均线比率 | ❌ | — | — | `open`, `high`, `low`, `close` |
| 75 | 涨跌成交额比 | ❌ | — | — | `close`, `volume` |
| 76 | VPT | ✅ | `single_day_vpt` / `single_day_vpt_6/12` (别名 `VPT`, `VPT6`, `VPT12`) | `momentum.py` | `close`, `volume` |
| 77 | VWAP 布林宽度 | ❌ | — | — | `close`, `volume` |
| 78 | VWAP 偏离 | ✅ 部分 | `price_vwma_ratio` (Close/VWMA-1, 别名 `PRICE_VWMA_RATIO`) | `money_flow.py:147` | `close`, `volume` |

### 79–82: 价格跳跃 & 量价比

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 79 | 价格跳跃 | ❌ | — | — | `close`, `high`, `low` |
| 80 | 力量 RSI | ❌ | — | — | `close`, `volume` |
| 81 | 成交额动量波动 | ❌ | — | — | `amount` |
| 82 | 涨跌幅波动量比 | ❌ | — | — | `close`, `volume` |

### 83: 价格位置

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 83 | 价格位置 EMA | ✅ 部分 | `fifty_two_week_close_rank` (52周排名); `price_1m/3m/1y` | `momentum.py:763,824,876` | `close` |

### 84–86: Coppock 变体

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 84 | Coppock 曲线 | ❌ | — | — | `close` |
| 85 | Coppock ATR | ❌ | — | — | `close`, `high`, `low` |
| 86 | Coppock V3 | ❌ | — | — | 复合 |

### 87–88: 复合 & 机构

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 87 | RC-BBW-ATR 复合 | ❌ | — | — | `close`, `high`, `low` |
| 88 | 主力买入占比 | ❌ | — | — | `volume` + 大单数据 |

### 89–92: 多周期 BB & 穿越

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 89 | 多周期涨跌幅 BB | ❌ | — | — | `close` |
| 90 | 四价越界幅度 | ❌ | — | — | `open`, `high`, `low`, `close` |
| 91 | 高低位置差异 | ❌ | — | — | `high`, `low`, `close` |
| 92 | 双均线嵌套放大 | ❌ | — | — | `close` |

### 93: 跨市场

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 93 | A 股溢价率 | ❌ | — | — | A/H `close`, 汇率 |

### 94–96: 多 MA & 位置

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 94 | 均线多头强度 | ❌ | — | — | `close` |
| 95 | 价格 vs MA60 | ✅ | `MAC60` (别名 `mac60`); `bias_60` | `technical.py` | `close` |
| 96 | 价格通道位置 | ❌ | — | — | `high`, `low`, `close` |

### 97–100: 背离 & 累积

| # | 因子名 | 状态 | 系统注册名 | 文件:行 | 依赖字段 |
|---|--------|:---:|-----------|---------|---------|
| 97 | 量价背离度 | ✅ | `pv_corr_5d/10d/20d` (价量相关系数); `pv_corr_ret_10d` (收益率相关系数) | `cpv.py` | `close`, `volume` |
| 98 | RSI-MACD 背离 | ❌ | — | — | `close` |
| 99 | OBV | ✅ | `talib_OBV` (别名 `OBV_TALIB`); `obv_slope` (5日斜率) | `technical_talib.py`; `money_flow.py:177` | `close`, `volume` |
| 100 | CSI (累积摆动线) | ❌ | — | — | `high`, `low`, `close` |

---

## 数据来源总结

所有 ✅ 现有因子均通过 `self.data_source.get_stock_daily(symbol, end_date, adjust="qfq")` 获取 OHLCV 日线数据，自动路由到以下实际数据源：

| 数据源 | 对应表/函数 | 映射字段 |
|--------|-----------|---------|
| **Tushare** | `pro_bar()` / `pro.daily()` + `pro.adj_factor()` | `open, high, low, close, vol, amount` |
| **AKShare** | `stock_zh_a_hist()` | `开盘, 最高, 最低, 收盘, 成交量, 成交额` |
| **本地存储** | `data_cache/market_data/daily/stock_daily/` (Parquet) | 同上 |

仅 #88（主力买入占比）需要额外 tushare `moneyflow` 表的大单数据；其余因子仅需标准 OHLCV + Volume/Amount。

TA-Lib 注册的因子（`technical_talib.py`）在 TA-Lib 不可用时自动跳过注册，不影响其他因子。

---

## 缺失因子实现优先级建议

| 优先级 | 因子 | 理由 |
|:-----:|------|------|
| P0 | Donchian Channel (#55), Keltner Channel (#54) | 海龟系统基础，回测常用 |
| P1 | Hull MA (#5), Zero-lag MACD (#14) | 低延迟均线，改进版 MACD |
| P1 | PSY (#37), Fisher Transform (#34) | 简单有效的超买超卖指标 |
| P2 | Coppock (#43,84), Ichimoku (#57) | 知名长期买入信号 / 综合云图 |
| P2 | RSI-MACD 背离 (#98) | 经典反转检测模式 |
| P3 | 其余 53 个因子 | 按需实现 |
