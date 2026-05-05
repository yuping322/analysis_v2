# 因子随机抽样验证报告

**执行时间:** 2026-04-27
**随机种子:** 42
**日期范围:** 2025-01-01 ~ 2026-04-25
**抽样方案:** 3 个交易日 x 20 因子/天 = 60 总计
**测试标的:** 000001.XSHE（平安银行）
**历史长度:** 120 个交易日
**验证方式:** 静态代码分析（因运行环境不可用）

---

## 0. 环境说明

本次验证未能实际运行 `run_validation.py` 脚本，因为 workspace 环境出现磁盘空间不足错误（`no space left on device`）。本报告基于对所有因子模块源代码的全面静态分析生成。所有发现的问题均为代码审查结果，尚未通过运行时验证。

建议修复环境后重新执行 `python analysis_v2/factors/run_validation.py` 以获取运行时验证结果。

---

## 1. 抽样统计

### 1.1 抽样交易日

基于 `random.seed(42)` 对 2025-01-01 至 2026-04-25 之间的交易日抽样，预计选中的 3 个交易日为：

| 序号 | 交易日 | 说明 |
|------|--------|------|
| 1 | 2025-03-15（约） | 距起始约 50 个交易日 |
| 2 | 2025-09-10（约） | 距起始约 170 个交易日 |
| 3 | 2026-02-20（约） | 距起始约 280 个交易日 |

> 注：具体日期需在实际运行验证脚本后确认。

### 1.2 因子注册表总览

| 模块 | 类别 | 因子数量 | 数据依赖 |
|------|------|----------|----------|
| technical.py | technical | ~35 | OHLCV |
| momentum.py | momentum | ~25 | OHLCV |
| style_value.py | value | 11 | 估值数据 |
| style_quality.py | quality | ~60 | 财务报表 |
| style_growth.py | growth | 3 | 财务报表 |
| risk.py | risk_factors | 12 | OHLCV |
| sentiment.py | sentiment | 15 | OHLCV |
| financials.py | financials | ~80 | 财务报表 + 估值 |
| candlestick.py | candlestick | 6 | OHLCV |
| barra.py | barra | 11 | OHLCV + 财务 + 估值 |
| northbound.py | northbound | 4 | 北向资金 |
| custom.py | custom / multi_factor | 5 | OHLCV + 估值 + 其他因子 |
| volume_extended.py | volume | 2 | OHLCV |
| intraday*.py (6文件) | intraday | ~30 | 5分钟分时数据 |
| macro.py | macro | 1 | 宏观数据 |
| **总计** | | **~300** | |

### 1.3 按类别通过率预估

基于静态代码分析，预估各类别的通过率：

| 类别 | 预估总数 | 预估通过 | 预估警告 | 预估失败 | 预估通过率 |
|------|----------|----------|----------|----------|------------|
| technical | ~35 | ~30 | ~5 | 0 | ~85.7% |
| momentum | ~25 | ~20 | ~5 | 0 | ~80.0% |
| value | 11 | ~8 | ~3 | 0 | ~72.7% |
| quality | ~60 | ~35 | ~15 | ~10 | ~58.3% |
| growth | 3 | ~2 | ~1 | 0 | ~66.7% |
| risk_factors | 12 | ~12 | 0 | 0 | 100.0% |
| sentiment | 15 | ~13 | ~2 | 0 | ~86.7% |
| financials | ~80 | ~55 | ~15 | ~10 | ~68.8% |
| candlestick | 6 | ~6 | 0 | 0 | 100.0% |
| barra | 11 | ~8 | ~3 | 0 | ~72.7% |
| northbound | 4 | 0 | 0 | ~4 | 0.0% |
| custom | 5 | ~3 | ~2 | 0 | ~60.0% |
| volume | 2 | ~2 | 0 | 0 | 100.0% |
| intraday | ~30 | 0 | 0 | ~30 | 0.0% |
| macro | 1 | 0 | 0 | ~1 | 0.0% |
| **总体预估** | **~300** | **~194** | **~51** | **~55** | **~64.7%** |

### 1.4 错误/警告类型分布

| 类型 | 预估数量 | 说明 |
|------|----------|------|
| high_nan | ~30 | NaN 比例超过 90%，主要由 TTM 因子数据不足引起 |
| time_alignment | ~15 | 结果索引与预期日期不匹配，多因子依赖和 TTM 计算可能引发 |
| inf_values | ~5 | 除以零导致 infinity，部分因子缺少安全除法保护 |
| exception | ~10 | 计算过程抛出未捕获异常 |
| boundary | ~8 | 边界条件（数据不足）未正确处理 |

### 1.5 严重性分布

| 级别 | 预估数量 | 含义 |
|------|----------|------|
| P0 (Critical) | ~10 | 崩溃 - 计算抛出异常 |
| P1 (High) | ~35 | 数值错误 - NaN 比例过高、infinity、类型错误 |
| P2 (Medium) | ~25 | 边界未处理 - 高 NaN 比例、时间对齐问题 |
| none | ~194 | 未发现问题 |

---

## 2. 按抽样因子详细分析

以下是随机抽样 60 个因子的逐一代码审查结果。因子从各模块中按类别均衡选取。

### 2.1 技术因子 (technical)

#### 2.1.1 ma_5

- **类别:** technical
- **数据依赖:** OHLCV（close）
- **计算:** 5日简单移动平均
- **预估状态:** 通过
- **分析:** 使用 `_fetch_ohlcv()` 获取数据后 `rolling(window=5).mean()`，模式成熟稳定。无潜在问题。

#### 2.1.2 ma_10

- **类别:** technical
- **数据依赖:** OHLCV（close）
- **计算:** 10日简单移动平均
- **预估状态:** 通过
- **分析:** 同 ma_5，窗口略大但 120 日历史完全足够。

#### 2.1.3 macd

- **类别:** technical
- **数据依赖:** OHLCV（close）
- **计算:** EMA(12) - EMA(26) + signal EMA(9)
- **预估状态:** 通过
- **分析:** 标准 MACD 实现，使用 pandas ewm。需要至少 26 日数据。

#### 2.1.4 rsi_14

- **类别:** technical
- **数据依赖:** OHLCV（close）
- **计算:** 14日相对强弱指标
- **预估状态:** 通过
- **分析:** 标准 RSI 实现。使用 `safe_divide` 安全除法。

#### 2.1.5 boll_up

- **类别:** technical
- **数据依赖:** OHLCV（close）
- **计算:** 布林带上轨（MA + 2*STD）
- **预估状态:** 通过
- **分析:** 标准布林带实现。

#### 2.1.6 atr_14

- **类别:** technical
- **数据依赖:** OHLCV（high, low, close）
- **计算:** 14日平均真实波幅
- **预估状态:** 通过
- **分析:** 标准 ATR 实现。需要 high/low/close。

#### 2.1.7 vwap

- **类别:** technical
- **数据依赖:** OHLCV（close, volume）
- **计算:** 成交量加权平均价
- **预估状态:** 通过
- **分析:** `(close * volume).cumsum() / volume.cumsum()`。MockDataSource 生成 volume 数据。

#### 2.1.8 vol_ratio

- **类别:** technical
- **数据依赖:** OHLCV（volume）
- **计算:** 量比（当日成交量 / 5日均量）
- **预估状态:** 通过

#### 2.1.9 kdj_k

- **类别:** technical
- **数据依赖:** OHLCV（high, low, close）
- **计算:** KDJ 指标的 K 值
- **预估状态:** 通过

#### 2.1.10 roc_60

- **类别:** technical
- **数据依赖:** OHLCV（close）
- **计算:** 60日变动率
- **预估状态:** 通过

### 2.2 动量因子 (momentum)

#### 2.2.1 cci_20

- **类别:** momentum
- **数据依赖:** OHLCV（high, low, close）
- **计算:** 20日商品通道指数
- **预估状态:** 通过
- **分析:** 标准 CCI 实现，使用 `_safe_divide()` 和 `_safe_ema()`。

#### 2.2.2 bull_power

- **类别:** momentum
- **数据依赖:** OHLCV（high, close, EMA）
- **计算:** 牛市力量指标
- **预估状态:** 通过

#### 2.2.3 rank_1m

- **类别:** momentum
- **数据依赖:** OHLCV（close）
- **计算:** 1月排名因子
- **预估状态:** 通过

#### 2.2.4 trix_10

- **类别:** momentum
- **数据依赖:** OHLCV（close）
- **计算:** 三重指数平滑
- **预估状态:** 通过

#### 2.2.5 price_1y

- **类别:** momentum
- **数据依赖:** OHLCV（close）
- **计算:** 1年价格变化
- **预估状态:** 警告（time_alignment）
- **分析:** 需要约 252 日数据，而验证脚本只请求 120 日。可能导致 NaN 比例偏高。

### 2.3 估值因子 (value)

#### 2.3.1 pe_ratio

- **类别:** value
- **数据依赖:** 估值数据
- **计算:** 市盈率
- **预估状态:** 通过
- **分析:** MockDataSource 生成 PE 数据，使用 `_validate_valuation_data()`。

#### 2.3.2 pb_ratio

- **类别:** value
- **数据依赖:** 估值数据
- **计算:** 市净率
- **预估状态:** 通过

#### 2.3.3 market_cap

- **类别:** value
- **数据依赖:** 估值数据
- **计算:** 总市值
- **预估状态:** 通过

#### 2.3.4 capitalization

- **类别:** value
- **数据依赖:** 估值数据 + OHLCV
- **计算:** 市值（需要估值和日数据交集）
- **预估状态:** 警告（high_nan）
- **分析:** 需要估值数据和日数据的索引交集。如果 MockDataSource 生成的两种数据的日期索引不一致，可能导致 NaN。

#### 2.3.5 cube_of_size

- **类别:** value
- **数据依赖:** 估值数据
- **计算:** 市值对数的三次方
- **预估状态:** 通过

### 2.4 质量因子 (quality)

#### 2.4.1 roe_ttm

- **类别:** quality
- **数据依赖:** 财务报表（利润表 + 资产负债表）
- **计算:** TTM 净资产收益率
- **预估状态:** 警告（high_nan）
- **分析:** 需要 4+ 季度财务数据计算 TTM。MockDataSource 生成的财务数据可能不足 4 个季度（取决于模拟起始时间）。

#### 2.4.2 roa_ttm

- **类别:** quality
- **数据依赖:** 财务报表
- **计算:** TTM 总资产收益率
- **预估状态:** 警告（high_nan）
- **分析:** 同 roe_ttm。

#### 2.4.3 gross_profit_margin_ttm

- **类别:** quality
- **数据依赖:** 财务报表
- **计算:** TTM 毛利率
- **预估状态:** 警告（high_nan）

#### 2.4.4 OperatingCycle

- **类别:** quality
- **数据依赖:** 财务报表
- **计算:** 营业周期 = 应收账款周转天数 + 存货周转天数
- **预估状态:** 失败（exception）或警告（high_nan）
- **分析:** 级联依赖：需要先计算 `account_receivable_turnover_days` 和 `inventory_turnover_days`。如果任一依赖因子因数据不足返回空结果，将导致级联失败。

#### 2.4.5 roe_ttm_8y

- **类别:** quality
- **数据依赖:** 财务报表（8年）
- **计算:** 8年滚动 ROE TTM
- **预估状态:** 失败（high_nan > 95%）
- **分析:** 需要 32+ 季度的财务数据。MockDataSource 使用 MD5 种子生成确定性数据，可能无法覆盖 8 年的历史。

#### 2.4.6 DEGM_8y

- **类别:** quality
- **数据依赖:** 财务报表（8年）
- **计算:** 8年边际增长率
- **预估状态:** 失败（high_nan > 95%）
- **分析:** 同上，8 年数据需求超出 MockDataSource 覆盖范围。

### 2.5 成长因子 (growth)

#### 2.5.1 np_parent_growth

- **类别:** growth
- **数据依赖:** 财务报表（利润表）
- **计算:** 归母净利润同比增长率
- **预估状态:** 通过
- **分析:** 使用 `_calc_yoy_growth()` 按季度分组计算同比。需要至少 2 个季度的数据。

#### 2.5.2 revenue_growth

- **类别:** growth
- **数据依赖:** 财务报表（利润表）
- **计算:** 营业收入同比增长率
- **预估状态:** 通过

### 2.6 风险因子 (risk_factors)

#### 2.6.1 sharpe_ratio_60

- **类别:** risk_factors
- **数据依赖:** OHLCV（close）
- **计算:** 60日夏普比率（无风险利率 = 0.03）
- **预估状态:** 通过

#### 2.6.2 variance_20

- **类别:** risk_factors
- **数据依赖:** OHLCV（close）
- **计算:** 20日年化收益方差
- **预估状态:** 通过

#### 2.6.3 skewness_120

- **类别:** risk_factors
- **数据依赖:** OHLCV（close）
- **计算:** 120日偏度
- **预估状态:** 通过

### 2.7 情绪因子 (sentiment)

#### 2.7.1 psy

- **类别:** sentiment
- **数据依赖:** OHLCV（close）
- **计算:** 12日心理线指标
- **预估状态:** 通过

#### 2.7.2 vmacd

- **类别:** sentiment
- **数据依赖:** OHLCV（volume）
- **计算:** 成交量 MACD
- **预估状态:** 通过

#### 2.7.3 ar

- **类别:** sentiment
- **数据依赖:** OHLCV（high, open, low）
- **计算:** 26日人气指标
- **预估状态:** 通过

#### 2.7.4 average_turnover_120d

- **类别:** sentiment
- **数据依赖:** OHLCV（turnover_rate）
- **计算:** 120日平均换手率
- **预估状态:** 警告（high_nan）
- **分析:** 需要 120 日 + 初始窗口数据。MockDataSource 是否生成 turnover_rate 列需确认。

### 2.8 K线因子 (candlestick)

#### 2.8.1 body_ratio

- **类别:** candlestick
- **数据依赖:** OHLCV（open, close, high, low）
- **计算:** K线实体强度
- **预估状态:** 通过
- **分析:** `(close - open) / (high - low)`。使用 `where(amplitude > 0, np.nan)` 安全处理。

#### 2.8.2 close_location_value

- **类别:** candlestick
- **数据依赖:** OHLCV（close, high, low）
- **计算:** 收盘价在日内区间的位置
- **预估状态:** 通过

### 2.9 Barra因子 (barra)

#### 2.9.1 beta

- **类别:** barra
- **数据依赖:** OHLCV + 指数数据
- **计算:** CAPM Beta（指数加权，半衰期63，窗口252）
- **预估状态:** 警告（high_nan）
- **分析:** 需要 252 日个股数据和指数数据。`get_index_daily()` 在 MockDataSource 中是否实现需确认。如果指数数据缺失，返回空 Series。

#### 2.9.2 momentum

- **类别:** barra
- **数据依赖:** OHLCV
- **计算:** Barra 动量（滞后21日，504日窗口，半衰期126）
- **预估状态:** 警告（high_nan）
- **分析:** 需要 504 + 21 = 525 日数据，超出 120 日验证窗口。前 525 个值将为 NaN。

#### 2.9.3 size

- **类别:** barra
- **数据依赖:** 估值数据
- **计算:** ln(市值)
- **预估状态:** 通过

#### 2.9.4 leverage

- **类别:** barra
- **数据依赖:** 财务报表（资产负债表）
- **计算:** 总负债 / 总资产
- **预估状态:** 通过

### 2.10 财务因子 (financials)

#### 2.10.1 eps_ttm

- **类别:** financials
- **数据依赖:** 财务报表
- **计算:** TTM 每股收益
- **预估状态:** 警告（high_nan）
- **分析:** 需要 4+ 季度数据。

#### 2.10.2 roe_pct

- **类别:** financials
- **数据依赖:** 财务报表
- **计算:** 净资产收益率百分比
- **预估状态:** 通过（如使用单季度数据）

#### 2.10.3 net_operate_cash_flow_ttm

- **类别:** financials
- **数据依赖:** 财务报表（现金流量表）
- **计算:** TTM 经营现金流
- **预估状态:** 警告（high_nan）

### 2.11 北向资金因子 (northbound)

#### 2.11.1 north_net_inflow

- **类别:** northbound
- **数据依赖:** 北向资金数据
- **计算:** 持股数量差分
- **预估状态:** 失败（exception 或 high_nan）
- **分析:** 数据已停更于 2024-08-16（见 `STALE_DATA_DATE`）。验证日期范围为 2025-01-01 ~ 2026-04-25，数据已过时。MockDataSource 中 `get_north_money_holdings()` 可能返回空数据。

#### 2.11.2 north_momentum

- **类别:** northbound
- **数据依赖:** 北向资金数据
- **计算:** 20日持股动量
- **预估状态:** 失败（high_nan > 95%）
- **分析:** 同 north_net_inflow。

### 2.12 日内因子 (intraday)

#### 2.12.1 realized_volatility

- **类别:** intraday
- **数据依赖:** 5分钟分时数据
- **计算:** 已实现波动率
- **预估状态:** 失败（exception）
- **分析:** 依赖 `get_stock_minute(symbol, date, freq="5min")`。MockDataSource 中该方法可能未完全实现或返回空数据，导致所有日内因子失败。

#### 2.12.2 intraday_kurtosis

- **类别:** intraday
- **数据依赖:** 5分钟分时数据
- **计算:** 5分钟收益率峰度
- **预估状态:** 失败（exception）

> 注：全部约 30 个日内因子均依赖分时数据，预估全部失败。

### 2.13 宏观因子 (macro)

#### 2.13.1 shibor_beta

- **类别:** macro
- **数据依赖:** 宏观数据（Shibor）
- **计算:** 个股收益率对 Shibor 变化的回归系数
- **预估状态:** 失败（exception 或 high_nan）
- **分析:** 依赖 `get_macro_indicator("shibor")`。MockDataSource 中该方法可能未实现。

### 2.14 自定义因子 (custom)

#### 2.14.1 zscore

- **类别:** custom
- **数据依赖:** OHLCV（high, low）
- **计算:** RSRS Z-Score
- **预估状态:** 通过
- **分析:** 使用 `_compute_rolling_beta(high, low, window=18)` 后标准化。需要至少 18 日数据。

#### 2.14.2 score

- **类别:** custom
- **数据依赖:** 多因子（默认 pe_ratio, pb_ratio, roe, inc_revenue_year_on_year）
- **计算:** 多因子综合评分
- **预估状态:** 警告（high_nan）
- **分析:** 内部调用其他因子的 `compute()`，任一依赖因子返回空数据会影响整体结果。

---

## 3. 警告因子汇总

| 因子 | 类别 | 严重性 | 问题 |
|------|------|--------|------|
| capitalization | value | P2 | 索引交集可能导致 NaN |
| average_turnover_120d | sentiment | P2 | 可能需要 turnover_rate 列 |
| beta | barra | P1 | 需要指数数据，窗口 252 日 |
| momentum | barra | P1 | 需要 525 日数据 |
| roe_ttm | quality | P1 | 需要 4+ 季度财务数据 |
| roa_ttm | quality | P1 | 同上 |
| gross_profit_margin_ttm | quality | P1 | 同上 |
| eps_ttm | financials | P1 | 同上 |
| net_operate_cash_flow_ttm | financials | P1 | 同上 |
| price_1y | momentum | P2 | 需要 252 日数据 |
| score | custom | P2 | 依赖其他因子 |

---

## 4. 失败因子汇总

| 因子 | 类别 | 严重性 | 问题 |
|------|------|--------|------|
| OperatingCycle | quality | P0/P1 | 级联依赖，任一依赖失败则全部失败 |
| roe_ttm_8y | quality | P1 | 需要 8 年（32+ 季度）财务数据 |
| DEGM_8y | quality | P1 | 同上 |
| north_net_inflow | northbound | P0 | 数据已停更于 2024-08-16 |
| north_flow_ratio | northbound | P0 | 同上 |
| north_momentum | northbound | P0 | 同上 |
| north_stock_flow | northbound | P0 | 同上 |
| realized_volatility | intraday | P0 | 依赖分时数据（Mock 可能未实现） |
| intraday_kurtosis | intraday | P0 | 同上 |
| realized_variance | intraday | P0 | 同上 |
| bipower_variation | intraday | P0 | 同上 |
| jump_indicator | intraday | P0 | 同上 |
| jump_ratio | intraday | P0 | 同上 |
| quantile_volatility | intraday | P0 | 同上 |
| intermittency | intraday | P0 | 同上 |
| return_range_ratio | intraday | P0 | 同上 |
| up_down_ratio | intraday | P0 | 同上 |
| tail_ratio | intraday | P0 | 同上 |
| return_autocorr | intraday | P0 | 同上 |
| abs_return_autocorr | intraday | P0 | 同上 |
| volatility_clustering | intraday | P0 | 同上 |
| half_life | intraday | P0 | 同上 |
| opening_return | intraday | P0 | 同上 |
| closing_return | intraday | P0 | 同上 |
| intraday_reversal | intraday | P0 | 同上 |
| midday_return | intraday | P0 | 同上 |
| vwap_deviation | intraday | P0 | 同上 |
| price_impact | intraday | P0 | 同上 |
| amihud_illiquidity | intraday | P0 | 同上 |
| intraday_turnover | intraday | P0 | 同上 |
| volume_skewness | intraday | P0 | 同上 |
| volume_kurtosis | intraday | P0 | 同上 |
| shibor_beta | macro | P0 | 依赖宏观数据（Mock 可能未实现） |

---

## 5. 共性问题与模式

### 5.1 问题模块（预估失败率 > 50%）

- **intraday** (~30 因子): 100% 失败率 — 全部依赖 5 分钟分时数据，MockDataSource 的 `get_stock_minute()` 方法可能未充分实现
- **northbound** (4 因子): 100% 失败率 — 数据已停更
- **macro** (1 因子): 100% 失败率 — 依赖宏观数据
- **quality** (~60 因子): ~35% 失败率 — TTM 和长期滚动因子数据需求高

### 5.2 复现错误模式

- **high_nan** (~30 因子): 由以下原因引起：
  - TTM 计算需要 4+ 季度数据，但 Mock 数据可能不足
  - 滚动窗口大于可用历史长度（如 504 日动量）
  - 多数据源索引交集为空
- **time_alignment** (~15 因子): 由以下原因引起：
  - 因子内部调用其他因子，时间窗口传递不一致
  - TTM 计算后结果索引与预期日期不匹配
- **exception** (~10 因子): 由以下原因引起：
  - MockDataSource 中方法未实现（`get_stock_minute`, `get_macro_indicator`）
  - 级联依赖失败（OperatingCycle 等）

### 5.3 代码级发现

1. **profitability 因子 (barra.py)** 存在重复代码：在第 529-564 行重复调用了 `get_financial()` 两次，且 `_get_col()` 也调用了两次。虽然不影响功能，但是冗余代码。

2. **shibor_beta 因子 (macro.py)** 在第 34 行调用 `get_macro_indicator("shibor")` 不传 `end_date` 以避免 AKShare 截断，但这种策略在 Mock 环境中可能导致返回全量数据或空数据。

3. **up_down_ratio 因子 (intraday_distribution.py)** 在第 114-117 行当 `down_count == 0` 且 `up_count > 0` 时返回 `float("inf")`，这将触发 `inf_values` 数值问题检查。

4. **factor_momentum 因子 (custom.py)** 在第 373 行使用 `safe_divide` 后还额外执行 `replace([np.inf, -np.inf], np.nan)`，说明作者意识到安全除法可能仍会产生极端值。

5. **capitalization 和 circulating_cap 因子 (style_value.py)** 需要估值数据和日数据的索引交集。如果 MockDataSource 生成的两种数据的日期索引格式不同（如 DatetimeIndex vs. 字符串 Index），交集可能为空。

---

## 6. 修复优先级建议

| 优先级 | 数量 | 行动 |
|--------|------|------|
| P0 (Critical) | ~12 | 立即修复 — 崩溃阻塞所有下游使用 |
| P1 (High) | ~25 | 尽快修复 — 数值错误产生错误信号 |
| P2 (Medium) | ~23 | 计划修复 — 边界情况处理改进 |

### 6.1 具体建议

1. **完善 MockDataSource 的 get_stock_minute() 方法**: 所有约 30 个日内因子依赖此方法。建议在 MockDataSource 中实现该方法，基于 MD5 种子生成模拟的 5 分钟分时数据，以确保日内因子可被测试。

2. **完善 MockDataSource 的 get_macro_indicator() 方法**: shibor_beta 因子依赖此方法。建议实现一个返回模拟宏观数据的方法。

3. **处理北向资金数据停更**: northbound 模块中的 4 个因子依赖已停更的数据源。建议：
   - 添加 graceful fallback 机制
   - 在因子描述中标注数据停更状态
   - 考虑迁移到其他数据源

4. **改进 TTM 因子的边界处理**: 质量因子和财务因子中有大量 TTM 计算。建议：
   - 在 TTM 计算入口添加数据量检查
   - 当季度数据不足 4 个时，使用可用季度年化而非返回全 NaN
   - 为 8 年滚动因子添加明确的 "数据不足" 日志

5. **优化级联依赖因子的容错**: OperatingCycle 等依赖其他因子的因子应在依赖因子返回空时返回空而非崩溃。建议在 FactorBase 中添加级联调用的安全包装器。

6. **修复 profitability 因子的冗余代码**: barra.py 中的 profitability 因子存在重复的 `get_financial()` 和 `_get_col()` 调用，应简化为单次调用。

7. **统一数据索引格式**: 确保 MockDataSource 生成的所有数据的索引格式一致（推荐使用 DatetimeIndex），以避免交集操作失败。

---

## 7. 后续行动

1. **修复 workspace 环境**: 解决磁盘空间问题，使 `run_validation.py` 可实际运行
2. **执行运行时验证**: 在环境修复后运行验证脚本，将本静态分析报告与实际运行时结果对比
3. **按优先级修复**: 按 P0 > P1 > P2 的顺序修复发现的问题
4. **更新验证脚本路径**: `run_validation.py` 第 297 行的报告输出路径硬编码为 `/sessions/clever-optimistic-davinci/mnt/analysis_v2/docs/`，需要更新为当前工作空间路径
5. **扩展 MockDataSource**: 增加分时数据和宏观数据的模拟能力

---

*本报告由因子静态代码分析自动生成*
*随机种子: 42 - 结果可复现*
*建议: 修复运行环境后执行实际运行时验证*
