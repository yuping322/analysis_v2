# 表达式语法参考 — 面向 QuantGPT 因子生成

## 概述

本文档定义 QuantGPT 生成的表达式必须遵守的语法规范，以确保与 analysis_v2 表达式求值引擎兼容。

表达式引擎在 `analysis_v2/factors/expression/evaluator.py` 中实现，分为两种模式：

| 模式 | 求值函数 | 因子类型 | 语义 |
|---|---|---|---|
| **单票时序** | `evaluate_expression()` | `expression` | 每个 symbol 独立求值，DataFrame index = date |
| **多票 Panel** | `evaluate_panel_expression()` | `panel` | MultiIndex (date, symbol) panel，ts_* 按 symbol 分组，rank/zscore 按 date 分组 |

---

## 1. 支持的字段（列名）

### 1.1 标准 OHLCV 字段

| 字段名 | 别名 | 说明 |
|---|---|---|
| `close` | `C` / `CLOSE` | 收盘价 |
| `open` | `O` / `OPEN` | 开盘价 |
| `high` | `H` / `HIGH` | 最高价（fallback: close） |
| `low` | `L` / `LOW` | 最低价（fallback: close） |
| `volume` | `V` / `VOLUME` | 成交量 |
| `amount` | — | 成交额 |

### 1.2 计算派生字段

| 字段名 | 计算公式 | 说明 |
|---|---|---|
| `vwap` / `VWAP` | `amount / volume` | 均价 |
| `returns` / `RETURNS` | `close.pct_change()` | 日收益率 |
| `cap` / `CAP` | `market_cap` 或 `close * total_shares` | 市值 |
| `day` / `DAY` | 日期序列的 day 属性 | 日（1-31） |
| `weekday` / `WEEKDAY` | 日期序列的 weekday 属性 | 星期几（0-6） |
| `month` / `MONTH` | 日期序列的 month 属性 | 月份（1-12） |

### 1.3 动态列注入

数据源 DataFrame 中的所有额外列（如 `pct_change`, `turnover_rate`, `market_cap`, `pe`, `pb` 等）自动注入上下文，可通过列名直接引用。**QuantGPT 应使用与 data provider 输出一致的字段名。**

---

## 2. 运算符与语法

### 2.1 算术运算符

| 运算符 | 说明 | 示例 |
|---|---|---|
| `+` | 加法 | `close + open` |
| `-` | 减法 | `close - open` |
| `*` | 乘法 | `close * volume` |
| `/` | 除法 | `close / open` |
| `^` | 乘方 | `close ^ 2` |

### 2.2 比较运算符（返回 0.0/1.0）

| 运算符 | 说明 |
|---|---|
| `>` / `<` / `>=` / `<=` | 大小比较 |
| `==` / `!=` | 相等比较 |

### 2.3 逻辑运算符

| 运算符 | 说明 |
|---|---|
| `&` / `and` | 逻辑与 |
| `\|` / `or` | 逻辑或 |

### 2.4 优先级（从低到高）

1. `or` / `and`（逻辑）
2. `\|` / `&`（按位）
3. `>=` / `<=` / `==` / `!=` / `>` / `<`（比较）
4. `add` / `sub`（关键字形式）
5. `+` / `-`（算术加减）
6. `div` / `mul`（关键字形式）
7. `*` / `/`（算术乘除）
8. `^`（乘方）
9. 隐式乘法：空格分隔的 token 自动相乘

### 2.5 常量

数值类型通过 `float()` 解析，支持整数、小数、负数。

---

## 3. 函数参考

### 3.1 时序聚合函数

所有时序函数接受 `column, window` 参数形式。

#### 移动平均

| 函数 | 参数 | 说明 |
|---|---|---|
| `ts_mean(x, w)` / `sma(x, w)` / `MA(x, w)` | x, w | 滚动均值（min_periods=1） |
| `ema(x, w)` / `EMA(x, w)` | x, w | 指数移动平均 |
| `wma(x, w)` / `WMA(x, w)` | x, w | 加权移动平均 |
| `vwma(x, w)` / `VWMA(x, w)` | x, w | 成交量加权移动平均 |
| `dma(x, alpha)` | x, alpha | 动态移动平均 |

#### 滚动聚合

| 函数 | 参数 | 说明 |
|---|---|---|
| `ts_sum(x, w)` / `SUM(x, w)` | x, w | 滚动求和 |
| `ts_std(x, w)` / `STD(x, w)` | x, w | 滚动标准差 |
| `ts_max(x, w)` / `HHV(x, w)` | x, w | 滚动最大值 |
| `ts_min(x, w)` / `LLV(x, w)` | x, w | 滚动最小值 |
| `ts_product(x, w)` / `product(x, w)` | x, w | 滚动乘积 |
| `ts_av_diff(x, w)` | x, w | 距滚动均值的偏离 |
| `ts_zscore(x, w)` | x, w | 滚动 Z-Score |
| `ts_rank(x, w)` | x, w | 滚动百分位排名 |
| `ts_skewness(x, w)` | x, w | 滚动偏度（min_periods=max(2,w//2)） |
| `ts_kurtosis(x, w)` | x, w | 滚动峰度（min_periods=max(4,w//2)） |
| `ts_ir(x, w)` | x, w | 滚动信息比（mean/std） |
| `ts_argmax(x, w)` | x, w | 窗口内最大值位置 |
| `ts_argmin(x, w)` | x, w | 窗口内最小值位置 |
| `ts_corr(x, y, w)` | x, y, w | 滚动相关系数 |
| `ts_cov(x, y, w)` | x, y, w | 滚动协方差 |
| `decay_linear(x, w)` | x, w | 线性衰减加权平均 |
| `quantile(x, q, w)` | x, q, w | 滚动分位数 |
| `ts_backfill(x, w)` | x, w | 窗口内向前填充 |

#### 移位与差分

| 函数 | 参数 | 说明 |
|---|---|---|
| `ts_shift(x, w)` / `REF(x, w)` | x, w | 移位（正=滞后，负=领先） |
| `ts_delta(x, w)` / `DIFF(x, w)` | x, w | w 期差分 |
| `SLOPE(x, w)` | x, w | 滚动线性回归斜率 |

#### 信息型函数

| 函数 | 参数 | 说明 |
|---|---|---|
| `COUNT(cond, w)` | cond, w | 窗口内条件成立次数 |
| `EVERY(cond, w)` | cond, w | 窗口内是否全部成立 |
| `EXIST(cond, w)` | cond, w | 窗口内是否至少成立一次 |
| `BARSLAST(cond)` | cond | 距上次条件成立的时间 |
| `BARSLASTCOUNT(cond)` | cond | 连续成立次数 |
| `CROSS(a, b)` | a, b | 上穿 |
| `UP(x, w)` | x, w | w 期涨幅超过阈值 |
| `DOWN(x, w)` | x, w | w 期跌幅超过阈值 |

#### 回归分析

| 函数 | 参数 | 说明 |
|---|---|---|
| `ts_regression(y, x, w, lag, rettype)` | y, x, w, lag=0, rettype=0 | 滚动 OLS 回归。rettype: 0=残差, 1=斜率, 2=截距, 3=R² |

### 3.2 元素级函数

| 函数 | 参数 | 说明 |
|---|---|---|
| `abs(x)` | x | 绝对值 |
| `sign(x)` | x | 符号函数（-1, 0, 1） |
| `log(x)` | x | 自然对数（clip at 1e-12） |
| `sqrt(x)` | x | 平方根（负数 clip to 0） |
| `exp(x)` | x | 指数（clip at [-500,500]） |
| `tanh(x)` | x | 双曲正切 |
| `sigmoid(x)` | x | Logistic 函数 |
| `scale(x)` | x | 归一化到 [0,1] |
| `normalize(x)` | x | L1 归一化 |
| `clip(x, lo, hi)` | x, lo, hi | 截断 |

### 3.3 截面函数（Panel 模式下跨股票）

**单票时序模式（expression 类型）**: rank/zscore 退化为简单序列操作。

**Panel 模式（panel 类型）**: rank/zscore 按 trade_date 分组，跨股票计算。

| 函数 | 参数 | 说明 |
|---|---|---|
| `rank(x)` | x | 百分位排名 [0,1] |
| `zscore(x)` | x | Z-Score |
| `group_rank(x, group)` | x, group | 组内排名 |
| `group_zscore(x, group)` | x, group | 组内 Z-Score |
| `indneutralize(x, industry)` | x, industry | 行业中性的残差 |
| `group_neutralize(x, group)` | x, group | 组内去均值 |
| `group_mean(x, group)` | x, group | 组内均值 |
| `pasteurize(x, lo, hi)` | x, lo=0.01, hi=0.99 | 分位数截断 |
| `bucket(x, n)` | x, n=5 | 分桶编号 |

### 3.4 向量函数

| 函数 | 参数 | 说明 |
|---|---|---|
| `vec_avg(a, b, ...)` | *args | 多序列逐元素平均 |
| `vec_sum(a, b, ...)` | *args | 多序列逐元素求和 |
| `vec_min(a, b, ...)` | *args | 多序列逐元素最小值 |
| `vec_max(a, b, ...)` | *args | 多序列逐元素最大值 |
| `vector_neut(y, x)` | y, x | 向量中性化 |
| `group_vector_neut(y, x, group)` | y, x, group | 组内向量中性化 |

### 3.5 二元 / 三元函数

| 函数 | 参数 | 说明 |
|---|---|---|
| `max(a, b)` / `MAX(a, b)` | a, b | 逐元素最大值 |
| `min(a, b)` / `MIN(a, b)` | a, b | 逐元素最小值 |
| `power(x, p)` / `POW(x, p)` | x, p | 乘方 |
| `sign_power(x, p)` | x, p | 保号乘方 |
| `where(cond, a, b)` / `IF(cond, a, b)` | cond, a, b | 条件选择 |
| `between(x, lo, hi)` | x, lo, hi | 区间判断 |
| `trade_when(alpha, cond, hold)` | alpha, cond, hold | 条件信号 |
| `humpdecay(x, hump)` | x, hump=0.01 | 幅度限制 |

### 3.6 技术指标

| 函数 | 参数 | 说明 |
|---|---|---|
| `rsi(x, w)` | x, w | RSI（0-100） |
| `macd(x, w)` | x, w | MACD 直方图 |
| `atr(x)` | x (单票环境使用 high/low/close) | 平均真实波幅 |
| `obv(price, volume)` | price, vol | 能量潮 |
| `boll_upper(x, w, n)` | x, w, n=2 | 布林上轨 |
| `boll_lower(x, w, n)` | x, w, n=2 | 布林下轨 |
| `boll_mid(x, w)` | x, w | 布林中轨 |
| `cci(x, w)` | x, w | CCI 指标 |
| `adx(h, l, c, w)` | h, l, c, w | ADX 指标 |
| `kdj(h, l, c, w)` | h, l, c, w | KDJ 指标 |
| `wr(h, l, c, w)` | h, l, c, w | Williams %R |
| `adv(x, w)` | x, w | 滚动均值（同 ts_mean） |

### 3.7 其他函数

| 函数 | 参数 | 说明 |
|---|---|---|
| `days_from_last_change(x)` | x | 距上次取值变化的天数 |
| `last_diff_value(x, w)` | x, w | 窗口内最近的不同值 |

---

## 4. 函数命名规范

### 4.1 别名机制

QuantGPT 风格（ts_* 前缀）与 MyLanguage 风格（大写）的函数名均可使用：

| QuantGPT 风格 | MyLanguage 风格 | 说明 |
|---|---|---|
| `ts_mean(close, 20)` | `SMA(close, 20)` / `MA(close, 20)` | 移动平均 |
| `ts_std(close, 20)` | `STD(close, 20)` | 标准差 |
| `ts_max(close, 20)` | `HHV(close, 20)` | 最大值 |
| `ts_min(close, 20)` | `LLV(close, 20)` | 最小值 |
| `ts_sum(close, 20)` | `SUM(close, 20)` | 求和 |
| `ts_shift(close, 5)` | `REF(close, 5)` | 移位 |
| `ts_delta(close, 5)` | `DIFF(close, 5)` | 差分 |
| `ts_corr(close, volume, 20)` | — | 相关系数 |
| `ts_cov(close, volume, 20)` | — | 协方差 |

### 4.2 推荐约定

QuantGPT 应使用 **ts_* 前缀的小写风格**（`ts_mean`, `ts_std`, `ts_corr` 等），以确保与 analysis_v2 的 QuantGPT 兼容层一致。单元素函数使用小写形式（`abs`, `sign`, `log`）。

---

## 5. 因子类型与执行模式

### 5.1 expression（默认）

使用 `evaluate_expression()` 在单 ticker 的 OHLCV DataFrame 上执行。时序函数按行顺序计算（时间序列）。**推荐用于不含 rank/zscore 等截面算子的纯时序表达式。**

### 5.2 panel

使用 `evaluate_panel_expression()` 在 MultiIndex (date, symbol) panel 上执行。

| 算子类型 | 分组方式 | 行为 |
|---|---|---|
| `ts_mean`, `ts_std` 等时序算子 | 按 symbol 分组 | 时间序列语义 |
| `rank`, `zscore` 等截面算子 | 按 date 分组 | 截面语义 |
| `group_rank`, `indneutralize` | 按 date + 分组列 | 组内截面语义 |

**推荐用于包含 rank/zscore 等截面算子的表达式。** QuantGPT 的 `rank(close)` 在 panel 模式下才对所有股票正确求百分位。

### 5.3 stored

预计算值，不包含表达式。用于：专有表达式不揭示、暂不支持的算子、外部系统计算值。

---

## 6. 安全性限制

### 6.1 单票时序模式（黑名单）

`_validate_ast()` 禁止以下 AST 节点：

| 禁止节点 | 说明 |
|---|---|
| `ast.Import` / `ast.ImportFrom` | 禁止导入 |
| `ast.FunctionDef` / `ast.Lambda` | 禁止定义函数 |
| `ast.ClassDef` | 禁止定义类 |
| `ast.Assign` / `ast.AugAssign` / `ast.AnnAssign` | 禁止赋值 |
| `ast.For` / `ast.While` | 禁止循环 |
| `ast.Try` / `ast.Raise` / `ast.Assert` | 禁止异常处理 |
| `ast.Global` / `ast.NonLocal` | 禁止作用域操作 |
| `ast.NamedExpr` | 禁止海象运算符 |

禁止调用以下函数名：`eval`, `exec`, `compile`, `open`, `file`, `__import__`, `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `breakpoint`, `input`。

禁止访问以 `_` 开头的属性（私有属性）。

### 6.2 Panel 模式（白名单）

`is_safe()` 仅允许 `_PANEL_ALLOWED_NODES` 中的 AST 节点类型。额外限制：

- 函数调用必须通过 `ast.Name`（变量名）引用，不能通过 `ast.Attribute`（方法调用）引用（`np.*` 除外）
- 禁止调用 `_UNSAFE_FUNC_NAMES` 中的函数

---

## 7. QuantGPT → analysis_v2 表达式映射示例

```python
# QuantGPT 表达式
"ts_mean(close, 20) / ts_std(close, 20)"    # → expression 类型，单票时序
"rank(ts_corr(close, volume, 20))"           # → panel 类型，需截面语义
"zscore(close)"                               # → panel 类型，需截面语义
"ts_delta(close, 5) * ts_mean(volume, 20)"   # → expression 类型，纯时序
"ema(close, 12) - ema(close, 26)"            # → expression 类型
"rank(ts_mean(close, 20)) - rank(ts_mean(close, 60))"  # → panel 类型
"where(close > open, close, open)"           # → expression 或 panel
"indneutralize(zscore(close), industry)"     # → panel 类型
```

### 选择准则

1. 如果表达式包含 `rank`, `zscore`, `group_rank`, `indneutralize`, `group_neutralize` → 使用 `panel` 类型
2. 如果表达式仅包含 `ts_*` 时序函数、算术运算、元素级函数 → 使用 `expression` 类型
3. 如果表达式包含 `ts_corr(close, volume, 20)` 等跨列时序运算，但顶层包装了 `rank()` → 使用 `panel` 类型

---

## 8. JSON 导入格式（external 模块）

```json
{
  "version": 1,
  "factors": [
    {
      "name": "momentum_20d",
      "type": "expression",
      "expression": "ts_mean(close, 20) / ts_std(close, 20)",
      "description": "20日动量因子",
      "meta": {
        "source": "quantgpt",
        "stock_pool": "csi500",
        "horizon": 20,
        "rank_ic": 0.035,
        "oos_rank_ic": 0.028
      }
    }
  ]
}
```

详见 `analysis_v2/factors/external/schema.py` 的 `ExternalFactorSpec` 定义。
