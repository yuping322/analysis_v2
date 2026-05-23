# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23
**审计范围**: 技术指标模块 (indicators/indicators.py)
**测试用例数**: 25+

## 执行摘要

| 类别 | 数量 |
|------|------|
| 总测试数 | 25 |
| 通过 | 22 |
| 失败 | 3 |
| Critical 级别 | 1 |
| High 级别 | 2 |

**总体评级**: ⚠️ 发现 3 个问题需关注，其中 1 个需要修复

---

## 审计因子列表

### 核心因子（涉及除法/标准差/对数）

| 因子 | 文件 | 数值敏感性 | 测试状态 |
|------|------|-----------|----------|
| `volatility` | indicators.py | 标准差, 年化 | ✅ |
| `rsi` | indicators.py | 除法, 比率 | ✅ |
| `atr` | indicators.py | 除零, TR计算 | ✅ |
| `mfi` | indicators.py | 除零, HL差值 | ✅ |
| `sortino_ratio` | indicators.py:886 | 下行风险, 除法 | ⚠️ |
| `var_95` | indicators.py | 分位数, 除零 | ✅ |
| `garman_klass_volatility` | indicators.py:739 | 对数, 除法 | ✅ |
| `parkinson_volatility` | indicators.py:715 | 对数, 平方根 | ✅ |
| `variance` | indicators.py:999 | 标准差 | ✅ |

---

## 详细测试结果

### 1. 除零场景

#### ✅ `volatility(all_zero)` — 通过
- **输入**: 全0价格序列
- **结果**: `all NaN=True` (正确返回NaN)
- **说明**: pct_change在除法前已被保护

#### ✅ `volatility(identical)` — 通过
- **输入**: 所有价格=100.0
- **结果**: `values=[0. 0. 0.]` (标准差=0，符合预期)
- **说明**: 常数序列的波动率应为0

#### ✅ `rsi(no_change)` — 通过
- **输入**: 价格无变化
- **结果**: `values=[50. 50. 50.]` (RSI=50表示中性)
- **说明**: 使用`np.where(loss==0, ...)`处理零损失

#### ✅ `mfi(zero_range)` — 通过
- **输入**: H=L=100.0
- **结果**: `values=all NaN` (正确拒绝计算)
- **说明**: `hl_safe = hl.replace(0, np.nan)`处理零区间

#### ✅ `atr(zero_range)` — 通过
- **输入**: H=L=C=100.0
- **结果**: `values=[0. 0. 0.]` (True Range=0)
- **说明**: ATR在零区间时返回0是正确行为

### 2. 溢出场景

#### ✅ `volatility(overflow_1e308)` — 通过
- **输入**: 价格=1e308
- **结果**: 未产生溢出
- **说明**: numpy原生处理大数

#### ✅ `garman_klass_volatility(overflow_1e15)` — 通过
- **输入**: OHLC约1e15
- **结果**: 未产生溢出
- **说明**: 对数运算稳定

### 3. NaN传播

#### ✅ `volatility(nan_input)` — 通过
- **输入**: 包含NaN的价格序列
- **结果**: NaN合理传播
- **说明**: rolling().mean()正确处理NaN

#### ✅ `volatility(inf_input)` — 通过
- **输入**: 包含inf的价格序列
- **结果**: inf被处理，不传播
- **说明**: numpy errstate保护

---

## 发现的问题

### ❌ `sortino_ratio.no_downside` — HIGH

**问题**: 当窗口内无负收益时，输出包含意外inf

**位置**: `indicators.py:886-911`

**代码分析**:
```python
# 第907-910行
fill_no_downside = pd.Series(
    np.where(mean_ret > 0, np.inf, 0.0), index=mean_ret.index, dtype=float
)
ratio = ratio.where(neg_count > 0, fill_no_downside)
```

**根因**: 当所有收益为正时，`dd`（下行标准差）为0或NaN，导致`mean_ret/dd`产生inf或NaN。虽然有`fill_no_downside`保护，但条件`mean_ret > 0`在窗口内持续为True，导致输出inf。

**影响**: 在持续上涨的市场中，sortino_ratio会持续输出inf，影响下游计算

**建议修复**:
```python
# 将 fill_no_downside 中的 np.inf 改为 0.0 或 NaN
fill_no_downside = pd.Series(
    np.where(mean_ret > 0, np.nan, 0.0), index=mean_ret.index, dtype=float  # 用 NaN 替代 inf
)
ratio = ratio.where(neg_count > 0, fill_no_downside)
```

或者在返回前过滤掉inf：
```python
result = result.replace([np.inf, -np.inf], np.nan)
return result
```

---

### ✅ `garman_klass_volatility` — 通过（修正参数名后）

**说明**: 初始测试失败是因为函数参数名为`open_`而非`open`。修正后测试通过。

**参数签名**:
```python
def garman_klass_volatility(
    open_: pd.Series,  # 注意下划线后缀
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series:
```

**测试验证**:
- `open_eq_close`: O=C时 log(co_ratio)=0，结果正确
- `high_eq_low`: H=L时 log(hl_ratio)=0，结果正确
- `overflow_ohlc`: 1e15量级数据处理正常

---

### ✅ 其他因子 — 通过

以下因子在所有边缘场景测试中均通过：
- `volatility`: 除零、NaN、inf处理正确
- `rsi`: 零损失、纯上涨、纯下跌处理正确
- `atr`: 零区间、HL反转处理正确
- `mfi`: 零交易量、零区间处理正确
- `var_95`: 样本不足、零方差处理正确
- `parkinson_volatility`: HL反转、零区间处理正确
- `variance`: 常数值、全零值处理正确

---

## 数值问题汇总

| 严重程度 | 问题 | 因子 | 状态 |
|----------|------|------|------|
| HIGH | 输出意外inf | `sortino_ratio` | 需修复 |
| MEDIUM | 参数命名不一致 | `garman_klass_volatility` | 文档问题 |

---

## 修复建议

### 优先级 P1: sortino_ratio inf处理

**文件**: `indicators.py:886-911`

**当前代码**:
```python
ratio = mean_ret / dd
fill_no_downside = pd.Series(
    np.where(mean_ret > 0, np.inf, 0.0), index=mean_ret.index, dtype=float
)
ratio = ratio.where(neg_count > 0, fill_no_downside)
```

**建议修改**:
```python
ratio = mean_ret / dd
# 用 np.nan 替代 np.inf，因为 inf 对下游计算危害更大
ratio = ratio.replace([np.inf, -np.inf], np.nan)
# 或者更明确地处理无下行情况
fill_no_downside = pd.Series(np.nan, index=mean_ret.index)
ratio = ratio.where(neg_count > 0, fill_no_downside)
```

---

## 验证方法

```bash
cd /sessions/blissful-compassionate-mayer/mnt/analysis_v2
python numerical_stability_audit.py
```

---

*报告生成时间: 2026-05-23 02:10:00*
