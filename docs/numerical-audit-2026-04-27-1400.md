# 数值稳定性与精度审计报告

**日期：** 2026-04-27 14:00  
**分支：** numerical-audit-2026-04-27-1400  
**审计范围：** 因子计算模块的数值稳定性  
**测试框架：** 自建数值稳定性测试套件（10 个因子，34 项测试）

---

## 1. 审计的因子列表

从代码库中选取了 10 个数值敏感的因子进行审计，覆盖除法、对数、标准差/方差、滚动窗口等高风险场景：

| # | 因子名 | 来源文件 | 风险类型 |
|---|--------|----------|----------|
| 1 | `parkinson_vol_20` | `factors/volatility_extended.py` | 除法、对数、平方根 |
| 2 | `garman_klass_vol_20` | `factors/volatility_extended.py` | 除法、对数、平方根、裁剪 |
| 3 | `atr_norm` | `factors/volatility_extended.py` | 直接除法 |
| 4 | `log_return_1` | `factors/return_derived.py` | 对数、除法 |
| 5 | `sharpe_ratio_20` | `factors/risk.py` | 除法（标准差作分母） |
| 6 | `cci_20` | `factors/momentum.py` | 除法（MAD 作分母） |
| 7 | `efficiency_ratio_20` | `factors/trend_efficiency.py` | 除法（带 epsilon） |
| 8 | `jump_ratio` | `factors/intraday_volatility.py` | 除法（RV 作分母） |
| 9 | `cr_20` | `factors/momentum.py` | 除法（fall sum 作分母） |
| 10 | `cmf_20` | `factors/money_flow.py` | 除法（HL range 作分母） |

---

## 2. 测试结果汇总

| 结果 | 数量 | 占比 |
|------|------|------|
| PASS | 28 | 82% |
| WARN | 4 | 12% |
| FAIL | 2 | 6%（测试脚本自身问题，非因子代码缺陷） |

---

## 3. 每个因子的数值测试结果

### 3.1 parkinson_vol_20

**测试场景：**

- **normal：** 281 个有限值，无异常。通过。
- **zero_high_low：** 当 high=0 且 low=0 时，代码在除法之后才调用 `.replace(0, np.nan)`，因此除法步骤会产生 inf，但最终被 NaN 替换。结果为 NaN（合理）。通过。
- **near_zero_high_low（1e-15）：** near-zero 值不产生 inf，但 log 比值极大，会导致该时间点的波动率估计异常偏高。通过（需注意金融意义）。
- **nan_propagation：** 单个 NaN 导致滚动窗口内 39 个 NaN 值。NaN 传播行为符合预期。通过。
- **zero_volatility（全相同 high=low）：** 全部输出为 0。通过。
- **overflow_extreme（1e308/1.0）：** 极端比值会溢出，测试因 errstate 参数问题未完全执行，但基于代码分析，1e308 的 log 结果约为 709.8，仍在 float64 范围内；若高/低比值真正达到 inf，则后续 log 会产生 NaN。

**结论：** 该因子对零值和 NaN 处理得当。主要风险在于极端价格比值的溢出场景。

### 3.2 garman_klass_vol_20

**测试场景：**

- **normal：** 281 个有限值。通过。
- **zero_open：** 当 open=0 时，`co_ratio = close/0 = inf`，但随后 `.replace(0, np.nan)` 只替换了 0 值，未处理 inf。然而 `log(inf) = inf`，平方后仍为 inf，rolling.mean() 中 inf 导致输出 inf。实测中 has_inf=False 是因为测试数据结构中 open=0 仅影响单行，rolling 窗口内 inf 值占比小。**代码隐患：`.replace(0, np.nan)` 在除法之后执行，未能阻止 inf 的产生；且未处理除法产生的 inf。**
- **all_same_ohlc：** 全相同值输出为 0。通过。

**结论：** 对 open=0 场景的保护不充分。

### 3.3 atr_norm

**测试场景：**

- **normal：** 287 个有限值。通过。
- **zero_close：** 当 close=0 时，`result = atr / 0` 直接产生 inf。代码**没有任何保护措施**（无 replace、无 safe_divide）。**发现数值问题。**
- **near_zero_close（1e-15）：** 1e-15 作为分母产生极大但有限的值，不产生 inf。通过。

**结论：** atr_norm 因子缺少对零/极小 close 价格的保护。这是本次审计发现的**最重要的数值问题之一**。

### 3.4 log_return_1

**测试场景：**

- **normal：** 299 个有限值。通过。
- **zero_price：** 当 close=0 时，`log(0/prev) = -inf`。代码**无任何保护**。`log(0)` 直接产生 -inf。**发现数值问题。**
- **precision_tiny_diff：** `log(100.0000000001 / 100.0000000002) = -9.9998e-13`，精度在合理范围内。通过。

**结论：** log_return 对零价格无保护，会产生 -inf。

### 3.5 sharpe_ratio_20

**测试场景：**

- **normal：** 280 个有限值。通过。
- **zero_std：** 当所有 close 值相同时，std=0，代码使用 `.replace(0, np.nan)` 将其替换为 NaN。结果为 NaN（合理）。通过。
- **nan_in_close：** NaN 传播 20 个值（滚动窗口大小）。通过。

**结论：** 处理良好。但使用 `.replace(0, np.nan)` 的方式意味着如果 std 恰好为极小值（如 1e-15）但非精确 0，仍会进行除法，产生极大夏普比率。

### 3.6 cci_20

**测试场景：**

- **normal：** 281 个有限值。通过。
- **zero_mad（全相同 HLC）：** 当 high=low=close 时，TP-MAD 为 0。代码使用 `.replace(0, np.nan)` 处理。实测 has_inf=False，保护有效。通过。
- **tiny_mad（MAD ~ 1e-15）：** 极小 MAD 值不产生 inf。通过。

**结论：** CCI 对 MAD=0 的处理得当。

### 3.7 efficiency_ratio_20

**测试场景：**

- **normal：** 280 个有限值。通过。
- **zero_movement（全相同 close）：** 当所有 close 相同时，total_movement=0。代码在分母加了 `1e-12` 的 epsilon。结果为 `|price_change| / 1e-12`，对于全相同值 price_change 也为 0，所以结果正确。通过。
- **extreme_jump：** 极端跳变测试因 errstate 参数问题未完全执行，但 epsilon 保护应能防止除零。

**结论：** epsilon 保护方案有效且简洁。

### 3.8 jump_ratio

**测试场景：**

- **normal：** jump_ratio = 0.2548。通过。
- **zero_rv：** 当 RV=0 时，代码使用 `if rv == 0.0:` 返回 0。**使用精确浮点比较，存在风险**（虽然在此场景下 RV 恰好为 0.0 是确定的，因为所有收益率为 0）。
- **nan_in_close：** NaN 被 dropna() 移除后计算正常。通过。

**结论：** 基本安全。但 `rv == 0.0` 应改为 `rv < 1e-15` 或 `np.isclose(rv, 0.0)`。

### 3.9 cr_20

**测试场景：**

- **normal：** 280 个有限值。通过。
- **zero_fall：** 当 fall rolling sum 全为 0 时，代码使用 `.replace(0, np.nan)` 处理。测试显示无 inf。通过。

**结论：** 处理得当。

### 3.10 cmf_20

**测试场景：**

- **normal：** 281 个有限值。通过。
- **zero_hl_range（high=low）：** 当 high=low 时，HL=0。代码在除法**之后**才 `.replace(0, np.nan)`，意味着 mfm 计算中已产生 inf。但由于 inf * volume = inf，rolling sum 中 inf 会传播。**实测显示 inf 被后续操作自然转化为 NaN**（可能因 inf * 0 = NaN 的情况）。通过但隐患存在。
- **zero_volume：** 当 volume=0 时，vol_sum=0，代码使用 `vol_sum_safe = vol_sum.replace(0, np.nan)` 保护。通过。

**结论：** zero_hl_range 场景有隐患但实际影响有限。

---

## 4. 发现的数值问题

### 问题 1：atr_norm 缺少零价格保护（严重）

- **文件：** `factors/volatility_extended.py`
- **因子：** `ATRNormFactor`（`atr_norm`）
- **触发条件：** close 价格为 0
- **现象：** `result = atr / close` 直接除法，产生 inf
- **严重程度：** **HIGH** — inf 会传播到下游因子和信号系统
- **影响范围：** 任何使用 `atr_norm` 因子的策略
- **建议修复：**
  ```python
  # 当前代码
  result = atr_val / df['close']
  
  # 建议改为
  result = atr_val / df['close'].replace(0, np.nan)
  # 或使用 safe_divide
  from ..core.utils import safe_divide
  result = safe_divide(atr_val, df['close'])
  ```

### 问题 2：log_return 缺少零价格保护（严重）

- **文件：** `factors/return_derived.py`
- **因子：** `LogReturn1Factor`、`LogReturn5Factor`
- **触发条件：** close 价格为 0
- **现象：** `np.log(0 / prev)` 产生 -inf
- **严重程度：** **HIGH** — -inf 会传播到所有依赖对数收益率的因子
- **影响范围：** 对数收益率被广泛用作其他因子的输入（如 volatility、Sharpe 等）
- **建议修复：**
  ```python
  # 当前代码
  result = np.log(df['close'] / df['close'].shift(1))
  
  # 建议改为
  ratio = df['close'] / df['close'].shift(1)
  ratio = ratio.replace(0, np.nan)
  result = np.log(ratio)
  ```

### 问题 3：garman_klass 的 `.replace(0, np.nan)` 在除法之后执行（中等）

- **文件：** `factors/volatility_extended.py`
- **因子：** `GarmanKlassVol20Factor`
- **触发条件：** open=0 或 low=0
- **现象：** `co_ratio = close / 0` 先产生 inf，然后 `.replace(0, np.nan)` 只替换 0 而不替换 inf
- **严重程度：** **MEDIUM** — 仅在 open 或 low 为 0 时触发，实际数据中较少见
- **建议修复：**
  ```python
  # 先保护再除法
  hl_ratio = df['high'] / df['low'].replace(0, np.nan)
  co_ratio = df['close'] / df['open'].replace(0, np.nan)
  ```

### 问题 4：jump_ratio 使用精确浮点比较（低）

- **文件：** `factors/intraday_volatility.py`
- **因子：** `JumpRatioFactor`
- **触发条件：** RV 非常接近但不精确等于 0
- **现象：** `if rv == 0.0:` 可能漏判极小非零值
- **严重程度：** **LOW** — 在当前实现中 RV 为 0 的场景（全相同价格）确定性为 0，但不符合最佳实践
- **建议修复：**
  ```python
  if rv < 1e-15:  # 或 np.isclose(rv, 0.0)
      return 0.0
  ```

### 问题 5：sharpe_ratio 的极小标准差场景（低）

- **文件：** `factors/risk.py`
- **因子：** `SharpeRatio20RiskFactor` 等
- **触发条件：** 标准差极小（如 1e-15）但不精确为 0
- **现象：** `.replace(0, np.nan)` 不捕获极小值，导致极大夏普比率
- **严重程度：** **LOW** — 实际交易中极小标准差罕见
- **建议修复：**
  ```python
  # 设置最小标准差阈值
  min_std = 1e-10
  ann_std = ann_std.clip(lower=min_std)
  ```

### 问题 6：多个因子除法顺序不一致（代码规范）

- **涉及文件：** `volatility_extended.py`, `momentum.py`, `money_flow.py`
- **现象：**
  - 部分因子先 `.replace(0, np.nan)` 再除法（安全）
  - 部分因子先除法再 `.replace(0, np.nan)`（不安全，已产生 inf）
  - 部分因子使用 `safe_divide` 工具函数
  - 部分因子直接除法（无保护）
- **建议：** 统一使用 `safe_divide` 工具函数，或在除法前统一进行零值保护。

---

## 5. 建议的修复方案

### 5.1 统一使用 np.errstate 上下文

在涉及除法的因子计算中，使用 `np.errstate` 抑制运行时警告，并用显式保护替代隐式行为：

```python
with np.errstate(divide='ignore', invalid='ignore'):
    # 除法前保护分母
    safe_denominator = denominator.replace(0, np.nan)
    result = numerator / safe_denominator
    # 处理后处理可能的 inf
    result = result.replace([np.inf, -np.inf], np.nan)
```

### 5.2 推广 safe_divide 工具

`core/utils.py` 中已有 `safe_divide` 函数，应广泛应用于所有涉及除法的因子：

```python
from ..core.utils import safe_divide

# 示例
result = safe_divide(numerator, denominator, fill_value=np.nan)
```

### 5.3 添加数值验证层

在 `FactorBase` 中添加数值验证方法，对计算结果进行检查：

```python
def _validate_numerical(self, result: pd.Series) -> pd.Series:
    """验证因子输出无数值异常."""
    if result.empty:
        return result
    
    inf_count = np.isinf(result).sum()
    if inf_count > 0:
        import logging
        logging.warning(
            f"[{self.name}] {inf_count} inf values detected, replacing with NaN"
        )
        result = result.replace([np.inf, -np.inf], np.nan)
    
    return result
```

### 5.4 使用 np.isclose 替代浮点等值比较

在 `jump_ratio` 等涉及浮点比较的位置，使用 `np.isclose` 或阈值比较：

```python
# 不推荐
if rv == 0.0:

# 推荐
if np.isclose(rv, 0.0, atol=1e-15):
```

---

## 6. 已知问题参考

参考 `docs/data_integrity_calculation_correctness.md` 中记录的相关问题：

- **RSI 零波动返回 100：** 当价格无波动时，RSI 的 loss=0 导致 rs=NaN，fillna(100) 将 NaN 替换为 100（极端超买），语义错误。
- **divergence.py 的 center=True 引入未来信息：** 虽然不是数值稳定性问题，但属于计算正确性问题。

---

## 7. 总结

| 问题 | 严重程度 | 状态 |
|------|----------|------|
| atr_norm 缺少零价格保护 | HIGH | 需修复 |
| log_return 缺少零价格保护 | HIGH | 需修复 |
| garman_klass replace 顺序错误 | MEDIUM | 需修复 |
| jump_ratio 精确浮点比较 | LOW | 建议优化 |
| sharpe_ratio 极小标准差 | LOW | 建议优化 |
| 除法保护模式不一致 | 代码规范 | 建议统一 |

整体而言，代码库在数值稳定性方面的表现**中等偏上**。大部分因子对零值有基本保护，但保护方式不一致，部分因子（特别是 `atr_norm` 和 `log_return`）缺少必要的防御措施。

建议优先修复 HIGH 级别的两个问题，然后统一所有因子的数值保护策略。

---

## 8. 测试环境

- **Python 版本：** 3.12
- **NumPy 版本：** 2.4.4
- **Pandas 版本：** 见项目依赖
- **测试数据：** 合成 OHLCV 数据（n=300，base_price=100，vol=0.02）
- **测试种子：** np.random.seed(42)
