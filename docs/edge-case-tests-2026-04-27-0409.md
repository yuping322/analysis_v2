# Edge Case Test Report — 2026-04-27 04:09

## 测试角度选择：时间边界 + 回撤风控薄弱边界

### 选择原因

根据 `docs/test_quality_coverage_audit.md` Section 1.4 的审计结果：

> **risk/ 风控模块（1 个模块无测试）**
> 文件：`risk/drawdown.py`
> 包含 4 个函数：`compute_drawdown`, `compute_max_drawdown`, `compute_recovery_time`, `monitor_drawdown`。
> 回撤计算涉及时间序列索引操作（`prices.index.get_loc`, `prices.iloc[:end_loc + 1]`），
> 如果索引类型不支持 `get_loc`（如整数索引），可能抛出 `TypeError`。

此外，`risk/position.py` 中的 `kelly_criterion` 和 `risk_parity_position` 也完全没有测试覆盖。

**选择的具体角度：**

1. **时间边界** — `compute_recovery_time` 使用 `.days` 属性计算时间差，假设索引为 `DatetimeIndex`。当索引为整数或字符串时会崩溃。
2. **NaN/inf 输入传播** — `kelly_criterion` 对 NaN 输入缺乏验证，通过 `np.clip` 静默转换为 0.0。
3. **数值极值** — `risk_parity_position` 对接近零的波动率输入产生权重爆炸。

---

## 测试用例摘要

### 测试 1：compute_recovery_time 非 DatetimeIndex 崩溃

**测试内容：** 向 `compute_recovery_time` 传入整数索引和字符串索引的价格序列。

**预期行为：** 函数应优雅处理非 DatetimeIndex，返回合理的回撤恢复时间或抛出有意义的错误。

**实际结果：** 
- ✗ 整数索引（RangeIndex）→ `AttributeError: 'int' object has no attribute 'days'`
- ✗ 字符串索引 → `TypeError` 或 `AttributeError`
- ✓ DatetimeIndex → 正常工作

**根本原因：** `compute_recovery_time` 中使用了 `(prices.index[-1] - last_high_idx).days`，假设差值为 `Timedelta` 对象。对于整数索引，差值是整数（没有 `.days` 属性）；对于字符串索引，减法操作本身就会失败。

**涉及代码行：** `analysis_v2/risk/drawdown.py` 中 `compute_recovery_time` 函数：
```python
last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
current_recovery = (prices.index[-1] - last_high_idx).days  # 假设结果为 Timedelta
```

---

### 测试 2：kelly_criterion NaN/inf 输入静默返回 0.0

**测试内容：** 向 `kelly_criterion` 传入 NaN 和 inf 值的胜率/盈亏比。

**预期行为：** 函数应拒绝无效输入（抛出 ValueError 或返回明确的错误指示），而不是静默返回 0.0。

**实际结果：**
- NaN win_rate → 返回 0.0（静默）
- NaN win_loss_ratio → 返回 0.0（静默）
- inf win_rate → 返回 0.0（通过 `win_rate >= 1` 守卫）
- inf win_loss_ratio → 返回 0.0（`inf/inf = NaN → np.clip → 0.0`）
- 两者均为 NaN → 返回 0.0（静默）

**根本原因：** `kelly_criterion` 的验证逻辑为：
```python
if win_rate <= 0 or win_rate >= 1:
    return 0.0
if win_loss_ratio <= 0:
    return 0.0
```
但 `np.nan <= 0` 和 `np.nan >= 1` 都返回 `False`，所以 NaN 通过了验证。随后：
```python
kelly = (np.nan * 2.0 - 0.4) / 2.0  # = NaN
kelly = max(0, min(NaN, 1))  # = 0.0 (np.clip behavior)
```
调用方收到 0.0 会认为是有效的"不建议建仓"推荐，但实际上是因为输入无效。

---

### 测试 3：risk_parity_position 近零波动率权重爆炸

**测试内容：** 向 `risk_parity_position` 传入包含接近零波动率的资产配置。

**预期行为：** 近零波动率资产的权重不应显著偏离合理范围。

**实际结果：**
- vol_A = 1e-15, vol_B = 0.20, vol_C = 0.25 → weight_A ≈ 0.999999999999991（近 100%）
- vol_small = 1e-10, vol_large = 1e10 → weight_small > 0.999

**根本原因：** `risk_parity_position` 使用倒数加权：
```python
inv_vols = {k: 1/v for k, v in valid_vols.items()}  # 1/1e-15 = 1e15
total_inv_vol = sum(inv_vols.values())  # 1e15 + 5 + 4 ≈ 1e15
weights = {k: v / total_inv_vol for k, v in inv_vols.items()}  # A gets ~100%
```
近零波动率的倒数爆炸，主导了权重分配。

**真实场景：** 停牌数月的股票波动率接近零，或者价格完全没有变化的新股，会被分配几乎 100% 的权重。

---

## 发现的 Bug 列表

| # | 严重性 | 模块 | 函数 | Bug 描述 |
|---|--------|------|------|----------|
| 1 | **高** | risk/drawdown.py | compute_recovery_time | 非 DatetimeIndex 输入导致 AttributeError/TypeError 崩溃 |
| 2 | **中** | risk/position.py | kelly_criterion | NaN 输入通过验证守卫，经 np.clip 静默返回 0.0，无警告 |
| 3 | **中** | risk/position.py | risk_parity_position | 近零波动率导致倒数加权爆炸，单个资产获得近 100% 权重 |

---

## 代码薄弱环节分析

### 1. risk/drawdown.py — 时间索引假设

`compute_drawdown` 和 `compute_max_drawdown` 使用了 `prices.index.get_loc()`，该方法需要索引支持 `get_loc` 协议（如 DatetimeIndex、Index 等）。`compute_recovery_time` 进一步使用了 `.days` 属性，假设索引差值为 `Timedelta`。

**建议修复：**
- 在函数入口检查索引类型：`if not isinstance(prices.index, pd.DatetimeIndex): raise TypeError(...)`
- 或者尝试自动转换：`if not isinstance(prices.index, pd.DatetimeIndex): prices.index = pd.to_datetime(prices.index)`

### 2. risk/position.py — 输入验证不足

`kelly_criterion` 使用 `<=` 和 `>=` 比较进行输入验证，但 NaN 与任何值的比较都返回 `False`，导致 NaN 绕过验证。

**建议修复：**
```python
if np.isnan(win_rate) or np.isnan(win_loss_ratio):
    return 0.0  # 或者抛出 ValueError
if not np.isfinite(win_rate) or not np.isfinite(win_loss_ratio):
    return 0.0
```

### 3. risk/position.py — 数值稳定性

`risk_parity_position` 使用简单的倒数加权，对极端值敏感。建议添加：
- 最小波动率阈值（如 `min_vol = 1e-6`，低于此值的波动率被钳位到阈值）
- 或使用对数倒数加权：`inv_vol = -np.log(v)` 代替 `1/v`

---

## 测试结果汇总

| 测试 | 状态 |
|------|------|
| test_integer_index_crashes | ✓ 确认崩溃（Bug #1） |
| test_string_index_crashes | ✓ 确认崩溃（Bug #1） |
| test_datetime_index_succeeds | ✓ 基线正常 |
| test_nan_win_rate_silent_zero | ✓ 确认静默返回 0.0（Bug #2） |
| test_nan_win_loss_ratio_silent_zero | ✓ 确认静默返回 0.0（Bug #2） |
| test_inf_win_rate_clipped | ✓ 守卫正确捕获 |
| test_inf_win_loss_ratio_silent_zero | ✓ 确认静默返回 0.0（Bug #2） |
| test_both_nan_silent_zero | ✓ 确认静默返回 0.0（Bug #2） |
| test_near_zero_vol_explosion | ✓ 确认权重爆炸（Bug #3） |
| test_extreme_scale_mix | ✓ 确认极端不平衡 |
| test_single_valid_vol | ✓ 正常处理 |
| test_all_invalid_vols | ✓ 正常返回零权重 |
| test_empty_vols | ✓ 正常返回空字典 |

**总计：13 个测试，13 通过，0 失败，0 错误。**

所有测试都按预期揭示了代码中的薄弱环节。发现的 3 个 bug 记录在此报告中，**未在提交中修复**（仅包含测试文件）。
