# Edge Case Test Report — 2026-04-28 14:50

## 选择的测试角度

**角度：数值溢出 + 极端模式 + 信号系统薄弱环节**

选择原因：经对已有测试文件（70+ 个 test_edge_case_*.py）的 grep 分析，发现以下信号模块的边界条件覆盖不足：

- `signals/regime.py` — RegimeVolatilitySignal 在零振幅行情下的 vol_ratio 计算
- `signals/divergence.py` — `_find_local_extrema` 在 NaN 主导序列中的滚动比较逻辑
- `signals/breakthrough.py` — BollingerBreakoutSignal 在恒定价格/零价格/inf 价格下的突破检测

这些模块此前的 edge case 测试未涉及，属于薄弱环节。

## 测试用例摘要

### 测试 1：RegimeVolatilitySignal 零振幅波动率

| 项目 | 内容 |
|------|------|
| 测试文件 | `TestRegimeVolatilityZeroAmplitude` |
| 测试数量 | 2 |
| 测试什么 | 当所有日收益率均为 0（恒定价格）时，波动率比率计算是否崩溃或产生虚假信号 |
| 预期行为 | 应返回空信号列表（vol=0 → vol_ratio=NaN → 被 pd.isna 过滤），strength 值在有界输入下应 ≤ 1.0 |
| 实际结果 | **通过** — 恒定价格正确返回 0 个信号；极小振幅下的 strength 值有界 |

### 测试 2：_find_local_extrema NaN 主导序列

| 项目 | 内容 |
|------|------|
| 测试文件 | `TestFindLocalExtremaNaNHeavy` |
| 测试数量 | 3 |
| 测试什么 | `_find_local_extrema` 在 >70% NaN 序列中是否产生虚假极值点；全 NaN 序列是否返回全 False；NaN 岛屿在末尾是否触发索引越界 |
| 预期行为 | NaN 主导序列的极值点数量应极少（≤ 10%）；全 NaN 返回全 False；末尾窗口条目应被 guard 设为 False |
| 实际结果 | **通过** — NaN == NaN 在 pandas rolling 比较中正确返回 False；nunique() ≤ 1 的快速路径正确处理全 NaN；末尾 guard 有效 |

### 测试 3：BollingerBreakoutSignal 退化数据

| 项目 | 内容 |
|------|------|
| 测试文件 | `TestBollingerBreakoutDegenerateData` |
| 测试数量 | 3 |
| 测试什么 | 恒定价格、零价格、含 inf 价格下的布林带突破信号是否正确处理 |
| 预期行为 | 恒定价格无突破信号；零价格 strength 不产生 NaN/inf；含 inf 价格不崩溃 |
| 实际结果 | **通过** — 恒定价格正确返回 0 信号；零价格场景 strength 为空（无信号）；inf 价格场景不崩溃 |

## 发现的 Bug

**无。** 所有 8 个测试用例全部通过。

## 代码薄弱环节分析

尽管本次测试全部通过，但以下薄弱点值得关注：

### 1. RegimeVolatilitySignal — 零除保护依赖 replace(0, NaN)

```python
vol_ratio = short_vol / long_vol.replace(0, np.nan)
```

该行正确地将分母为 0 的情况转为 NaN，进而被 `pd.isna()` 过滤。但 `short_vol` 本身为 NaN 时（如 NaN 价格导致的 pct_change NaN），`NaN / non-NaN` 仍为 NaN，这是安全路径。**风险较低**。

### 2. _find_local_extrema — NaN == NaN 行为

```python
local_high = (series == rolling_max) & ...
```

在 IEEE 754 中 NaN == NaN 为 False，pandas 遵循此标准，因此 NaN 不会误判为极值点。函数开头的 `nunique() <= 1` 快速路径在全 NaN 时返回 True（因为 NaN 不计入 unique），正确返回全 False。**该逻辑在 pandas 2.x 版本可能需要重新验证**，因为 `nunique()` 对 NaN 的处理在不同版本间可能有差异。

### 3. BollingerBreakoutSignal — 零价格除零

```python
'strength': (close.iloc[i] - upper.iloc[i]) / upper.iloc[i],
```

当 `upper.iloc[i]` 为 0（恒定零价格）时，`0 / 0` 产生 NaN。该 NaN 值存在于 signal 的 metadata 中但不会导致崩溃，因为 DataFrame 可以容纳 NaN。**建议**：使用 `safe_divide()` 包裹该除法，或在 strength 计算前检查 upper 是否为 0。

### 4. RegimeTrendSignal — 未定义的 get_ohlcv

```python
df = get_ohlcv(symbol, end_date=end_date, count=self.window + 30)
```

`get_ohlcv` 在该模块中未定义，也未从任何地方导入。这是一个**潜在的真实 bug** — 调用 `RegimeTrendSignal.detect()` 将产生 `NameError`。建议在本次 review 中修复。

## 测试覆盖率补充

本次测试补充了以下空白模块的边界条件覆盖：

| 模块 | 新增覆盖 |
|------|----------|
| signals/regime.py | 零振幅波动率、极小振幅 strength 有界性 |
| signals/divergence.py | NaN 主导序列、全 NaN、NaN 末尾岛屿 |
| signals/breakthrough.py | 恒定价格无信号、零价格除零、inf 价格稳定性 |
