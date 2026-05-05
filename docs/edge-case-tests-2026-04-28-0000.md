# Edge Case Test Report — 刁钻角度测试

**Date:** 2026-04-28
**Task ID:** edge-case-20260428
**Status:** 测试文件已编写，运行环境不可用（workspace 磁盘满）

---

## 执行环境说明

本次任务的 bash 执行环境因 "No space left on device" 错误完全不可用。workspace VM 的 `/etc/passwd` 锁定文件写入失败，导致所有命令执行均无法创建用户进程。因此：

- 测试文件已成功写入 `tests/test_edge_case_risk_position_sentiment_rsrs_20260428.py`
- 测试无法在当前环境中运行
- git 提交和推送无法执行

---

## 选择的测试角度及原因

### 角度 1：Risk Position Sizing Boundaries（仓位管理边界）

**目标模块：** `analysis_v2/risk/position.py`

**选择原因：** 该模块包含 `kelly_criterion`、`risk_parity_position`、`equal_weight_position` 等核心仓位管理函数，但没有任何专门的单元测试覆盖。已有测试集中在 indicators 和 signals 模块，risk/position.py 是空白区域。

**关键发现：**

1. **BUG 确认：Kelly 公式边界条件错误**
   - 当 `win_rate=1.0`（100% 胜率）时，函数返回 `0.0`
   - 根据 Kelly 公式 `f = (p*b - q) / b`，当 p=1, b=2 时，`f = (1*2 - 0)/2 = 1.0`
   - 代码中 `if win_rate >= 1: return 0.0` 的判断条件不正确
   - 这意味着即使策略从不亏损，Kelly 公式也建议零仓位

2. **target_volatility 参数未使用**
   - `risk_parity_position` 函数接受 `target_volatility` 参数但未在计算中使用
   - 权重始终归一化到 1.0，不反映目标波动率

### 角度 2：Sentiment Signal Edge Cases（情绪信号异常）

**目标模块：** `analysis_v2/signals/sentiment.py`

**选择原因：** 情绪指标函数（`compute_crowding_ratio`、`compute_fed_model`、`compute_graham_index`、`compute_below_net_ratio`）全部包裹在宽泛的 `try/except` 中，内部逻辑几乎没有被测试覆盖。这些函数依赖外部数据源，使用 Mock 可以精确控制输入。

**测试覆盖的边界场景：**

| 函数 | 边界场景 | 预期行为 |
|------|----------|----------|
| `compute_crowding_ratio` | 单只股票 | ratio=100% |
| `compute_crowding_ratio` | 全部 amount=0 | 不崩溃（safe_divide 处理 0/0） |
| `compute_fed_model` | PE=0 | 不崩溃，fed_value 为 inf 或特殊值 |
| `compute_fed_model` | PE<0（亏损） | fed_value < 0 |
| `compute_fed_model` | PE=1e10 | fed_value ≈ -bond_rate |
| `compute_below_net_ratio` | pb_ratio 全为 1.0 | ratio=0%（严格小于） |
| `compute_below_net_ratio` | pb_ratio 含 NaN | 不崩溃 |
| `compute_graham_index` | bond_rate=0 | safe_divide 返回 fill_value |

### 角度 3：RSRS Degenerate Regression（RSRS 退化回归）

**目标模块：** `analysis_v2/signals/rsrs.py`

**选择原因：** RSRS 信号依赖 `scipy.stats.linregress` 进行线性回归。当数据出现共线性（high == low）或常量序列时，回归结果会退化。已有测试 `test_edge_case_neutralize_rsrs_degenerate_20260427.py` 关注的是 RSRS 标准化/中性化后的退化，而非回归本身的退化。

**关键发现的薄弱环节：**

1. **常量 high == low → 完美共线性**
   - 当 high == low 恒成立时，`linregress(low, high)` 返回 `slope=1.0, r_value=1.0`
   - beta 序列为常量 → `rolling.std() = 0` → `z_score = NaN`
   - 信号检测循环中 `if pd.isna(z): continue` 会跳过所有信号
   - 这意味着一字板行情下 RSRS 完全不产生信号（可能是预期行为，但未文档化）

2. **最小样本量**
   - `detect()` 需要 `window*2 + 30` 个数据点
   - 当恰好只有 `window*2` 个数据点时，信号循环的 `range(window*2, len(df))` 可能只有 1 次迭代
   - z_score 的 rolling std 需要至少 window 个有效 beta 值

---

## 测试用例摘要

### 测试文件：`tests/test_edge_case_risk_position_sentiment_rsrs_20260428.py`

共包含 **9 个测试类**，**51 个测试用例**：

| 测试类 | 用例数 | 测试目标 |
|--------|--------|----------|
| `TestKellyCriterionBoundary` | 10 | Kelly 公式的边界条件和病理输入 |
| `TestRiskParityPositionEdgeCases` | 9 | 风险平价仓位的异常输入处理 |
| `TestEqualWeightPositionEdgeCases` | 3 | 等权仓位的边界情况 |
| `TestCrowdingRatioEdgeCases` | 6 | 拥挤率的退化数据场景 |
| `TestFedModelEdgeCases` | 4 | FED 模型的异常 PE 值 |
| `TestBelowNetRatioEdgeCases` | 5 | 破净占比的边界比较 |
| `TestGrahamIndexEdgeCases` | 2 | 格雷厄姆指数的除零场景 |
| `TestRSRSDegenerateRegression` | 6 | RSRS 线性回归退化 |
| `TestSentimentSignalClassEdgeCases` | 6 | 情绪信号类的端到端测试 |

### 预期发现的 Bug 列表

1. **[BUG] `kelly_criterion` 在 win_rate=1.0 时返回 0.0**
   - 位置：`analysis_v2/risk/position.py:29`
   - 问题：`if win_rate >= 1: return 0.0` 阻止了满胜率时的合理仓位
   - 建议：改为 `if win_rate >= 1: return 1.0 * fraction` 或移除该分支

2. **[潜在问题] `risk_parity_position` 的 `target_volatility` 参数未使用**
   - 位置：`analysis_v2/risk/position.py:43`
   - 问题：参数存在但不影响计算结果
   - 建议：移除参数或在计算中使用

---

## 代码薄弱环节分析

### 1. risk/position.py — 无测试覆盖

该模块是纯计算模块，不依赖外部数据源，是最容易单元测试的模块之一，却完全没有测试。建议补充：
- Kelly 公式的已知值验证（参考标准 Kelly 计算表）
- risk_parity 的权重归一化性质验证
- 异常输入的防御性行为测试

### 2. signals/sentiment.py — try/except 掩盖错误

所有情绪计算函数都使用 `try: ... except: pass` 模式，这使得：
- 内部逻辑错误被静默忽略
- 测试无法通过异常捕获来验证错误处理
- 用户只看到 "计算失败" 的默认返回值，不知道具体原因

### 3. signals/rsrs.py — 回归退化未处理

当 beta 序列为常量时，z_score 的标准化分母为 0。代码通过 `pd.isna(z)` 跳过了这些情况，但：
- 没有记录日志或警告
- 用户不知道信号缺失是因为数据退化还是因为没有信号
- RSRS 对一字板行情的行为未文档化

### 4. core.utils.safe_divide — 关键基础设施

多个模块依赖 `safe_divide` 处理除零情况，但该函数的行为（返回 fill_value 还是 0）在不同场景下可能产生不同影响。需要更明确的文档。

---

## 环境清理

由于 workspace bash 不可用，以下清理步骤未能执行：

```bash
# 计划清理（未能执行）
cd "$REPO_DIR"
git worktree remove "$WORKTREE_DIR" 2>/dev/null || true
```

## 后续建议

1. 修复 workspace VM 的磁盘空间问题
2. 在环境恢复后运行：`python -m pytest tests/test_edge_case_risk_position_sentiment_rsrs_20260428.py -v`
3. 根据测试结果修复 `kelly_criterion` 的边界条件 bug
4. 为 `risk/position.py` 补充常规单元测试
5. 考虑将情绪计算函数的 `try/except: pass` 改为带日志的错误处理
