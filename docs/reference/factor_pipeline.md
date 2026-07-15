# 因子流水线（生成 → 评测 → 合成）

CLAUDE.md 速查表步骤 1-5 的可复用实现。以前需要手动跑 4-5 条命令再人工判定，
现在一条命令/一次调用跑完，输出逐阶段 pass/fail + verdict 的一页报告。

## 三个入口

### 1. CLI（推荐）

```bash
# 评测缓存中已有的因子，并与 P6 基准组合对比
analysis-v2 research pipeline --factor pb_ratio --start 2023-01-01 --end 2025-12-31

# 新因子：先用表达式生成（计算 + 缓存），再评测（= 生成阶段）
analysis-v2 research pipeline --factor my_vol_factor \
  --formula "rank(-1 * ts_std(close, 20))" \
  --start 2023-01-01 --end 2025-12-31

# 只跑评测（步骤 1-4），跳过组合对比
analysis-v2 research pipeline --factor pb_ratio --start 2023-01-01 --end 2025-12-31 --no-baseline

# 覆盖阈值 / JSON 输出
analysis-v2 research pipeline --factor pb_ratio --start 2023-01-01 --end 2025-12-31 \
  --thresholds '{"ic_min": 0.02}' --json
```

### 2. 统一 API（Agent / 脚本）

```python
from analysis_v2.api import do

result = do(
    "factor_pipeline",
    factor="my_vol_factor",
    formula="rank(-1 * ts_std(close, 20))",   # 可选：生成阶段
    start="2023-01-01",
    end="2025-12-31",
    baseline="P6_SecondSalaryV1",             # 默认，None 跳过步骤5
)
print(result["verdict"])    # accept_replace / accept_add / backup / redundant / ...
print(result["markdown"])   # 一页报告
```

### 3. 核心函数（自备面板 / 单测）

```python
from analysis_v2.backtesting.factor_gauntlet import run_factor_gauntlet

report = run_factor_gauntlet(factor_panel, returns_panel,
                             baseline_panels={"prod_low_close_var": ...})
```

## 阶段与判定（默认阈值 = CLAUDE.md 标准）

| 阶段 | 复用设施 | 通过条件 | 失败 verdict |
|------|----------|----------|--------------|
| 1. IC 初筛 | `FactorEval.ic` / `ic_summary` | IC_mean > 0.03 且 ICIR > 0.5 | `reject_weak_ic` |
| 2. 逐年稳定 | 日 IC 按年分拆 | 每年 IC > 0.02 | `hold_unstable` |
| 3. Walk-Forward | `walk_forward_backtest` | OOS Sharpe > 0.8 且衰减 < 0.5（绝对或相对） | `hold_overfit` |
| 4. 单因子回测 | `FactorEval.long_short` + `calculate_metrics` | top-bottom 年化 > 10% 且多空夏普 > 0.8 | `hold_weak_selection` |
| 5a. 冗余度 | IC 序列相关性 | 与基准各因子相关性 ≤ 0.7 | `redundant` |
| 5b. 组合对比 | `strategy_compose.backtest_strategy` | 替换最弱因子夏普提升 > 5% → `accept_replace`；加入后组合 IC 提升 > 0.01 → `accept_add` | `backup`（备选） |

补充行为：

- **方向自动判定**：IC 为负时自动翻转因子符号继续评测，报告标注 `direction=-1`。
- **边界情况**：指标距阈值 < 10% 时标注 ⚠️边界 —— 只有这种情况才需要问用户。
- **报告落盘**：Markdown 报告默认写入 `data_cache/temp/evaluation/factor_pipeline_<name>_<ts>.md`。
- 阈值可通过 `GauntletThresholds` / `--thresholds` JSON 覆盖，键名见
  `analysis_v2/backtesting/factor_gauntlet.py`。

## 分层

- 核心判定 `analysis_v2/backtesting/factor_gauntlet.py`（Layer 2）：只吃内存面板，
  无缓存/策略注册表依赖，可直接喂合成数据（见 `tests/backtesting/test_factor_gauntlet.py`）。
- 数据加载与名称解析在 Layer 3：`analysis_v2.api.factor_pipeline`（FactorCache、
  `custom_factor` 表达式生成、`ALL_STRATEGIES` 基准解析）与 CLI `research pipeline`。

写新的因子评测/筛选脚本前先用这条流水线；不满足需求时扩展
`GauntletThresholds` 或在 `factor_gauntlet.py` 加阶段，不要在 `scripts/` 重写。
