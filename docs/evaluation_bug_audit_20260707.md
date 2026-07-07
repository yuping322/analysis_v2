# Evaluation 包审计报告

> 审计时间：2026-07-07
> 审计范围：`analysis_v2/evaluation/`（95 .py 文件，37,000 行）
> 审计方法：10 个子 agent 并行分析 + 验证命令复现

---

## P0 — 运行时崩溃（import 不报错，调用才崩）

### Bug A1: `statistics/_types.py` 缺 `import dataclasses`

- **文件：** `analysis_v2/evaluation/statistics/_types.py:14, 407`
- **根因：** L407 调用 `dataclasses.fields(self)` 但只有 `from dataclasses import dataclass, field`
- **复现：**
  ```bash
  uv run python3 -c "from analysis_v2.evaluation.statistics._types import EvaluationResult; EvaluationResult(factor_name='x').to_dict()"
  # NameError: name 'dataclasses' is not defined
  ```
- **影响：** `EvaluationResult.to_dict()` 崩溃。`EvaluationResult` 是评估主结果类型，被 `UnifiedEvaluator` 返回、报告生成器消费
- **状态：** ✅ 已修复（加 `import dataclasses`）

### Bug A2: `statistics/factor_returns.py` 缺 import

- **文件：** `analysis_v2/evaluation/statistics/factor_returns.py:11, 76, 80`
- **根因：** L76 调用 `annualized_return(spread, 252)`，L80 调用 `max_drawdown(spread)`，但文件未 import `analysis_v2.core.metrics`
- **复现：** 调用 `compute_factor_returns()` 走到 spread 计算时崩
- **影响：** `compute_factor_returns()` 被 `__init__.py` re-export，是面板收益分析主入口
- **状态：** ✅ 已修复（加 `from analysis_v2.core.metrics import annualized_return, max_drawdown`）

---

## P1 — Gate 系统空壳 / 误导性逻辑（5 处）

### Bug B1: `CrossAssetGate` 永远空壳

- **文件：** `gates/cross_asset_gate.py:33-40, 72-75`
- **问题：** `_try_load_asset_data` 硬编码 `return {"available": False}`；`passed=True, score=0.5` 永远通过
- **影响：** 证书中的 cross_asset 字段是虚假通过状态
- **修复：** (A) 改为真实目录扫描检测 + `passed=multi_asset_available`

### Bug B2: `WQGate` 默认 mock 模式生成假分

- **文件：** `gates/wq_gate.py:36, 78-94`
- **问题：** `mode="mock"` 用 `random.gauss` 生成虚假 Sharpe/Fitness；L79 ic_mean 实际是因子值均值而非 IC 均值
- **影响：** 证书中 wq_sharpe/wq_fitness 是假数据
- **修复：** (A) 默认改 `mode="off"`，直接 skip 不造假

### Bug B3: `CalibrationGate` 校准空载

- **文件：** `gates/calibration_gate.py:26, 149-160, 180`
- **问题：** `_load_calibrator` 只 try import 后返回 `{"calibrator_found": True}`，未真实拟合；`fit_date="2026-06-03"` 永远 unhealthy
- **影响：** 证书中永远标"校准漂移不健康"但从未真实校准
- **修复：** (B) 先改 `_DEFAULT_CALIBRATION["fit_date"]` 为动态生成

### Bug B4: `CrossPoolGate` ctx.cache["expression"] 永远 None

- **文件：** `gates/cross_pool_gate.py:95, 117-118` + `reporting/unified.py:148-159`
- **问题：** `unified.py` 构造 `GateContext(cache={})` 不注入 `spec.expression`，gate 永远空跑
- **影响：** 跨池因子评估永远空跑、永远 `passed=False`
- **修复：** (B) `unified.py:148` 注入 `cache={"expression": spec.expression or ""}`

### Bug B5: `eval run` 默认只跑 quality_gate 1 个

- **文件：** `cli_commands/factor/_eval_cmds.py:148` + `cli/config.py:211`
- **问题：** 13 个 gate 中 12 个永远不被运行，B1-B4 的 bug 永远不被发现
- **修复：** Step 2 扩大到 `["quality_gate", "fdr", "regime", "calendar", "dsr", "pbo"]`

---

## P2 — 真实代码 Bug（审计副产品）

### Bug C1: `funnel.py` Stage enum 不存在

- **文件：** `reporting/strategy_lifecycle/funnel.py:40` + `reporter.py:53`
- **问题：** 引用 `Stage.VERIFIED` / `Stage.PRODUCTION`，但 `config.py` 的 enum 只定义了 `RESEARCH/CANDIDATE/PAPER/LIVE`
- **影响：** 整个子包 575 行不可用

### Bug C2: `base.py` GateRegistry 静默吞异常

- **文件：** `gates/base.py:47-53`
- **问题：** register 方法 catch-all，gate __init__ 失败时用 `__name__` 兜底，不报错

### Bug C3: `wq_gate.py:79` ic_mean 误用

- **问题：** mock 模式 wq_sharpe 用的 ic_mean 实际是因子值均值

### Bug C4: `adversarial_gate.py:31-39` 数据不足给满分

- **问题：** returns < 10 时 `passed=True, score=1.0`，语义反直觉

---

## P3 — 死代码（0 外部调用方）

### D1: 整文件级死代码（8 项，~2000 行）

| ID | 目标 | 行数 | 备注 |
|----|------|------|------|
| D1.1 | `reporting/strategy_lifecycle/` 子包（6 文件） | 575 | 含 Bug C1 |
| D1.2 | `reporting/evaluation_backtest_bridge.py` | 244 | 4 函数全死 |
| D1.3 | `reporting/factor_pool_routing.py` | 92 | 2 函数全死 |
| D1.4 | `reporting/strategy_comparator.py` | 234 | 1 函数全死 |
| D1.5 | `protocol/` 子包 | 17 | 仅测试引用 |
| D1.6 | `cost_adjustment.py` | 229 | 仅测试引用 |
| D1.7 | `statistics/pool_selection.py` | 103 | 2 函数全死 |
| D1.8 | `statistics/regime/{heatmap,all_weather,config}.py` | 254 | 8 符号全死 + 双实现漂移 |

### D2: 函数级死代码（28 个，~500 行）

| 文件 | 个数 | 死函数 |
|------|------|--------|
| `statistics/monitoring.py` | 7 | `determine_escalation`, `email_alert_handler`, `log_alert_handler`, `register_alert_handler`, `render_daily_check_ascii`, `render_weekly_trend_ascii`, `slack_alert_handler` |
| `statistics/quality_gate.py` | 3 | `quantile_turnover`, `factor_rank_autocorrelation`, `compute_mean_returns_spread` |
| `statistics/calibration_drift.py` | 2 | `save_snapshot`, `load_latest_snapshot` |
| `statistics/pbo.py` | 1 | `compute_pbo_monte_carlo` |
| `statistics/fdr.py` | 1 | `out_of_sample_test` |
| `market_assessment/dim_report.py` | 2 | `report_one_shot`, `report_daily_view` |
| `market_assessment/dim_significance.py` | 1 | `run_all` |
| `reporting/eight_dimensions.py` | 4 | `compute_per_date_ic`, `evaluate_all_dimensions`, `cross_regime_evaluation`, `format_8d_report` |
| `factor_quality/comprehensive.py` | 1 | `run_comprehensive_validation` |
| `factor_quality/cleaning.py` | 1 | `run_factor_cleaning_verification` |

### D3: 半死文件

| 文件 | 行数 | 处理建议 |
|------|------|---------|
| `reporting/evaluate_defense_alpha_theme.py` | 2009 | 标记 deprecated，因子配方已迁至 `factors/defense_*.py` |

---

## P4 — 架构违规

### E1: 49 处 `pd.read_parquet` 绕过 FactorCache

**重灾区**：`cli/loader.py`(6), `factor_loader.py`(6), `evaluate_defense_alpha_theme.py`(12), `fast_batch_evaluator.py`(4), `composite/builder.py`(3), `scoring_rules.py`(5)

### E2: `composite/builder.py` 自实现 50+ 因子计算

378 行的 `load_panels()` 手工实现 30+ 技术指标，绕过 factor_batch

### E3: `_OUT_DIR` 路径穿越层级不一致

`composite/builder.py:31` 用 3 级 `..`，`composite/core.py:30` 用 4 级 `..`

### E4: regime 双实现漂移

`heatmap.py` 和 `all_weather.py` 各自定义 `identify_all_weather` / `identify_extreme_dependent`
，返回签名不同

---

## P5 — 重复/未合并实现

| ID | 重复对 | 方案 |
|----|--------|------|
| F1 | `factor_comparison/full_compare` vs `factor_quality/compare` | 合并 |
| F2 | `eight_dimensions.compute_orthogonality` vs `statistics.orthogonality` | 标记废弃 |
| F3 | 两条评估管道 (`market assess` old vs `assess-run` new) | 删旧管道 |
| F4 | `DataLoader` vs `factor_loader` 双实现 | DataLoader 标 deprecated |

---

## P6 — 模块导出问题

| ID | 问题 | 修复 |
|----|------|------|
| G1 | `FactorEval` 不在 `evaluation/__init__.py` 导出 | 加 `from .unified import FactorEval` |
| G2 | `statistics/__init__.py.__all__` 用 `dir()` 泄露模块对象 | 改为静态 `__all__ = [...]` |
| G3 | `regime/` 子包未在 `statistics/__init__.py` re-export | 不修（全路径 import 已明确） |

---

## P7 — 测试覆盖黑洞

| 模块 | 覆盖 | 建议 test |
|------|------|-----------|
| `gates/`（13 个 gate） | 1/13 | 3 个新 test 文件，~60 个 test 函数 |
| `statistics/pbo.py` | 0 | 6 个 test：normal/boundary/deterministic |
| `reporting/strategy_lifecycle/` | 0 | 与死代码同步删 |
| `regime/classifier.py` | 0 直接 test | 1 个 test：4 regime 标签正确 |
| `composite/clustering.py` | 间接 | 1 个 direct test |

---

## 修复优先级

```
Week 1:  P0 Bug 修复 + 死代码删除
Week 2:  Gate 空壳修复 (B1-B5)
Week 3:  重复实现合并 + 模块导出 + statistics 子包重构
Week 4:  测试补全
```

---

## 当前修复状态

- ✅ 已修复：A1, A2（2 个 import Bug）
- ⏳ 待修复：B1-B5, C1-C4, D1-D3, E1-E4, F1-F4, G1-G3
- 待删除死代码：~2,500 行（占 evaluation 包 6.7%）
- 待补 test：~80 个

---

## 关键验证命令

```bash
# Bug A1 验证
uv run python3 -c "from analysis_v2.evaluation.statistics._types import EvaluationResult; print(EvaluationResult(factor_name='x').to_dict())"

# Bug A2 验证
uv run python3 -c "
import numpy as np, pandas as pd
from analysis_v2.evaluation.statistics.factor_returns import compute_factor_returns
factor = {'f1': pd.DataFrame(np.random.randn(100,5), index=pd.date_range('2026-01-01', periods=100), columns=list('ABCDE'))}
ret = pd.DataFrame(np.random.randn(100,5), index=factor['f1'].index, columns=factor['f1'].columns)
print(compute_factor_returns(factor, ret).columns.tolist())
"

# 死代码扫描
grep -rn "compute_pbo_monte_carlo\|out_of_sample_test\|run_comprehensive_validation" analysis_v2/ --include="*.py" | grep -v "evaluation/statistics/" | wc -l

# 跑全量 test
pytest tests/evaluation/ -v -m "not slow and not network"
ruff check analysis_v2/evaluation/
```
