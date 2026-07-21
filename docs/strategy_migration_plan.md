# 策略统一迁移技术方案

**Status**: Proposed
**Date**: 2026-07-14
**Author**: opencode
**Related**: ADR-0003 (策略层统一), ADR-0004 (策略可对比性), ADR-0005 (策略清理调研)
**Scope**: `analysis_v2/strategies/` 全量 + `analysis_v2/backtesting/run_strategy_backtest` + `cli_commands/backtest.py`

---

## 0. TL;DR

**问题**：当前 34 个 `BaseStrategy` 子类使用两套并行接口、走两套并行回测路径、注册到两个并行 registry，导致策略不可对比、不可统一调参、不可统一评估。

**目标**：所有保留策略统一实现 `analysis_v2.strategies.protocol.Strategy`，统一走 `run_strategy_backtest` 回测，统一加入 `StrategyRegistry` 单注册表。

**工作量估算**：3-4 人日（清理后 9-13 个保留类，每类约 100-200 行迁移）。若不先做清理（ADR-0005），工作量 8-10 人日。

**风险**：迁移过程中保留策略的回测结果可能因协议差异产生 0.1-0.5% 数值偏差，需要回归测试锁住。

---

## 1. 现状与问题

### 1.1 两套接口并存

| 维度 | 旧 `BaseStrategy` | 新 `Strategy` Protocol |
|---|---|---|
| 定义位置 | `strategies/base.py` | `strategies/protocol.py` |
| 回测入口 | `BaseStrategy.run()` 自带 | `backtesting.run_strategy_backtest()` 外部驱动 |
| 信号 API | `generate_signals(factor, **kwargs)` | `compute_weights(ctx) -> DataFrame` |
| 持仓约束 | 内部维护 | 由 `BacktestConfig` 外部约束 |
| 调仓节奏 | `rebalance()` 内部循环 | 由 `RebalanceSchedule` 外部调度 |
| 注册 | `ALL_STRATEGIES` dict + `_register_builtin_strategies()` 自注册循环 | `StrategyRegistry.register()` 显式 |
| 已实现策略数 | ≈ 30 | 4 (regime S1-S4) + C7 |

### 1.2 策略继承现状（关键发现）

| 策略家族 | 继承 `BaseStrategy` | 继承 `Strategy` Protocol | 备注 |
|---|---|---|---|
| `templates.py` × 9 | ✅ | ✗ | 零业务调用，自注册循环自己注册自己 |
| `legacy/strat_01..19_*.py` × 19 | ✅ | ✗ | 16 个从未被实例化（仅 `_LEGACY_META` 元数据登记），3 个 (11/12/13) 有 weak OOS 证据 |
| 顶层 `strategies/*.py` × 10 | ✅ | ✗ | `ETFAlphaTwoLayer` 唯一被 CLI 显式调用 |
| `strategies/regime/*.py` × 4 | ✗ | ✅ | 已是 Protocol |
| `production/c7_*` | ✗ (via adapter) | ✅ | 走 Adapter 桥接 |

**结论**：33/34 个旧 `BaseStrategy` 子类需要决定迁移/归档。已经走新 Protocol 的 4 个 regime + C7 不在本次范围。

### 1.3 现状下策略不可对比的根因

1. **回测路径分叉**：旧类走 `strategy.run()` 自带循环，新类走 `run_strategy_backtest` — 两条路径的成本模型、调仓时点、现金处理、前视偏差防护实现不同
2. **registry 双轨**：`ALL_STRATEGIES` dict (旧) vs `StrategyRegistry._entries` (新) — 同一策略名可能两边都有或只有一边
3. **配置传递不一致**：`BaseStrategy.on_init(config)` 用 dict 鸡肋式传参，`Strategy.compute_weights(ctx)` 用结构化 `BacktestContext`
4. **持仓/调仓耦合在策略内部**：旧类自己定 30 只持仓、20d 调仓，新类由外部 `BacktestConfig` 决定 — 导致同一组参数在两条路径下结果不同

---

## 2. 目标架构

### 2.1 单一接口

```
所有保留策略
    │
    ├─ 实现 analysis_v2.strategies.protocol.Strategy
    │  └─ compute_weights(ctx: BacktestContext) -> DataFrame  # date×symbol 持仓权重
    │
    ├─ 注册到 strategy_registry (单实例)
    │  └─ register(cls, name, metadata=StrategyMeta)
    │
    └─ 回测统一走 run_strategy_backtest(strategy, config)
       └─ BacktestConfig(top_k, rebalance, cost_bps, ...)
```

### 2.2 单一 registry

`ALL_STRATEGIES` 退化为 `strategy_registry.list_strategies()` 的只读视图，不再独立维护。

### 2.3 单一回测路径

废弃 `BaseStrategy.run()`，保留类全部重写为 `compute_weights` 实现。回测、调仓、成本、调样由 `run_strategy_backtest` 统一处理。

---

## 3. 保留策略清单（来自 ADR-0005）

| # | 类 | 复杂度 | 迁移工作量 | 关键依赖 |
|---|---|---|---|---|
| 1 | `StrategyA_Base` + `STRATEGY_A_CLASSES` | 中（已 config-driven） | 0.5 人日 | `STRATEGY_A_CONFIGS` dict |
| 2 | `ETFAlphaTwoLayer` | 中 | 0.5 人日 | `cli_commands/beta.py:642,681` 直接实例化 |
| 3 | `ETFRotationRSRSStrategy` | 高 | 0.5 人日 | `signals.RSRS` |
| 4 | `ETFKalmanRotationStrategy` | 高 | 0.5 人日 | `pykalman` |
| 5 | `ETFMomentumGatedStrategy` | 中 | 0.3 人日 | ETF 池 + momentum gate |
| 6 | `RFScore7PB10Strategy`（若用户保留） | 高（537 行） | 0.7 人日 | 7 因子 + PB/质量打分 |
| 7 | `SecondBoardStrategy`（若用户保留） | 中（226 行） | 0.3 人日 | 创业板过滤 |

**待用户决策的 7 个观望策略**（ADR-0005 §5）按用户回复动态增减。

---

## 4. 迁移工作分解

### Phase 0 — 准备（0.5 人日）

| 步骤 | 验证 |
|---|---|
| 0.1 跑 `pytest tests/strategies/ -v` 记录基线绿测试清单 | 输出 baseline.txt |
| 0.2 跑 `analysis-v2 backtest run --strategy <每个保留策略>` 保存 7 份 result.json 作为基准 | 输出 `data_cache/temp/backtest/baseline_pre_migration/` |
| 0.3 在 `tests/strategies/test_regression_<classname>.py` 锁住关键指标（Sh, AnnRet, MDD, NAV 终值） | 测试红 → 蓝后保护迁移不破坏表现 |

### Phase 1 — 注册层合并（0.5 人日）

**目标**：消除 `ALL_STRATEGIES` 与 `StrategyRegistry` 双轨。

```python
# analysis_v2/strategies/registry.py

# 删除：562-680 的 _register_builtin_strategies() 自注册循环
# 删除：569-592 的 templates 9 类 import + register 循环
# 删除：649-680 的 _value_defense (Strat11/12/13) 注册区块

# 改写：ALL_STRATEGIES 改为 strategy_registry.list_strategies() 的只读视图
def list_strategies() -> dict[str, StrategyMeta]:
    return strategy_registry.list_strategies()
```

**验证**：
- `analysis-v2 strategy picks` 列出保留策略子集，不含归档的 25 个
- `pytest tests/strategies/test_registry.py -v` 全绿
- `grep -rn "ALL_STRATEGIES\[" analysis_v2/` 无引用

### Phase 2 — `StrategyA_Base` 迁移（0.5 人日）

**当前结构**（`strategies/strategy_a.py`）：
- `StrategyA_Base(BaseStrategy)` 抽象基类 + 6 个具体子类 (S8_GrowthDefense 等) 由 `STRATEGY_A_CONFIGS` dict 驱动
- 已是 config-driven，迁移代价最小
- 子类通过 `STRATEGY_A_CLASSES` dict 自动构造

**迁移方案**：

```python
# 新 strategy_a_v2.py
class StrategyA(Strategy):
    """Config-driven factor-weight composite strategy.
    
    Replaces StrategyA_Base + STRATEGY_A_CLASSES with a single class
    that takes StrategyMeta as construction parameter.
    """
    def __init__(self, config_name: str):
        self._meta = STRATEGY_A_CONFIGS[config_name]
        self._weights = self._meta.weights
    
    def compute_weights(self, ctx: BacktestContext) -> pd.DataFrame:
        # 1. 从 ctx.factors 取每个因子面板
        # 2. 截面 z-score 标准化
        # 3. 按 self._weights 加权
        # 4. 取 Top-K (从 ctx.config.top_k)
        # 5. 等权 → 持仓权重
        ...
```

**注册**：
```python
for config_name in STRATEGY_A_CONFIGS:
    strategy_registry.register(
        lambda cn=config_name: StrategyA(cn),
        name=config_name,
        metadata=StrategyMeta(name=config_name, ...)
    )
```

**验证**：
- `tests/strategies/test_strategy_a_registration.py` 改造后全绿
- `test_regression_strategy_a.py` 锁住的 Sh / AnnRet 数值偏差 < 0.001

### Phase 3 — ETF 家族迁移（1 人日）

涉及 4 个 ETF 策略：`ETFAlphaTwoLayer` / `ETFRotationRSRSStrategy` / `ETFKalmanRotationStrategy` / `ETFMomentumGatedStrategy`。

**通用迁移模式**：

```python
# 旧
class ETFRotationRSRSStrategy(BaseStrategy):
    def generate_signals(self, factor, **kwargs):
        # 内部维护 ETF 池、RSRS 择时、止损、调仓节奏
        ...
    def run(self):
        # 自带回测循环
        ...

# 新
class ETFRotationRSRS(Strategy):
    def __init__(self, etf_pool: list[str], rsrs_window: int = 18):
        self._etf_pool = etf_pool
        self._rsrs_window = rsrs_window
    
    def compute_weights(self, ctx: BacktestContext) -> pd.DataFrame:
        # 1. 从 ctx.close 取 ETF 池收盘
        # 2. 计算 RSRS slope / z-score
        # 3. 用 ctx.rebalance_dates 决定调仓日
        # 4. 返回 date×symbol 持仓权重 (现金去向由 ctx.config 处理)
        ...
```

**关键差异点**（每个 ETF 策略需要单独处理）：

| 策略 | 自带逻辑中需移除 | 移到 BacktestConfig |
|---|---|---|
| `ETFAlphaTwoLayer` | 2 层 alpha 合成 + 调仓 | `top_k`, `rebalance_days` |
| `ETFRotationRSRSStrategy` | RSRS 斜率 + 止损 + 现金 ETF | `top_k`, `rebalance_days`, `stop_loss` |
| `ETFKalmanRotationStrategy` | Kalman filter state + 调仓 | `top_k`, `rebalance_days` |
| `ETFMomentumGatedStrategy` | 动量门控阈值 + 调仓 | `top_k`, `rebalance_days`, `gate_threshold` |

**cli_commands/beta.py 改动**（`ETFAlphaTwoLayer` 唯一显式调用方）：

```python
# 旧
from analysis_v2.strategies.etf_alpha_two_layer import ETFAlphaTwoLayer
strategy = ETFAlphaTwoLayer()
strategy.on_init(config)
result = strategy.run()

# 新
from analysis_v2.strategies.registry import strategy_registry
strategy = strategy_registry.get("ETFAlphaTwoLayer")
result = run_strategy_backtest(strategy, config)
```

**验证**（每个 ETF 策略一份契约测试）：
- `test_regression_etf_rotation_rsrs.py` 锁住 Sh / AnnRet / MDD
- `test_regression_etf_kalman_rotation.py`
- `test_regression_etf_momentum_gated.py`
- `test_regression_etf_alpha_two_layer.py`

### Phase 4 — 可选策略迁移（0.5-1 人日）

`RFScore7PB10Strategy` (537 行) / `SecondBoardStrategy` (226 行) — 仅在用户决定保留时迁移。

**迁移模式同 Phase 3**，但代码量大，建议各拆 0.3-0.5 人日。

### Phase 5 — CLI 接线（0.3 人日）

`cli_commands/backtest.py:1453-1528` 已有 `StrategyA_Base` 实例化分支，需要移除：

```python
# 删除 cli_commands/backtest.py:1453-1490 的 STRATEGY_A_CONFIGS 特殊分支
# 统一走 strategy_registry.get(args.strategy_name) + run_strategy_backtest
```

`cli_commands/beta.py:642,681` 同步改造。

### Phase 6 — 清理（0.2 人日）

| 动作 | 位置 |
|---|---|
| `git mv` 旧 `strategies/templates.py` 到 `_archive/` | （若 ADR-0005 已未做）|
| `git mv` `backtesting/strategies.py` 到 `_archive/` | 与 templates 同名重复类 |
| 删除 `strategies/base.py` 中的 `BaseStrategy.run()` | 保留 `BaseStrategy` 作为可选 ABC 但 `run` 抛 `NotImplementedError` |
| 更新 `strategies/__init__.py` re-export 清单 | 删除 templates / 已归档类 |
| 更新 AGENTS.md 任务模式表 | 旧 `BaseStrategy` 子类名映射到新名 |

---

## 5. 测试与回归保护

### 5.1 回归测试基线

每个保留策略 1 份契约测试 + 1 份绩效回归测试：

```
tests/strategies/
├── test_strategy_a_registration.py         # 已有，改造
├── test_regression_strategy_a.py            # 新增
├── test_regression_etf_rotation_rsrs.py    # 新增
├── test_regression_etf_kalman_rotation.py  # 新增
├── test_regression_etf_momentum_gated.py   # 新增
├── test_regression_etf_alpha_two_layer.py  # 新增
├── test_regression_rf_score_7_pb_10.py     # 若保留
└── test_regression_second_board.py          # 若保留
```

### 5.2 绩效回归测试模板

```python
# tests/strategies/test_regression_etf_rotation_rsrs.py
import pytest
from analysis_v2.strategies.registry import strategy_registry
from analysis_v2.backtesting.run_strategy_backtest import (
    run_strategy_backtest, BacktestConfig,
)

class TestETFRotationRSRSRegression:
    @pytest.mark.slow
    def test_oos_sharpe_within_tolerance(self):
        strategy = strategy_registry.get("ETFRotationRSRS")
        config = BacktestConfig(
            start="2018-01-01", end="2025-12-31",
            top_k=5, rebalance_days=20, cost_bps=3,
        )
        result = run_strategy_backtest(strategy, config)
        # 锁住基线：迁移前的 Sh / AnnRet / MDD
        assert result.metrics["sharpe"] == pytest.approx(0.55, abs=0.05)
        assert result.metrics["annual_return"] == pytest.approx(0.12, abs=0.02)
        assert result.metrics["max_drawdown"] == pytest.approx(-0.30, abs=0.05)
```

### 5.3 容差

| 指标 | 容差 | 理由 |
|---|---|---|
| Sharpe | ±0.05 | 调仓时点差异 |
| Annual Return | ±2% | 成本模型差异 |
| Max DD | ±5% | 调仓日差异 |
| 终值 NAV | ±3% | 复利累积 |

超过容差 = 迁移 bug，必须修而不是放宽。

---

## 6. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 新旧回测路径成本模型差异导致 base 数据不可用 | 中 | Phase 0 先在旧路径锁基线，迁移后用相同 cost_bps / rebalance / top_k 比对 |
| `STRATEGY_A_CLASSES` dict 自动构造改为单类 + init 参数，CLI 调用方式变化 | 中 | 保留 `STRATEGY_A_CONFIGS` dict 不变，仅类名 `StrategyA_Base` → `StrategyA`，所有 import 路径同步改 |
| `ETFAlphaTwoLayer` 被 `cli_commands/beta.py` 显式实例化 | 高 | Phase 5 单独 PR 改这一处，契约测试先锁指标 |
| `tests/backtesting/test_strategy_a_registration.py` 100+ 行依赖旧 ABC 抽象 | 低 | 改造为同名新测试，断言抽象基类不可注册保留 |
| 归档后用户突然要跑某个 legacy 策略 | 低 | git mv 到 `_archive/` 而非 `rm`，可一键回滚 |

---

## 7. 执行节奏建议

```
Day 1 morning: Phase 0 (基线锁) + Phase 1 (registry 合并)
Day 1 afternoon: Phase 2 (StrategyA 迁移 + 契约测试绿)
Day 2 morning: Phase 3 (4 个 ETF 策略迁移)
Day 2 afternoon: Phase 3 契约测试 + Phase 5 CLI 接线
Day 3 morning: Phase 4 (可选策略迁移)
Day 3 afternoon: Phase 6 清理 + 全量 pytest
```

每个 Phase 单独 PR / commit，方便回滚。

---

## 8. 验收标准

- [ ] `pytest tests/strategies/ -v --no-cov` 全绿（含新增的 6+ 份契约测试）
- [ ] `pytest -m "not slow"` 全绿
- [ ] `analysis-v2 strategy picks` 列出保留策略，不含任何 `_archive/` 下的类
- [ ] `analysis-v2 backtest run --strategy <保留策略>` 在新路径下输出与基线偏差 < 容差
- [ ] `grep -rn "BaseStrategy\.run\(\)" analysis_v2/` 0 命中（除 `_archive/`）
- [ ] `grep -rn "from analysis_v2\.strategies\.templates import" analysis_v2/ scripts/` 0 命中
- [ ] `grep -rn "from analysis_v2\.strategies\.legacy import" analysis_v2/ scripts/` 0 命中（除 `_archive/`）
- [ ] `mypy analysis_v2/strategies/` 0 error
- [ ] `ruff check analysis_v2/strategies/` 0 error

---

## 9. 待用户决策项

1. **是否同意先做 ADR-0005 的清理（归档 21 个文件）再做本方案？** 否则工作量翻倍到 8-10 人日
2. **7 个观望策略中要保留哪些？** 直接决定 Phase 4 工作量
3. **`BaseStrategy` 是否完全删除？** 推荐保留为 `NotImplementedError` 占位，避免反射调用残留；激进方案可直接删除
4. **回归测试容差是否接受 §5.3 标准？** 若需更严，需要先在新旧路径下做差分对比再定容差
5. **迁移过程是否分多个 PR？** 推荐 6 个 PR 对应 6 个 Phase；如果偏好单 PR，需要更强 review

---

## 10. 不在本方案范围

- 性能优化（Strategy 当前实现可能比 BaseStrategy 慢 10-15%，留给后续单独 PR）
- 评估指标扩展（IC / IR / group returns 由 `FactorEval` 独立处理，不改）
- 新策略开发（本方案只迁移保留的老策略）
- `ml/platform/components/strategy/` 的 ML 平台策略注册（独立子系统，不改）
