# Strategy Cleanup & Migration Plan

**Status**: Proposed
**Date**: 2026-07-14
**Author**: opencode
**Related ADRs**: ADR-0003 (策略层统一), ADR-0004 (策略可对比性), ADR-0005 (策略清理调研)
**Companion**: [ADR-0005 策略清理调研](../docs/adr/0005-strategy-cleanup-audit.md) — 调研依据与逐策略决策

---

## 0. TL;DR

- BaseStrategy 子类当前 34 个，**65% 是死代码或弱代码**：
  - 9 个 `templates.py` 模板类零业务调用
  - 19 个 `legacy/strat_01..19` 中 16 个从未被 import，3 个 walkforward OOS Sharpe 0–1
  - 顶层 4 个 (`FScoreQuality`、`RFScore7PB10`、`SecondBoard`、`CuratedCombo`)
    self-register 但无调用无证据
- 直接归档 21 个文件，把 BaseStrategy 子类从 34 降到 9；再用本方案 §3 的 4 步法把 9 个保留策略迁到 `Strategy` Protocol
- **预估工作量**：3–4 人日（清理 0.5 天 + 迁移 2 天 + 测试与回测回归 1 天）
- **合并后结构**：单一 `Strategy` Protocol + `BaseStrategyAdapter` 兼容桥 + `run_strategy_backtest` 唯一回测入口

---

## 1. 现状摘要（为什么要做）

### 1.1 三套并行接口

| 接口 | 位置 | 调用入口 | 现存策略数 |
|---|---|---|---|
| `BaseStrategy` (老) | `analysis_v2/strategies/base.py` | `strategy.on_init(config) → strategy.run()` + 各策略自定义 `generate_signals` | 30+ |
| `Strategy` Protocol (新) | `analysis_v2/strategies/protocol.py` | `run_strategy_backtest(strategy, ...)` | 4 (regime S1–S4) + C7 |
| `StrategyMeta` (元数据) | `analysis_v2/strategies/config.py` | `ALL_STRATEGIES` dict + `strategy picks` | 60+ entries |

**问题**：
1. BaseStrategy 子类和 Strategy Protocol 实现两套逻辑，回测管线分叉
2. 大量 BaseStrategy 子类仅注册了 `StrategyMeta` 但类从未 import，实际从未运行回测（详见 ADR-0005 §6.1）
3. 9 个 templates 类与 `backtesting/strategies.py` 同名类**两套重复实现**

### 1.2 继承现状

```
BaseStrategy
├─ StrategyA_Base (strategies/strategy_a.py)
│   └─ 6 个 *_Alpha 子类由 STRATEGY_A_CONFIGS 动态生成
├─ 9 个 templates.py 模板 ← 零调用
├─ 19 个 legacy/strat_01..19  ← 16 个零 import，3 个有 OOS 数据但弱
├─ 4 个顶层 (FScoreQuality, RFScore7PB10, SecondBoard, CuratedCombo) ← 0 证据
├─ 6 个 ETF (ETFRotationRSRS, ETFKalman, ETFMomentumGated, ETFAlphaTwoLayer, ...)
│   ← 4 个无证据，ETFAlphaTwoLayer 被 cli_commands/beta.py 显式调用
└─ 4 个 regime/* 已直接走新 Protocol，不继承 BaseStrategy
```

### 1.3 绩效证据（来自 ADR-0005 调研）

- **保留证据**：production P4/P6 Sharpe 0.96–1.27（unified_strategy_comparison）；C7 Sharpe 0.96；ETFAlphaTwoLayer 被 `cli_commands/beta.py` 实例化
- **弱证据**：Strat11/12/13 walkforward OOS Sharpe 0–1，多次返回 0% 收益
- **无证据**：Strat01–10、14–19；4 个 ETF 顶层策略；RFScore7/PB10、SecondBoard、CuratedCombo

---

## 2. 目标终态

### 2.1 单一接口

```python
# analysis_v2/strategies/protocol.py （已存在，扩容）
class Strategy(Protocol):
    name: str
    version: str
    def generate_signals(self, ctx: StrategyContext) -> Signals: ...
    def on_rebalance(self, signals: Signals, prev_positions: Positions) -> Positions: ...
```

所有可回测策略**只**实现 `Strategy` Protocol。`BaseStrategy` 不再被业务继承，仅 `BaseStrategyAdapter` 内部持有以兼容未迁移代码。

### 2.2 单一注册表

```
analysis_v2/strategies/
├── protocol.py            # Strategy + StrategyContext + Signals
├── registry.py            # 唯一 strategy_registry（Strategy 实例）
├── adapter.py             # BaseStrategyAdapter: BaseStrategy → Strategy
├── config.py              # StrategyMeta（仅元数据，供 discovery）
├── backtest_runner.py     # run_strategy_backtest（唯一回测入口）
├── production/            # 保留：表驱动 P1-P11 + C5/C6/C7
├── regime/                # 保留：S1-S4
├── strategy_a.py          # 保留：StrategyA_Base + 6 配置（迁 Protocol）
├── etf_rotation/          # 保留：4 个 ETF 策略（迁 Protocol）
├── etf_alpha_two_layer.py # 保留：被 beta.py 调用（迁 Protocol）
├── second_board_strategy.py        # 观望：用户决策（见 §5）
├── rfscore7_pb10_strategy.py       # 观望：用户决策
└── _archive/              # 归档目录
    ├── templates.py
    ├── fscore_quality.py
    ├── curated_combo.py
    └── legacy/strat_01..19_*.py
```

### 2.3 调用方契约

| 调用方 | 当前路径 | 迁移后路径 |
|---|---|---|
| `analysis-v2 backtest run --strategy <name>` | `cli_commands/backtest.py:1484` (BaseStrategy 分支) | `backtest_runner.run(strategy, ctx)` |
| `analysis-v2 strategy picks` | `registry.ALL_STRATEGIES` | `registry.strategy_registry.list()` |
| `evaluate_factor()` 集成回测 | 直接调 `BaseStrategy.run()` | `run_strategy_backtest()` |
| `scripts/*_compare.py` | 自己 instance + on_init + run | import `backtest_runner.run` |

---

## 3. 迁移步骤（4 步法）

### Step 0 — 归档清理（半天）

按 ADR-0005 §4 的清单归档 21 个文件：

```bash
mkdir -p analysis_v2/strategies/_archive/legacy
git mv analysis_v2/strategies/templates.py                analysis_v2/strategies/_archive/
git mv analysis_v2/strategies/fscore_quality.py            analysis_v2/strategies/_archive/
git mv analysis_v2/strategies/curated_combo.py             analysis_v2/strategies/_archive/

for f in analysis_v2/strategies/legacy/strat_{01,02,03,04,05,06,07,08,09,10,11,12,13,14,15,16,17,18,19}_*.py; do
    git mv "$f" analysis_v2/strategies/_archive/legacy/
done
```

**配套清理**：
- `analysis_v2/strategies/legacy/__init__.py:17-151` — 清空 `_LEGACY_META` dict，保留空壳
- `analysis_v2/strategies/registry.py:649-680` — 删除 `_value_defense` 注册块
- `analysis_v2/strategies/registry.py:569-592` — 删除 templates 9 类的 import + register
- `analysis_v2/strategies/__init__.py:16-26` — 删除 9 个 templates re-export
- `scripts/unified_legacy_vs_prod_comparison.py` / `scripts/smallcap_defense.py` / `scripts/research/task05_mega_uncovered.py` — `git mv` 到 `scripts/archive/`
- `scripts/ml_walkforward_validation.py:808-828` — 删除 Strat11/12/13 分支

**验证**：
```bash
pytest tests/strategies/ -x
analysis-v2 strategy picks --json | jq 'length'   # 期望 < 60
grep -rn "Strat01_\|Strat02_\|...\|Strat19_" analysis_v2/ --include='*.py' \
    | grep -v '_archive/'   # 期望 0 命中
ruff check . && mypy analysis_v2/
```

### Step 1 — 写适配器（半天）

新文件 `analysis_v2/strategies/adapter.py`：

```python
class BaseStrategyAdapter(Strategy):
    """ Bridges legacy BaseStrategy subclasses to the new Strategy Protocol.

    Wraps an old BaseStrategy instance and translates Protocol calls into
    on_init/generate_signals/run calls. Used only during the migration
    period; new strategies should implement Strategy directly.
    """
    def __init__(self, legacy: BaseStrategy):
        self._legacy = legacy
        self.name = legacy.name
        self.version = getattr(legacy, "version", "1.0.0")

    def generate_signals(self, ctx: StrategyContext) -> Signals:
        # 把 StrategyContext 转成老 config + kwargs 调 generate_signals
        ...
        return signals

    def on_rebalance(self, signals, prev_positions):
        # 老接口里 generate_signals 直接返回目标持仓，等价于 fully-rebalance
        return signals_as_positions(signals)
```

**作用**：未迁移的 9 个保留 BaseStrategy 子类（Step 4 才轮到）即使没改代码，也能通过 Adapter 进入新回测管线。

### Step 2 — 9 个保留策略迁 Protocol（2 天）

**保留清单**（来自 ADR-0005 §3）：

| # | 类 | 改动量 | 难点 |
|---|---|---|---|
| 1 | `StrategyA_Base` + 6 子类 | 中 | `STRATEGY_A_CONFIGS` 动态生成子类，要把生成器改成产出 `Strategy` 子类 |
| 2 | `ETFAlphaTwoLayer` | 小 | 已被 `cli_commands/beta.py:642,681` 调用，迁时同步改 beta.py |
| 3 | `ETFRotationRSRSStrategy` | 小 | ETF 体系核心 |
| 4 | `ETFKalmanRotationStrategy` | 中 | Kalman 状态需在 Protocol 状态无关前提下重建 |
| 5 | `ETFMomentumGatedStrategy` | 小 | — |
| 6 | `SecondBoardStrategy` | 小 | 观望 — 若用户决定归档则跳过 |
| 7 | `RFScore7PB10Strategy` | 大 | 537 行复杂实现，若用户决定归档则跳过 |
| 8 | `FScoreQualityStrategy` (顶层) | 小 | 已归档则跳过 |
| 9 | `CuratedComboStrategy` | 小 | 已归档则跳过 |

每个策略迁移子步骤：
1. 类签名 `class X(BaseStrategy)` → `class X(Strategy)`
2. `on_init(config)` + `run()` → `generate_signals(ctx)`
3. `generate_signals(factor, **kwargs)` → `generate_signals(ctx)` 提取 ctx 字段
4. 内部 `pd.Series(0.0, index=factor.index)` 改为返回 `Signals` dataclass
5. 删 `BaseStrategy` 的 `__init__` 默认参数与 `super().on_init(config)` 调用
6. 注册改用 `strategy_registry.register(X)`，不再依赖 `__init__` 的副作用

**保留**：`StrategyA_Base` 仍可在内部用 BaseStrategy 工具方法，但要走 Adapter，否则 STRATEGY_A_CONFIGS 派生的 6 个 `S1_CorrCore` etc. 都要重写。

### Step 3 — 注册表与回测入口对齐（半天）

`registry.py` 调整：

```python
# 旧：ALL_STRATEGIES = StrategyMeta dict（仅元数据）
# 新：strategy_registry = StrategyRegistry()  # 注册 Strategy 实例
#     ALL_STRATEGIES dict 仅用于 discovery/CLI picks，保留但派生自 strategy_registry

def register(cls: type[Strategy], name=None, metadata=None) -> str:
    """新注册入口：只接受 Strategy 子类，BaseStrategy 子类请走 BaseStrategyAdapter"""
    if not isinstance(cls, Strategy):
        if issubclass(cls, BaseStrategy):
            return strategy_registry.register(BaseStrategyAdapter(cls()), name=name)
        raise TypeError(...)
    ...
```

`cli_commands/backtest.py:1484` 调用方改写：

```python
# 旧
if isinstance(strategy, StrategyA_Base) or strategy_name in STRATEGY_A_CONFIGS:
    config = {...}
    strategy.on_init(config)
    result = strategy.run()

# 新
from analysis_v2.strategies.backtest_runner import run_strategy_backtest
result = run_strategy_backtest(strategy, ctx=ctx_from_cli_args(args))
```

### Step 4 — 测试与回测回归（半天）

新增 / 改写测试：

| 文件 | 用例 |
|---|---|
| `tests/strategies/test_adapter.py` | `BaseStrategyAdapter` 对 1 个老策略的转换正确性 |
| `tests/strategies/test_protocol_conformance.py` | 9 个保留策略均符合 Protocol 合同 |
| `tests/strategies/test_registry_migration.py` | 注册表新接口、`ALL_STRATEGIES` 与 `strategy_registry` 一致性 |
| `tests/backtesting/test_backtest_runner.py` | `run_strategy_backtest` 在 ETF + equity 两种 universe 下回测产非空结果 |
| 现有 `tests/backtesting/test_strategy_a_registration.py` | 适配 STRATEGY_A_CLASSES 新生成路径 |
| 现有 `tests/strategies/test_composite_factor.py` | 跑通 + 对比 OOS Sharpe 与 baseline 锁定值 |

**回测回归门**：production P4/P6 Sharpe 与 ADR-0005 §1.3 的 unified_strategy_comparison 数据偏差 < 0.05；C7 Sharpe 偏差 < 0.05。

---

## 4. 改动文件清单

### 4.1 新增（4 个）

```
analysis_v2/strategies/adapter.py        # BaseStrategyAdapter
analysis_v2/strategies/protocol.py        # 扩容 Strategy + StrategyContext + Signals（如未完整）
analysis_v2/strategies/backtest_runner.py # 唯一回测入口（提取自 cli_commands/backtest.py:1480+）
tests/strategies/test_adapter.py
```

### 4.2 修改（约 12 个）

| 文件 | 改动 |
|---|---|
| `analysis_v2/strategies/registry.py` | `_register_builtin_strategies` 重写；新增 `register(Strategy)` 重载；删 templates + value_defense 块 |
| `analysis_v2/strategies/__init__.py` | 删 templates re-export；保留新接口 re-export |
| `analysis_v2/strategies/legacy/__init__.py` | 清空 `_LEGACY_META`，保留空壳 |
| `analysis_v2/strategies/strategy_a.py` | `StrategyA_Base(BaseStrategy)` 改用 Adapter；STRATEGY_A_CLASSES 改生成 Strategy 子类（or 保留+Adapter 包装）|
| `analysis_v2/strategies/etf_*.py` (4 个文件) | 类签名改 Protocol，删 on_init/run |
| `analysis_v2/strategies/second_board_strategy.py` | 同上（若用户决定保留） |
| `analysis_v2/strategies/rfscore7_pb10_strategy.py` | 同上（若用户决定保留） |
| `analysis_v2/cli_commands/backtest.py:1484-1528` | 改用 `run_strategy_backtest` |
| `analysis_v2/cli_commands/beta.py:642,681` | 同上 |
| `scripts/comparison.py` (如有) | 用 `run_strategy_backtest` 替代手写 on_init/run |
| `scripts/ml_walkforward_validation.py:808-828` | 删 Strat11/12/13 分支（Step 0 已做） |
| `tests/strategies/test_composite_factor.py` | OOS 锁定值不变，但回测入口改成新接口 |

### 4.3 归档（不修改，git mv 到 `_archive/`）

```
21 个 .py 文件（见 ADR-0005 §4.1）
3 个 scripts/ debug 脚本（unified_legacy_vs_prod_comparison.py 等）
```

---

## 5. 决策点（请用户拍板）

| # | 决策 | 推荐 | 影响 |
|---|---|---|---|
| D1 | 19 个 legacy 是否全部归档？ | ✅ 是（含 Strat11/12/13）| 减少 Step 2 工作量约 1 人日 |
| D2 | `templates.py` 与 `backtesting/strategies.py` 同名重复类是否两套都删？ | ✅ 是 | 节省 1 个理解层次 |
| D3 | 4 个 ETF 策略是否保留？ | ✅ 保留 4 个 | +0.5 人日迁移 |
| D4 | `RFScore7PB10`/`SecondBoard`/`CuratedCombo`/`FScoreQuality` 是否归档？ | ✅ 全归档 | -1 人日 |
| D5 | `StrategyA_Base` 走 Adapter 还是直接重写 6 个子类？ | 走 Adapter | 节省 1 人日，但留过渡包袱 |

推荐组合：D1=归档 + D2=都删 + D3=保留 + D4=归档 + D5=Adapter ≈ **3 人日**。

---

## 6. 工作量与时间表

| 阶段 | 内容 | 工时 | 产出 |
|---|---|---|---|
| Step 0 | 归档 21 个文件 + 配套清理 | 0.5 d | 干净的 `analysis_v2/strategies/` |
| Step 1 | 写 `BaseStrategyAdapter` + `backtest_runner` | 0.5 d | 新接口可用，老策略可跑 |
| Step 2 | 9 个保留策略迁 Protocol（含 D3=4 ETF）| 1.5 d | 9 个 Strategy 子类 |
| Step 3 | 注册表 + CLI 入口对齐 | 0.5 d | 单一调用契约 |
| Step 4 | 测试 + 回测回归门 | 0.5 d | 全绿 + Sharpe 偏差 < 0.05 |
| **合计** | | **3.5 人日** | |

如选 D4=保留 `RFScore7PB10`（537 行复杂算法），Step 2 增加 1 人日。

---

## 7. 风险与回滚

| 风险 | 概率 | 缓解 |
|---|---|---|
| BaseStrategyAdapter 隐含语义差异（如 `on_init` 副作用） | 中 | Step 1 先用 1 个老策略做端到端测试 |
| ETFKalman Kalman 状态难在 Protocol 状态无关下重建 | 中 | 该策略迁时单独设计 `state` 字段或单独路径 |
| `STRATEGY_A_CONFIGS` 动态生成 6 子类，迁移破坏现有 production P1/P3 | 低 | 走 Adapter，先不重写 6 子类；P1/P3 回测纳入回归门 |
| 归档后其他模块反射调用 `legacy.strat_xx` 未发现 | 低 | Step 0 后跑全量 `pytest tests/` + `ruff` + `mypy` 兜底 |
| `cli_commands/beta.py` 改 ETFAlphaTwoLayer 调用方式破坏 CLI | 低 | 同步改 + 加 e2e 测试 |

**回滚**：每个 Step 单独提交，Step 2 可分 5 个 commit（每策略 1 个），任何一步失败可 revert 单步而不影响全局。

---

## 8. 不在本次范围

- production P1-P11 + C5/C6/C7 内部逻辑迁移（已用 `production/weights.py` 表驱动，无 BaseStrategy 继承）
- regime S1-S4 重构（已直接走 Protocol）
- `ml/platform/components/strategy/` 内部策略（独立体系，见 ADR-0001）
- 新增策略 / 新增因子（属于 product roadmap，不属于清理范围）

---

## 9. 后续维护

迁移完成后：
- **新策略**只能实现 `Strategy` Protocol；不接受 BaseStrategy 子类
- `BaseStrategyAdapter` 保留 1 个版本周期（~3 个月），无新调用方后下线
- `analysis_v2/strategies/templates.py` 与 `legacy/strat_*.py` 目录保留归档说明：git 历史可查，运行不可导入
- `AGENTS.md` Scripts 治理一节追加"策略实现仅走 Protocol"的红线

---

## 10. 待用户确认项

请回复 ADR-0005 §8 + 本文档 §5 的 5 个决策点，即可开工。
