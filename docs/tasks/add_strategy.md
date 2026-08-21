# 新增策略指南（基础已封板）

> 基础层于 2026-07-17 封板：`StrategyMeta` 24 字段、6 个 compose 算子、
> 6 个 overlay、编译/执行/比较三个入口不再演进。新策略**能用就用，
> 不能表达就自己写算法类**——不要给基础层加字段/算子/overlay。
> 封板由 `tests/strategies/test_foundation_contract.py` 机械看守，
> 改基础 = 改契约测试 + 本文档 + commit message 说明理由，三者同一提交。
>
> **例外（2026-08-21，T3）**：新增 `constraints: ConstraintSet | None = None`
> 字段（第 25 个），见 `docs/plans/backend_tasks/T3_constraint_set.md`。
> `ConstraintSet` 是组合约束的声明式契约（`backtesting/portfolio/
> constraints.py`），不是策略私有 overlay 参数——它描述的是求解可行域，
> 与 P0 声明式外壳（因子打分/合成/top-K）是正交的两层，因此按契约测试
> 要求的机制走"深思熟虑的封板修订"路径新增，而非塞进 `config` dict。
> 默认 `None`，编译/执行/比较三个入口目前均不读取它（T4 才接线）。
>
> **2026-08-21（T9）**: compose 算子集合从 6 个扩到 10 个——新增
> `corr_penalized`（相关性惩罚 IC 加权）、`return_drawdown_ratio`
> （收益回撤比加权）、`cap_weights`（单信号权重上限装饰器）、
> `decay_gated`（失效分档降级装饰器，复用
> `strategies/risk/decay_monitor.py::DecayMonitor`）。详见
> `docs/plans/backend_tasks/T9_fusion_ops.md`。后两者是**装饰器**：
> `cap_weights(op, cap)` / `decay_gated(op, monitor=None)` 包装任一暴露
> `factor_weights(...)` 方法的 compose 算子（`corr_penalized` /
> `return_drawdown_ratio` 均提供），可叠加：
> `decay_gated(cap_weights(corr_penalized_compose, 0.3))`；两者也各自注册
> 到 `resolve_compose_op` 下、带默认参数，供纯字符串配置使用。

## 先判断你的策略属于哪种原型

```
因子打分 → top-K → 周期调仓？
 ├─ 是，且只需组合/标准化/IC加权 ───────────── 原型 A（纯声明式，5 分钟）
 ├─ 是，另需 日历/熊市减仓/市场宽度/涨停过滤门 ── 原型 B（声明式 + overlay config）
 └─ 否（状态机/事件驱动/路径依赖/自有建仓逻辑）── 原型 C（算法类，自己写）
```

## 原型 A：纯声明式（组合 + top-K + 调仓）

在 `strategies/registry.py` 对应分组 dict 里加一条，完事：

```python
"S_MyNew": StrategyMeta(
    name="S_MyNew", group="new_factor",
    directional_weights={"corr_c10_amt20": 0.6, "val_pb_amt_corr": -0.4},  # 负权=反向
    standardize="rank_pct",          # raw | zscore | rank_pct
    weight_compose=WeightComposeSpec.parse("rolling_ic:60d"),
    # 可选: equal | ic_weighted | ir_weighted | rolling_ic[:Nd] | risk_parity | inverse_vol
    top_k=20, rebalance_days=5, min_factors_required=1,
),
```

自动获得：统一成本/指标口径回测、`compare_all` / CLI `strategy compare` 多周期多频率比较。

**算子口径（选错口径 = 结果不可信，见 foundation audit B1-B3）**：

| 算子 | 口径 | 用途 |
|------|------|------|
| `equal` | 无未来信息 | 默认；直接加权标准化因子 |
| `rolling_ic[:Nd]` | 滚动 IC、滞后 1 日、无前视 | **实盘/严谨回测口径** |
| `ic_weighted` / `ir_weighted` | **全期 IC（in-sample，权重含未来信息）** | 仅研究/因子结构比较 |
| `risk_parity` / `inverse_vol` | 因子分数级逆波动代理（非协方差风险平价） | 稳健性参考 |

T9 新增的 `corr_penalized` / `return_drawdown_ratio` / `cap_weights` /
`decay_gated` 也在 `VALID_WEIGHT_COMPOSE_OPS` 内，可通过
`weight_compose=WeightComposeSpec.parse("corr_penalized")` 声明式引用；但
`WeightComposeSpec` 只有 `window`/`min_periods`/`clip_ic` 三个形参，这四个
算子各自的额外参数（`gamma`、`cap`、`base_op`、
`signal_equity_curves`/`use_ic_proxy`、`monitor`）不走 spec，需要通过
`Strategy.generate(factor_panels, close_panel, **kwargs)` 的 `**kwargs`
透传（`return_drawdown_ratio` 尤其注意：不传 `use_ic_proxy=True` 或
`signal_equity_curves` 会直接报错，这是有意为之的显式降级设计，见 T9 §7）。
纯编程式调用/叠加装饰器时改用
`analysis_v2.strategies._runtime.weight.compose.resolve_compose_op(...)`
按名字取出算子实例。

另注意：`compare_all` 是**声明式权重面的代理比较**——带 `strategy_class`
的条目在比较里也按其 weights 代理口径跑，算法真实执行走
`run_registered_strategy`。

## 原型 B：声明式 + 门控（overlay 走 `config` dict）

overlay 配置一律放 `config`（**不加顶层字段**），门在调仓采样之后按日生效
（持仓期中触发也会减仓）：

```python
"S_MyGated": StrategyMeta(
    name="S_MyGated", group="new_factor",
    directional_weights={"corr_c10_amt20": 1.0},
    min_factors_required=1, top_k=20, rebalance_days=5,
    config={
        "calendar_cash_months": [1],                                # 1 月空仓
        "regime_cash_gate": {"cash_pct_by_label": {"bear": 1.0}},   # 熊市全现金
        "breadth_gate": {"metric": "advance_ratio_5d", "operator": "<",
                         "threshold": 0.25, "cash_pct": 0.5},       # 宽度差减半仓
        "near_limit_up_filter": 0.02,                               # 近涨停 2% 内剔除
        # universe_filter / industry_cap_pct 等 M5 PIT 数据落地后生效，当前 no-op 并告警
    },
),
```

门控需要的数据由调用方注入 `StrategyContext`：`regime_labels`（regime 门）、
`breadth_panels`（宽度门）、`market_panels["near_limit_up"]`（涨停过滤）。
比较时经 `compare_all(..., context_extras={"regime_labels": labels})` 传入。

## 原型 C：算法类（基础表达不了，自己写）

1. 实现 `strategies/protocol.Strategy`（`generate(factor_panels, close_panel, **kw) -> 权重矩阵`，
   ADR-0007 canonical 形态；不要新继承 `BaseStrategy`）。
2. 文件放 `strategies/<name>.py`，注册进 `ALL_STRATEGIES`（`strategy_class` 指全限定类名）。
3. **必须复用的构件**（守门测试/审计盯着，别内联重写）：
   - 执行与指标：`backtesting/strategy_runner.py::run_strategy_backtest`（唯一执行核心，ADR-0004/0005）
   - 绩效公式：`core/metrics.py`（Sharpe/MaxDD/年化，禁止手写 `np.sqrt(252)` 一套）
   - ETF 轮动件：`strategies/etf_common.py`（universe 常量 / `trailing_momentum` / `top_n_symbols`）
   - RSRS：`signals/rsrs.py::compute_rsrs_slopes`
   - 横截面算子：`factors/cross_section_ops.py`；top-K/调仓：`_runtime/selection.py`
4. 在 `docs/refactor/strategy_shell_shim_register.md` 登记为 REJECTED（算法类）并写一行原因。
5. 需要 `close/high/low` 等面板 kwargs 的算法策略（如 ETF 族），**自带执行
   入口**（自身 `run()` 或专用引擎调用），不要期望 `run_registered_strategy`
   通用执行——`BaseStrategyAdapter` 只供给单因子截面，喂不了面板 kwargs
   （foundation audit E3）。

## 三条不许做的事

1. **不许绕过 seam**：任何字段解释只能经 `compiler.build_strategy`；
   `comparison.py` 引用 `build_composite`/`run_factor_strategy_backtest` 会被
   `test_comparison_compiler_seam.py` 拦下。
2. **不许给基础加东西**：新字段/新算子/新 overlay 触发
   `test_foundation_contract.py` 红灯。策略私有参数放 `config` dict。
3. **不许自算收益/成本/指标**：一律委托执行核心与 `core/metrics.py`。

## 端到端自查

```bash
uv run pytest tests/strategies -q          # 全绿
analysis-v2 strategy run S_MyNew --start 2023-01-01 --end 2024-12-31
analysis-v2 strategy compare --names S_MyNew,S8_GrowthDefense
```
