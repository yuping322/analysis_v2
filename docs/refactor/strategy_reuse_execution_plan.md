# 策略层复用落地执行计划（P1 + P2）

> 日期：2026-07-17
> 分支：`claude/analysis-strategies-refactor-mtq554`
> 背景：策略壳化重构（`strategy_shell_upgrade_tech_spec.md` v2）的编译链已落地，
> 但 seam 零消费者、构件零策略使用。本计划把"通用方法可积累、可共用、可公平比较"
> 落到两个最小可验证的改造上。不新增 StrategyMeta 字段（I7 字段冻结）。

---

## 调研结论（改造依据）

1. **`compare_all` 的 rebalance 扫描是无效的（bug）**
   `comparison.py` 把 `"5d"/"10d"/"20d"` 传给
   `FactorStrategyConfig.rebalance`，而 `factor_strategy._apply_rebalance`
   只认 `daily/weekly/monthly`，未知字符串落到 else 分支（全 True mask）——
   三个 rebalance 列的结果**完全相同**（都是日频调仓）。
2. **声明式策略被静默跳过（bug）**
   `resolve_strategy_weights` 只读 `meta.weights`。`S1_CorrCore` 等只有
   `directional_weights` 的策略解析成空 dict → coverage=0 → 被 skip。
   新注册的声明式策略从未进入过比较。
3. **编译器 seam 零消费者**
   `build_strategy` / `run_registered_strategy` 在 `strategies/` 之外无任何
   调用方；`comparison.py` 用 `build_composite` + `run_factor_strategy_backtest`
   自行解释字段，违反 tech spec §3.1（"编译器是唯一外部 seam"）。
4. **ETF 策略族重复实现构件**
   - `DEFAULT_ETF_UNIVERSE`（8-ETF dict）在 `etf_kalman_rotation.py` 与
     `etf_rotation_rsrs_strategy.py` 逐字重复。
   - trailing momentum（`close[-1]/close[-(w+1)] - 1`）在 kalman / rsrs /
     momentum_gated 三处各写一遍；top-N 选择器三处各写一遍（两处 stable
     sort、一处 quicksort）。
   - `etf_rotation_rsrs_strategy._rsrs_from_panel` 内联重写 RSRS OLS 斜率，
     与 `signals/rsrs.py` 的 linregress 平行。
   - `etf_alpha_two_layer.run()` 与 `curated_combo.py` 手算 Sharpe/MaxDD/
     Calmar（`core/metrics.py` 已有规范实现；对应
     `duplicated_logic_audit_20260716.md` 案例 1）。

---

## P1 — compare_all 接编译器 seam

**目标**：`StrategyMeta → build_strategy → Strategy.generate → weights →
apply_rebalance_mask → run_strategy_backtest`。删除 comparison 的私有
字段解释路径（`build_composite` + `run_factor_strategy_backtest`）。

### 步骤

| # | 内容 | 验证 |
|---|------|------|
| 1 | 新增 `tests/strategies/test_comparison_compiler_seam.py`：<br>a) 只有 `directional_weights` 的 StrategyMeta 不被 skip；<br>b) `"5d"` 与 `"20d"` 的 avg_turnover 不同（rebalance 扫描生效）；<br>c) weights-only 策略新旧路径持仓集合 Jaccard ≥ 0.95；<br>d) seam 守门：`comparison.py` 源码不得引用 `build_composite` / `run_factor_strategy_backtest` | 先跑：a/b/d 红（现状 bug），c 依赖新路径；改造后全绿 |
| 2 | 重写 `compare_all` 内部：<br>- `_coerce_meta()` 统一 dict / StrategyMeta 入口；coverage 检查改用 `factors_needed`（同时覆盖 weights 与 directional_weights）；<br>- 每 (策略, period)：切片面板 → `StrategyContext` → `build_strategy(meta, providers)` → `generate()` 得到日频权重；<br>- 每 rebalance：解析 `"Nd"/daily/weekly/monthly` → 天数 → `apply_rebalance_mask` → `run_strategy_backtest(costs=TradingCosts(commission=cost_bp/1e4, slippage=cost_bp/1e4))`；<br>- 结果 dict schema 不变（`total_return`…`avg_turnover`）；`compare_all` 签名不变（CLI / Component 调用方零改动）；<br>- `resolve_strategy_weights` 保留导出（ml/platform 仍 re-export），文档标注 deprecated | `pytest tests/strategies/test_comparison_compiler_seam.py -v` 全绿 |
| 3 | 回归 | `pytest tests/strategies -q` 全绿；`ruff check`、`mypy` 对改动文件通过 |

### 有意的行为变化（比较数值会变，属修复而非回归）

- rebalance 扫描从"全日频"变为真实 N 日调仓。
- 声明式策略进入比较结果。
- `FactorStrategyConfig` 的 `min_names=10`、`max_single_weight=0.1` 不再套用
  （编译路径用 `topk_equal_weights`；top_k≥10 时 cap 本来不生效）。
- t+1 语义从"先 shift 后 mask"变为"先 mask 后由执行核心 shift"（与
  `run_registered_strategy` 一致）。

## P2 — ETF 策略族构件化试点

**目标**：验证"构件积累"路径可用：同一动量原语、同一 top-N 选择器、同一
universe 常量、同一 RSRS 原语、同一指标库，被多个策略消费。行为保持不变
（先落 characterization 测试再动实现）。

### P2a：共享构件抽取

| # | 内容 | 验证 |
|---|------|------|
| 1 | 新增 `tests/strategies/test_etf_common.py`：对 kalman / rsrs / momentum_gated 三个策略在合成面板上的 `generate_signals`/`get_weights` 输出打特征快照（选中集合 + 权重和） | 改造前先绿（钉住现状） |
| 2 | 新建 `analysis_v2/strategies/etf_common.py`：<br>- `DEFAULT_ETF_UNIVERSE`（唯一定义）；<br>- `trailing_momentum(close, window, symbols=None, require_full_window=False) -> pd.Series`（±inf→NaN 语义）；<br>- `top_n_symbols(scores, n) -> pd.Index`（stable sort，平局确定性） | 新构件单测（NaN/短历史/平局边界） |
| 3 | kalman / rsrs / momentum_gated 改为 import 构件；原模块保留 `DEFAULT_ETF_UNIVERSE` re-export（`__all__` 兼容） | 步骤 1 快照测试保持绿 |

### P2b：去重（RSRS 原语 + 指标库）

| # | 内容 | 验证 |
|---|------|------|
| 1 | `signals/rsrs.py` 新增纯函数 `compute_rsrs_slopes(high, low, window, min_bars=5) -> pd.Series`（面板 → 每标的 OLS 斜率，数学与现 `_rsrs_from_panel` 一致）；`ETFRotationRSRSStrategy._rsrs_from_panel` 委托给它 | 单测：与 scipy `linregress` 斜率一致（<1e-12）；快照测试保持绿 |
| 2 | `etf_alpha_two_layer.run()` 与 `curated_combo.py` 的手算指标改调 `core/metrics.py`（`sharpe_ratio` / `max_drawdown` / `calmar_ratio`） | 单测数值对照。已知微小偏移：`etf_alpha_two_layer` Sharpe 由 ddof=1 → ddof=0（规范版本），属有意收敛（audit 案例 1） |

### 显式不做

- 不迁移 legacy/ 19 个策略（等 I4 调研裁决）。
- 不动 `etf_momentum_gated` 的 27-ETF 池（单处定义，非重复）。
- 不给 StrategyMeta 加字段；不动 `_runtime` 已冻结的 op/overlay 集合。

## P3 — 基础封板（2026-07-17 追加并完成）

之后基础层不再增量演进：能用就用，表达不了的策略自己写算法类（原型 C）。

| # | 内容 | 验证 |
|---|------|------|
| 1 | overlay 配置统一从 `meta.config` dict 读取（`overlays/_config.py::overlay_config`），6 个 overlay 全部改造；I7 零新增顶层字段 | `test_foundation_contract.py::test_overlays_frozen` |
| 2 | overlay 链单点化（`apply_overlay_chain`）并接入 `run_registered_strategy` 与 `compare_all`，应用时点定为 **rebalance mask 之后**（风控门按日对持仓生效，持仓期中也触发）；组合适配器不再自行跑 overlay（消除双重应用） | `test_declarative_regime_gate_acts_daily`（非调仓日门生效）+ `test_declarative_overlays_noop_without_config`（无配置零扰动，131 个存量声明式策略行为不变） |
| 3 | `compare_all` 增加 `context_extras`（regime_labels / breadth_panels / market_panels，按 period 切片），带门策略可进比较 | seam 测试保持绿 |
| 4 | 接口契约冻结：`tests/strategies/test_foundation_contract.py` 锁死 StrategyMeta 24 字段、6 算子、6 overlay + 顺序 + 配置键、5 个 seam 入口签名、Strategy 协议 | 改基础必须同一提交改契约测试 + `docs/tasks/add_strategy.md` 并说明理由 |
| 5 | 开发者入口：`docs/tasks/add_strategy.md`（原型 A 纯声明式 / B 声明式+门控 / C 算法类，含三条禁令） | — |

## 总验收

```bash
pytest tests/strategies -q                 # 全绿
ruff check analysis_v2/strategies analysis_v2/signals tests/strategies
mypy analysis_v2/strategies/comparison.py analysis_v2/strategies/etf_common.py
grep -c "DEFAULT_ETF_UNIVERSE: dict" analysis_v2/strategies/*.py   # 唯一定义=1
grep -n "build_composite\|run_factor_strategy_backtest" \
    analysis_v2/strategies/comparison.py                            # 0 命中
```
