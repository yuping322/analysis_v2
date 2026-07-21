# 因子全生命周期自动化 — 薄层方案（v2）

- **版本**: v2.0
- **创建**: 2026-07-13
- **状态**: Draft（待评审）
- **关联**: `docs/tasks/backtest.md`、`docs/tasks/factor_eval.md`、`analysis_v2/api.py`
- **变更**: 相比 v1 取消 `api_lifecycle` 命名空间，所有新能力**直接挂到现有 `analysis_v2.api`**，沿用薄封装风格。原 v1 设计中的中间层（`QualityGate` 类、`TransformAdvisor` 类、`run_pipeline` 编排函数）退化为单一函数 + 纯数据 dict，参与设施的最大化复用。

---

## 一、目标

把 14 阶段"工具齐全、编排靠人"流程改成 **agent 一句话跑闭环**。Phase A 4 个 P0：

| 编号 | 短板 | 解决 |
|---|---|---|
| A1 | 回测约束未落地 | 新增 `Constraint` dict 参数 + `run_backtest` 接入 |
| A2 | 质量门无判定 | 新增 `judge_factor(factor, returns)` → dict |
| A3 | 变换建议无代码 | 新增 `advise_transform(judgement)` → dict |
| A4 | 归因无反哺 | 新增 `attribution_recos(attribution)` → dict |

## 二、非目标

- ❌ 不引入 `api_lifecycle` / `orchestration/` 等新命名空间
- ❌ 不写 `run_pipeline()` 总编排函数
- ❌ 不修改 `FactorEval` / `run_backtest` / `attribution` 内部逻辑
- ❌ 不动 `core/config.py`、`data_cache/`
- ❌ 不装调度框架、不做 DAG

---

## 三、设计原则

1. **薄到一根线** — 新增函数仅做"参数透传 + dict 组装"，**单函数≤30 行**，禁止内部嵌套调度其他新增函数
2. **签名与现有一致** — 用 `factor: str | pd.DataFrame` 模式，名字传 str 自动 `FactorCache.get()`，传 panel 直接用，照搬 `api.neutralize` / `api.group_returns` 风格
3. **返回全是 dict / DataFrame** — 不发明新 dataclass 当返回值；agent 直接 `jq` / `df.iloc[0]` 取值
4. **复用现有设施** — `FactorCache.get()` / `FactorEval.*` / `run_backtest()` 全程调，不重写一遍
5. **零中间层** — `do("judge_factor", factor=X)` 直达薄函数，中间不经过 `QualityGate` 类
6. **新增能力同时进 `do()` 路由表** — Agent 只要记 `do()` 一个入口

---

## 四、现有 `analysis_v2.api` 接口人群（不动）

回顾既有薄封装（5 类，签名一致）：

```python
# 数据加载（薄）
load_factors(start, end, dims=None) → dict
load_market_data(start, end) → dict
compute_factors(symbols, start, end, categories) → dict

# 评估（薄，全转发 FactorEval）
quick_eval(factors, start, end, min_dates=10) → DataFrame
evaluate_factors(factor_panels, close_panel, top_n=20, min_dates=10) → dict
eval_ic_decay(factor, start, end, periods) → DataFrame
group_returns(factor, returns=None, start=None, end=None, n_groups=5) → DataFrame
walkforward(factor, train_start, train_end, test_start, test_end) → dict

# 变换（薄，pattern: factor: str|DataFrame 双形态）
neutralize(factor, by="industry", start=None, end=None) → DataFrame
custom_factor(formula, name, start, end, overwrite=False) → DataFrame

# 数据 / 元信息
factor_availability(start, end) → dict
data_quality(start, end, factors) → dict
fetch_event(table, **kwargs) → DataFrame
list_presets() / list_dimensions() / list_event_tables()

# 市场评估
run_assessment(preset, start, end, mode) → dict

# 统一分发
do(what: str, **kwargs) → Any
```

签名上：**`start/end` 是位置参数、`factor: str|DataFrame` 双态、`returns None` 时默认加载**、返回 `dict/DataFrame`。本期所有新接口遵守同样的契约。

---

## 五、A1 — 回测约束参数落地

### 5.1 问题

`cli_commands/backtest.py:1782` `--pool` 默认 `None` → `all_symbols.txt` 全市场（含微盘股）；`--commission` 默认 3bp 单边，未含印花税和冲击成本；无 `--turnover-limit`、`--min-history` 约束。

### 5.2 改法（薄）

#### 5.2.1 新增 `analysis_v2/backtesting/constraints.py`

**只导出一个 dataclass + 两个判定函数**：

```python
"""Backtest hard constraints — frozen dataclass + 2 纯函数.零依赖、零I/O."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Iterable

DEF_POOL = "ZZ800"
DEF_TOP_K = 20
DEF_COST_BP = 3.0
DEF_TURNOVER_LIMIT = 0.4
DEF_MIN_HISTORY = 252
DEF_MAX_DD = 0.50
DEF_MIN_SHARPE = 0.5


@dataclass(frozen=True)
class BacktestConstraints:
    pool: str = DEF_POOL
    top_k: int = DEF_TOP_K
    min_history: int = DEF_MIN_HISTORY
    cost_bp: float = DEF_COST_BP
    stamp_tax_bp: float = 5.0
    turnover_limit: float = DEF_TURNOVER_LIMIT
    max_drawdown_limit: float = DEF_MAX_DD
    min_sharpe: float = DEF_MIN_SHARPE
    max_single_weight: float = 0.10
    max_industry_weight: float = 0.30
    strict: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_pre_run(c: BacktestConstraints, symbols: Iterable[str],
                    start: str, end: str) -> list[str]:
    """返回违规原因列表，空 list = 通过。strict 模式调用方决定是否 raise。"""
    reasons: list[str] = []
    syms = list(symbols)
    if len(syms) < c.top_k:
        reasons.append(f"universe too small: {len(syms)} < top_k={c.top_k}")
    from pandas import Timestamp
    n_days = (Timestamp(end) - Timestamp(start)).days
    if n_days < c.min_history:
        reasons.append(f"window too short: {n_days}d < min_history={c.min_history}")
    return reasons


def post_run_status(c: BacktestConstraints, metrics: dict[str, float]
                    ) -> tuple[str, list[str]]:
    """返回 (status, reasons)。status ∈ {PASS, WARN, FAIL}."""
    reasons: list[str] = []
    if metrics.get("turnover_monthly", 0.0) > c.turnover_limit:
        reasons.append(f"turnover {metrics['turnover_monthly']:.2%} > {c.turnover_limit:.0%}")
    if float(metrics.get("max_drawdown", 0.0)) < -c.max_drawdown_limit:
        reasons.append(f"max_drawdown {metrics['max_drawdown']:.2%} < -{c.max_drawdown_limit:.0%}")
    if float(metrics.get("sharpe", 0.0)) < c.min_sharpe and c.strict:
        reasons.append(f"sharpe {metrics['sharpe']:.2f} < {c.min_sharpe}")
    if not reasons:
        return "PASS", []
    return ("FAIL" if c.strict else "WARN"), reasons
```

#### 5.2.2 `api.py` 新增 `run_backtest()` 薄函数（**直接补缺**，复用 `unified_bt`）

```python
def run_backtest(
    factor: str | pd.DataFrame | None = None,
    strategy_name: str | None = None,
    start: str | None = None,
    end: str | None = None,
    pool: str = BacktestConstraints().pool,
    top_k: int = BacktestConstraints().top_k,
    cost_bp: float = BacktestConstraints().cost_bp,
    turnover_limit: float = BacktestConstraints().turnover_limit,
    min_history: int = BacktestConstraints().min_history,
    strict: bool = True,
    with_attribution: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a backtest with hard constraints.

    Thin wrapper over :func:`backtesting.unified_bt.run_backtest`.
    Pre-run validates universe/window; post-run judges sharpe/turnover/DD.

    Returns:
        dict with keys: equity_curve, metrics, constraints_status,
        constraint_reasons, attribution (optional), recommendations (optional).
    """
    from analysis_v2.backtesting.constraints import (
        BacktestConstraints, validate_pre_run, post_run_status,
    )
    from analysis_v2.backtesting.unified_bt import run_backtest as _run
    c = BacktestConstraints(pool=pool, top_k=top_k, cost_bp=cost_bp,
                            turnover_limit=turnover_limit,
                            min_history=min_history, strict=strict)

    # Resolve universe
    from analysis_v2.core.symbols import get_stock_pool
    symbols = list(get_stock_pool(pool, date=end or ""))

    # Pre-run gate
    reasons = validate_pre_run(c, symbols, start, end)
    if reasons and c.strict:
        return {"status": "REJECTED_PRE_RUN", "constraint_reasons": reasons,
                "constraints": c.to_dict()}

    result = _run(factor=factor, symbols=symbols, start=start, end=end,
                 cost_bp=cost_bp, top_k=top_k, **kwargs)

    # Post-run gate
    status, post_reasons = post_run_status(c, result.get("metrics", {}))
    result["constraints_status"] = status
    result["constraint_reasons"] = reasons + post_reasons
    result["constraints"] = c.to_dict()

    if with_attribution:
        recos = do("attribution_recos", attribution=result.get("attribution", {}),
                   turnover_limit=turnover_limit)
        result["recommendations"] = recos
    return result
```

#### 5.2.3 CLI `cli_commands/backtest.py:register()`

只改 5 行 — 把 `--pool` / `--cost-bp` / `--turnover-limit` 等 default 改成 `BacktestConstraints.field 默认`，删掉裸 `--commission`、`--capital` 等过时参数。`_cmd_run` 出口用 `run_backtest()` 薄函数。

### 5.3 验收

```bash
analysis-v2 backtest run --mode strategy --strategy-name P6 \
  --start 2018-01-01 --end 2025-12-31 --json \
  | jq '.constraints_status'                 # → "PASS"
analysis-v2 backtest run --mode single --factor X --start 2026-07-01 --end 2026-07-08 \
  | jq '.status'                              # → "REJECTED_PRE_RUN"
```

---

## 六、A2 — 质量门自动判定

### 6.1 问题

`FactorEval` 18 方法独立可用，但判定逻辑（IC 是否显著、group 是否单调、FDR 后是否有幸存）没有代码封装，agent 自己判阈值易跑偏。

### 6.2 改法（薄）

新增**一个函数** `judge_factor`，转发 `FactorEval` 现成方法，组装决策 dict：

#### 6.2.1 `api.py` 新增 `judge_factor()`

```python
# 临界值表（与 docs/tasks/factor_eval.md 同步）
JUDGE_THRESHOLDS = {
    "ic_weak": 0.02,
    "ic_significant": 0.05,
    "ir_stable": 0.30,
    "t_significant": 2.0,
    "coverage_min": 0.60,
    "n_groups_mono_threshold": 4,
}


def judge_factor(
    factor: str | pd.DataFrame,
    returns: pd.DataFrame | None = None,
    start: str | None = None,
    end: str | None = None,
    n_groups: int = 5,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Judge one factor's quality — turn IC/IR/group/FDR into a decision.

    Decision ∈ {pass, transform, reject, inconclusive}.
    `transform_hint` keys into advise_transform() for A3.

    Uses FactorEval.* directly; no QualityGate class, no extra state.
    """
    from analysis_v2.evaluation.unified.evaluator import FactorEval
    fe = FactorEval()
    th = {**JUDGE_THRESHOLDS, **(thresholds or {})}

    # str → load panel via FactorCache (复用既有薄模式)
    if isinstance(factor, str):
        cache = FactorCache()
        factor_panel = cache.get(factor, start, end)  # type: ignore[arg-type]
    else:
        factor_panel = factor
    if returns is None:
        cache = FactorCache()
        returns = cache.daily_returns(start, end)  # type: ignore[arg-type]

    ic = fe.ic(factor_panel, returns)
    summary = fe.ic_summary(ic)
    grp = fe.group_returns(factor_panel, returns, n_groups=n_groups)
    quality = fe.quality(factor_panel)
    ls = fe.long_short(factor_panel, returns)
    sig = fe.significance(ls)

    mean_ic = float(summary.get("mean_ic", 0.0))
    ir = float(summary.get("ir", 0.0))
    t_stat = float(summary.get("t_stat", 0.0))
    coverage = float(quality.get("coverage", 0.0))
    fdr_n = int(sig.get("n_surviving", 0))

    # 单调性：long_short 各组累积应单调
    col = "cum_return" if "cum_return" in grp.columns else grp.columns[0]
    rs = grp[col].sort_index()
    diffs = rs.diff().dropna()
    direction_long = rs.iloc[-1] > rs.iloc[0]
    n_consistent = ((diffs > 0).sum() if direction_long else (diffs < 0).sum())
    is_mono = int(n_consistent) >= th["n_groups_mono_threshold"]

    # ── decision tree ──
    reasons: list[str] = []
    hint: str | None = None

    if coverage < th["coverage_min"]:
        decision = "inconclusive"
        reasons.append(f"coverage {coverage:.1%} < {th['coverage_min']:.0%}")
    elif abs(mean_ic) < th["ic_weak"]:
        decision = "reject"
        reasons.append(f"|IC| {mean_ic:.4f} < {th['ic_weak']}")
    elif not is_mono:
        decision = "transform"
        hint = "bucket"
        reasons.append("non-monotone group_returns")
    elif (abs(mean_ic) > th["ic_significant"] and abs(ir) > th["ir_stable"]
          and abs(t_stat) > th["t_significant"]):
        if fdr_n > 0:
            decision = "pass"
            reasons.append("IC/IR/t/FDR all pass")
        else:
            decision = "transform"
            hint = "neutralize_industry"
            reasons.append("FDR surviving=0 (overfit)")
    elif abs(ir) < th["ir_stable"]:
        decision = "transform"
        hint = "ts_smooth"
        reasons.append(f"IR {ir:.2f} < {th['ir_stable']}")
    else:
        decision = "transform"
        hint = "winsorize_zscore"
        reasons.append(f"IC {mean_ic:.4f} weak signal")

    return {
        "decision": decision,
        "transform_hint": hint,
        "metrics": {"mean_ic": mean_ic, "ir": ir, "t_stat": t_stat,
                     "p_value": float(summary.get("p_value", 1.0)),
                     "coverage": coverage},
        "monotonicity": {"is_monotone": bool(is_mono),
                          "decile_spread": float(rs.iloc[-1] - rs.iloc[0]),
                          "direction": "long_top" if direction_long else "short_top"},
        "fdr": {"n_surviving": fdr_n, "brittle": fdr_n == 0},
        "reasons": reasons,
    }
```

**核心薄处**：决策树体一个 if-elif 链，零状态、零类、零辅助函数；输出纯 dict，agent 直接 `jq '.decision'`。

#### 6.2.2 `cli_commands/eval.py:run` 出口插 3 行

```python
result["judgement"] = do("judge_factor", factor=args.factor,
                          start=start, end=end)
decision = result["judgement"]["decision"]
print(f"Decision: {decision.upper()} — {'; '.join(result['judgement']['reasons'])}")
if args.auto and decision == "transform":
    plan = do("advise_transform", judgement=result["judgement"])
    print(f"Hint: {plan['transform_hint']} → {plan['formula']}")
    # 见 §7
```

### 6.3 验收

```bash
analysis-v2 eval run --factor prod_amt_std --start 2024-01-01 --end 2025-12-31 --json \
  | jq '.judgement.decision, .judgement.transform_hint'
# → "pass", null

analysis-v2 eval run --factor prod_close_rank_std --json \
  | jq '.judgement | {decision, transform_hint}'
# → {"decision": "transform", "transform_hint": "winsorize_zscore"}
```

---

## 七、A3 — 变换方案自动建议

### 7.1 问题

文档决策树说"先 winsorize+zscore，再 neutralize，再 ts_mean_5d"，但没有代码。Agent 看到 `judge_factor` 给出 `transform`+`hint=ts_smooth` 时不会自动续跑。

### 7.2 改法（薄）

**two function**：

1. `advise_transform(judgement)` — 把 hint 映射成 DSL 公式 + 解释
2. `auto_transform_loop(factor, start, end, max_iter=3)` — 薄循环调用 `judge_factor` + `advise_transform` + `custom_factor` 三个已有函数

#### 7.2.1 `api.py` 新增 `advise_transform()`

```python
_TRANSFORM_RECIPES = {
    "winsorize_zscore": [
        ("winsorize", {"n_sigma": 3}),
        ("zscore", {}),
    ],
    "ts_smooth":          [("ts_mean", {"window": 5})],
    "neutralize_industry": [("neutralize", {"by": "industry"})],
    "neutralize_mcap":     [("neutralize", {"by": "mcap"})],
    "bucket":             [("cs_quantile", {"n_buckets": 10})],
}


def advise_transform(judgement: dict[str, Any],
                     base_name: str = "x",
                     horizon: int = 5) -> dict[str, Any] | None:
    """Map a judge_factor decision.transform_hint → DSL formula + rationale.

    Returns None if no recipe matches (caller should treat as REJECT).
    """
    hint = judgement.get("transform_hint")
    if not hint:
        return None
    recipe = _TRANSFORM_RECIPES.get(hint)
    if recipe is None:
        return None

    # 嵌套组装公式：f(f(x))
    expr = base_name
    for op_name, op_params in recipe:
        args_str = ", ".join([expr, *[f"{v}" for v in op_params.values()]])
        if op_params:
            expr = f"{op_name}({args_str})"
        else:
            expr = f"{op_name}({expr})"

    target_horizon = horizon * 2 if hint == "ts_smooth" else horizon
    return {
        "formula": expr,
        "ops": [{"kind": k, "params": p} for k, p in recipe],
        "rationale": judgement.get("reasons", ["(no reason)"])[0],
        "target_horizon": target_horizon,
    }
```

#### 7.2.2 `api.py` 新增 `auto_transform_loop()` — 薄循环、纯复用

```python
def auto_transform_loop(
    factor: str,
    start: str,
    end: str,
    max_iter: int = 3,
    base_returns: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Iterate judge_factor → advise_transform → custom_factor until pass.

    Returns dict with keys: status, iterations, history (list of judgements),
    final_factor_name.
    """
    history: list[dict[str, Any]] = []
    current_name = factor
    horizon = 5
    for i in range(max_iter):
        j = do("judge_factor", factor=current_name, start=start, end=end)
        history.append({"iter": i, "factor": current_name, **j})

        if j["decision"] == "pass":
            return {"status": "pass", "iterations": i + 1,
                    "history": history, "final_factor_name": current_name}
        if j["decision"] in ("reject", "inconclusive"):
            return {"status": j["decision"], "iterations": i + 1, "history": history}

        plan = do("advise_transform", judgement=j, horizon=horizon)
        if plan is None:
            return {"status": "no_recipe", "iterations": i + 1, "history": history}

        new_name = f"{factor}_t{i+1}"
        do("custom_factor", formula=plan["formula"], name=new_name,
           start=start, end=end, overwrite=True)
        current_name = new_name
        horizon = plan.get("target_horizon", horizon)

    return {"status": "max_iter", "iterations": max_iter,
            "history": history, "final_factor_name": current_name}
```

**关键**：循环里**全部** `do("judge_factor")` / `do("advise_transform")` / `do("custom_factor")`，本质是 3 个已有函数的反复调用，不引入新内部层。

### 7.3 验收

```bash
analysis-v2 eval run --factor prod_close_rank_std \
  --start 2024-01-01 --end 2025-12-31 --auto --json \
  | jq '.auto_loop | {status, iterations, final_factor_name}'

python3 -c "from analysis_v2.api import do; \
  j = do('judge_factor', factor='prod_close_rank_std', start='2024-01-01', end='2025-12-31'); \
  print(do('advise_transform', judgement=j)['formula'])"
# → winsorize(zscore(x, 3))  或类似
```

---

## 八、A4 — 归因反哺

### 8.1 问题

`backtesting/attribution.py:57/136/283/374` 4 个归因函数能算出 Brinson/Factor/选股/成本，但输出 dict 没人消费，行业配置为负、转手率超标等状况无人转回 ⑦。

### 8.2 改法（薄）

**一个函数** `attribution_recos(attribution, turnover_limit)` — 把归因 dict 翻译成 `list[dict]` 反哺建议。

#### 8.2.1 `api.py` 新增 `attribution_recos()`

```python
def attribution_recos(
    attribution: dict[str, Any],
    turnover_limit: float = 0.4,
) -> list[dict[str, Any]]:
    """Turn an attribution dict into transform recommendations (A3 feed).

    Each reco: {code, severity, branch, description, transform_hint?}.
    No side effects; caller decides what to do.
    """
    recos: list[dict[str, Any]] = []

    # Brinson — 行业配置贡献为负 → 中性化
    brinson = attribution.get("brinson", {})
    alloc = float(brinson.get("allocation_return", 0.0))
    if alloc < -0.005:
        recos.append({
            "code": "RECO_INDUSTRY_ALLOC_NEG",
            "severity": "warn",
            "branch": "back_to_§7",     # ⑦ 变换
            "description": f"Industry allocation contributed {alloc:.2%} (negative)",
            "transform_hint": "neutralize_industry",
        })

    # Factor regression — R² 高 → 风格暴露
    fa = attribution.get("factor", {})
    rsq = float(fa.get("r_squared", 0.0))
    if rsq > 0.85:
        recos.append({
            "code": "RECO_FACTOR_OVEREXPLAIN", "severity": "info",
            "branch": "back_to_§7",
            "description": f"Factor R²={rsq:.2f}, strategy largely explained by known factors",
            "transform_hint": "neutralize_mcap",
        })
    if rsq < 0.05 and float(fa.get("alpha", 0.0)) > 0:
        recos.append({
            "code": "RECO_ALPHA_HIDDEN", "severity": "info",
            "branch": "back_to_§3",     # ③ 想法
            "description": f"R²={rsq:.2f} but alpha>0 → unexplained alpha, mine more factors",
        })

    # 选股显著性
    sel = attribution.get("selection", {})
    p = float(sel.get("selection_p_value", 1.0))
    if p > 0.05:
        recos.append({
            "code": "RECO_STOCK_SEL_INSIG", "severity": "warn",
            "branch": "back_to_§3",
            "description": f"Stock selection not significant (p={p:.3f})",
        })

    # 成本 / 换手
    cost = attribution.get("cost", {})
    tur = float(cost.get("turnover_monthly", 0.0))
    if tur > turnover_limit:
        recos.append({
            "code": "RECO_TURNOVER_HIGH", "severity": "warn",
            "branch": "back_to_§7",
            "description": f"Monthly turnover {tur:.2%} > {turnover_limit:.0%} limit",
            "transform_hint": "ts_smooth",
        })

    return recos
```

#### 8.2.2 `backtest run --with-attribution` 出口挂一行

```python
# cli_commands/backtest.py:_cmd_run 末尾
if args.with_attribution and result.get("attribution"):
    recos = do("attribution_recos", attribution=result["attribution"],
               turnover_limit=args.turnover_limit)
    result["recommendations"] = recos
    for r in recos:
        print(f"[{r['severity'].upper()}] {r['code']} → {r['branch']}: {r['description']}")
```

#### 8.2.3 反哺到 A3

`auto_transform_loop` 加可选参数 `from_reco: dict | None`：

```python
def auto_transform_loop(factor, start, end, max_iter=3,
                       base_returns=None,
                       from_reco: dict | None = None) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    current_name = factor
    horizon = 5

    # 第一次循环：若提供了 reco，从 reco 的 transform_hint 直接 advise
    for i in range(max_iter):
        if i == 0 and from_reco and from_reco.get("transform_hint"):
            judgement = {"transform_hint": from_reco["transform_hint"],
                         "reasons": [from_reco.get("description", "from reco")],
                         "decision": "transform"}
        else:
            judgement = do("judge_factor", factor=current_name, start=start, end=end)
        history.append({"iter": i, "factor": current_name, **judgement})
        # ... 余下与 §7 相同
```

### 8.3 验收

```bash
analysis-v2 backtest run --mode strategy --strategy-name P6 \
  --start 2018-01-01 --end 2025-12-31 --with-attribution --json \
  | jq '.recommendations[] | select(.severity=="warn")'

# 反哺到 eval
RECO=$(analysis-v2 backtest run --mode strategy --strategy-name P6 \
  --with-attribution --json | jq '.recommendations[0]')
analysis-v2 eval run --factor prod_low_close_var --auto --from-reco "$RECO"
```

---

## 九、`do()` 路由表更新（4 个新 key）

`api.py:do()` task_map 追加：

```python
task_map = {
    # ... 既有 17 个保持不变 ...
    "run_backtest":           run_backtest,            # A1
    "judge_factor":          judge_factor,            # A2
    "advise_transform":      advise_transform,        # A3
    "attribution_recos":     attribution_recos,       # A4
    "auto_transform_loop":   auto_transform_loop,     # A3 编排
}
```

**Agent 一个入口记住 5 个新任务名**：

```python
do("run_backtest", factor="X", strategy_name=None, start="...", end="...")
do("judge_factor", factor="X", start="...", end="...")
do("advise_transform", judgement={...})
do("auto_transform_loop", factor="X", start="...", end="...", max_iter=3)
do("attribution_recos", attribution={...}, turnover_limit=0.4)
```

---

## 十、签名一致性自检（薄封装契约）

所有新增函数遵守原 `api.py` 的签名习惯：

| 函数 | factor 形态 | start/end | returns | 返回 |
|---|---|---|---|---|
| `run_backtest` | `str\|DataFrame\|None` | 必传 | 自动 | `dict` |
| `judge_factor` | `str\|DataFrame` | 必传（str 时用）| 自动 | `dict` |
| `advise_transform` | — | — | — | `dict\|None` |
| `auto_transform_loop` | `str`（必须） | 必传 | 自动 | `dict` |
| `attribution_recos` | — | — | — | `list[dict]` |

- ✅ `factor: str` 自动用 `FactorCache.get()`（沿用 §6 现成模式）
- ✅ `returns: None` 自动用 `cache.daily_returns()`（沿用 `group_returns` 模式）
- ✅ 输出统一 `dict` / `DataFrame`，无新类型（无 `QualityReport` dataclass 等）
- ✅ 决策树 ≤ 1 个函数体内完成，零跨文件协调

---

## 十一、`analysis_v2` 接口重构方案（极小动作）

按"薄到一根线"，现有 `api.py` **不需要重构**，只**追加 5 个函数**。以下是建议的整理动作（非阻塞，可在 Phase A 完成后做）：

### 11.1 必须做（Phase A 配套）

| 动作 | 文件 | 工作量 |
|---|---|---|
| 新增 5 个薄函数 + 路由 | `analysis_v2/api.py` | ~250 行（全薄） |
| 新增 `BacktestConstraints` | `analysis_v2/backtesting/constraints.py` | ~80 行纯 dataclass |
| CLI `backtest run` 默认池换 ZZ800 | `cli_commands/backtest.py` | 改 5 行 `add_argument` |
| CLI `eval run` 出口接 `judge_factor` | `cli_commands/eval.py` | 加 3 行 |
| CLI `eval run --auto` 接 `auto_transform_loop` | `cli_commands/eval.py` | 加 5 行 |
| CLI `backtest run --with-attribution` | `cli_commands/backtest.py` | 加 4 行 |
| `do()` task_map 追加 5 key | `cli_commands/__init__.py` 或 `api.py` | 5 行 |

### 11.2 可选整理（不阻塞 Phase A）

整理动作的判断标准：**现有函数是否被 Phase A 直接调用**？若否，留 v2 优化。

| 项 | 动作 | 必要性 |
|---|---|---|
| `evaluate_factors(factor_panels, close_panel)` 与 `quick_eval(factors, start, end)` 签名不齐 | `quick_eval` 内部转换后转 `evaluate_factors`；保留两者 | 中 |
| `walkforward` 5 个位置参数（无 `start/end`）| 加 `start/end` 关键字 alias 不破坏兼容 | 低 |
| `neutralize(by="industry")` 行业列需要硬编码 fallback | 写测试锁住 `industry_l1/l2/l3` 列名 | 中 |
| `do()` 路由表写死 17+5 项 | 改成 `inspect` 自动发现 `public` 函数 | 低 |

### 11.3 不做

- ❌ 不引入 `api_lifecycle` 命名空间
- ❌ 不把 `quick_eval` / `evaluate_factors` 合并（功能差异合法）
- ❌ 不改 `FactorEval` 方法签名（已有 18 方法保持稳定）
- ❌ 不写 `QualityReport` / `TransformPlan` / `Recommendation` dataclass

---

## 十二、错误处理与红线

### 12.1 失败模式

| 失败点 | 处理 |
|---|---|
| `run_backtest` `validate_pre_run` 拒收 | 返回 `{"status": "REJECTED_PRE_RUN", "constraint_reasons": [...]}` |
| `judge_factor` 数据缺口（NaN > 90%） | decision="inconclusive"，agent 决定补数据 |
| `advise_transform` 收到未知 hint | 返回 `None`，上游处理|
| `auto_transform_loop` `custom_factor` 编译失败 | 异常上抛（agent 看到后换 hint） |
| `attribution_recos` `attribution` 全空 | 返回空 list |

### 12.2 AGENTS.md 红线遵守

- ✅ 不动 `core/config.py` 路径常量
- ✅ 不动 `data_cache/`
- ✅ 不 `git push` / `git reset --hard`
- ✅ 不 `import akshare/tushare/baostock`（全走 `FactorCache` / `AutoDataSource`）
- ✅ 不 `pd.read_parquet` 遍历分区

### 12.3 重试规则

| 错误类型 | 上限 |
|---|---|
| 单因子 NaN | 0（标 inconclusive 给人决策） |
| DSL 编译失败 | 0（跳过该 op） |
| `auto_transform_loop` | 3（内置） |
| 第三方库 traceback | 0（上报） |

---

## 十三、实施路线图

### Week 1：A1（单线） + A2（并行）

**A1**
- [ ] `analysis_v2/backtesting/constraints.py`（dataclass + 2 纯函数）
- [ ] `api.py:run_backtest()` 薄函数（~50 行）
- [ ] `cli_commands/backtest.py:register()` 5 个 default 改 + `_cmd_run` 出口接 `run_backtest`
- [ ] `tests/test_backtest_constraints.py` 10 用例
- [ ] 验证：P6 跑默认参数 → `status=PASS`

**A2**
- [ ] `api.py:judge_factor()` 薄函数（~70 行含决策树）
- [ ] `cli_commands/eval.py` 出口加 3 行
- [ ] `tests/test_judge_factor.py` 8 用例（5 个 decision 分支 + 边界）
- [ ] 验证：5 个弱信号因子确认 transform 率 > 50%

### Week 2：A3 + A4 并行

**A3**
- [ ] `api.py:advise_transform()` (~30 行) + `auto_transform_loop()` (~30 行)
- [ ] `cli_commands/eval.py --auto` 加 5 行
- [ ] `tests/test_advise_transform.py` 6 用例
- [ ] 验证：迭代 3 次内 PASS 率 > 60%

**A4**
- [ ] `api.py:attribution_recos()` (~50 行)
- [ ] `cli_commands/backtest.py --with-attribution` 加 4 行
- [ ] `auto_transform_loop(from_reco=...)` 衔接
- [ ] `tests/test_attribution_recos.py` 5 用例
- [ ] 验证：P6 输出 ≥ 1 条 reco

### Week 3：路由 + 文档

- [ ] `do()` task_map 加 5 key
- [ ] 改 `docs/tasks/factor_eval.md` 引用新 API
- [ ] 改 `docs/tasks/backtest.md` 默认池说明
- [ ] 加 `docs/tasks/lifecycle.md` 自动闭环模板

### 验收总闸

| 验收项 | 命令 | 期望 |
|---|---|---|
| A1 默认池禁用微盘 | `backtest run --help` | `--pool` 默认 `ZZ800` |
| A1 换手超标 | `backtest run --turnover-limit 0.3` | `status=FAIL` |
| A2 决策 | 弱信号因子→`decision`/`transform_hint` | 非 pass 都有 hint |
| A3 闭环 | `eval run --factor X --auto` | iterations ≤ 3 收敛 |
| A4 反哺 | `backtest run --strategy P6 --with-attribution` | ≥ 1 条 reco |
| One-liner | `do("auto_transform_loop", factor=...)` | agent 一行跑闭环 |

---

## 十四、风险与权衡

| 风险 | 缓解 |
|---|---|
| `BacktestConstraints` 默认过严，存量策略全 FAIL | 首版默认 `strict=False` 灰度 1 周后切 `True` |
| `judge_factor` 阈值与文档不一致 | 阈值集中 `JUDGE_THRESHOLDS` dict 单一索引 |
| `advise_transform` 决策树过拟合历史 | 提供 `thresholds` 参数让 agent 覆盖；A3 失败回退 A2 |
| `attribution_recos` 误报 | `severity` 三级 `info/warn/critical`，信息级不触发自动回退 |
| 薄函数耦合 do() 路由 | `do()` 本身是 dict lookup，新增 zero cost |

---

## 十五、文件清单

### 新增

```
analysis_v2/
├── backtesting/
│   └── constraints.py                       ← A1 (~80 行)
├── tests/  (or tests/)
│   ├── test_backtest_constraints.py         ← A1 (10 用例)
│   ├── test_judge_factor.py                 ← A2 (8 用例)
│   ├── test_advise_transform.py             ← A3 (6 用例)
│   ├── test_auto_transform_loop.py          ← A3 (3 用例)
│   └── test_attribution_recos.py            ← A4 (5 用例)

docs/design/
└── lifecycle_automation_design_20260713.md  ← 本文件

docs/tasks/
└── lifecycle.md                              ← agent 任务模板
```

### 修改（最小）

| 文件 | 改动 |
|---|---|
| `analysis_v2/api.py` | 追加 5 个薄函数（~250 行） + `do()` 路由 5 key |
| `analysis_v2/cli_commands/backtest.py` | `register()` default 改 5 行；`_cmd_run` 出口 4 行 |
| `analysis_v2/cli_commands/eval.py` | `run` 出口 3 + 5 = 8 行 |
| `analysis_v2/cli_commands/__init__.py` | 可能加 1 行（若有共享 `_shared` helper） |

### 不动

- `analysis_v2/evaluation/unified/evaluator.py`（FactorEval 全保留）
- `analysis_v2/backtesting/attribution.py`（4 个归因函数保留）
- `analysis_v2/backtesting/unified_bt.py:run_backtest`（接 constraints 参数，但不改内部逻辑）
- `analysis_v2/core/config.py` / `core/run_context.py`
- `data_cache/` 全部

---

## 十六、薄封装的好处（与 v1 中间层方案对比）

| 维度 | v1（中间层 `api_lifecycle`） | v2（薄薄挂到 `api`） |
|---|---|---|
| 新命名空间 | `analysis_v2.api_lifecycle` + `orchestration/` 2 新目录 | 0 |
| 新 dataclass | `QualityReport` / `TransformPlan` / `Recommendation` 3 个 | 0 |
| Agent 学习成本 | `from analysis_v2.api_lifecycle import run_pipeline` 新词 | `do("auto_transform_loop", factor=X)` 已知 |
| 签名一致性 | 新接口新风格，需对照原 `api` | 完全沿用 `factor: str\|DataFrame` 模式 |
| 测试复杂度 | 需 mock 中间层 | 直接 mock `FactorEval` / `run_backtest` |
| 增量代码行数 | ~800 行（含类） | ~250 行（全是 if-elif/纯 dict）|
| 可降级 | 删 `api_lifecycle` 全套 | `do()` 删 5 key 即可回退 |

---

## 十七、附：Agent 调用范本

```python
from analysis_v2.api import do

# ① 评估 + 判定（一行）
j = do("judge_factor", factor="prod_low_close_var",
       start="2024-01-01", end="2025-12-31")

# ② 不达标自动跑闭环
loop = do("auto_transform_loop", factor="prod_low_close_var",
          start="2024-01-01", end="2025-12-31", max_iter=3)

# ③ 跑策略回测带约束 + 归因
bt = do("run_backtest", strategy_name="P6_SecondSalaryV1",
        start="2018-01-01", end="2025-12-31",
        pool="ZZ800", with_attribution=True)

# ④ 把归因反哺到下一轮因子循环
recos = bt["recommendations"]
loop2 = do("auto_transform_loop", factor="prod_amt_std",
           start="2024-01-01", end="2025-12-31",
           from_reco=recos[0] if recos else None)
```

**全程只记 `do()` 一个函数**。Phase A 上线后，agent 写一句话脚本即可跑完整 14 阶段中的 ⑦-⑪ 主回路。

---

# 完。
