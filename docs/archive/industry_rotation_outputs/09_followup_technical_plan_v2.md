# Industry Rotation Research — Follow-Up Technical Plan v2

**日期**: 2026-07-14
**前置**: `00_research_plan.md` / `04_final_report.md` / `05_followup_technical_plan.md` / `06_implementation_plan.md` / `08_followup_technical_plan.md`
**前置代码**: v1 (已冻结), W1~W4/W6 实跑过骨架, R5/R8/Plan B 仅 scaffolding
**目的**: 把方案的"承诺"和"实跑"对齐, 把用户提出的 5 个硬伤映射到具体动作, 把 3 个 v2 阶段新发现的硬伤补齐

---

## §0 TL;DR

**一句话**: 行业层反转信号(composite_3f IC=-0.114)证据扎实, 是方案唯一可信的部分;个股层三策略版本互相打架、grid search 见过 OOS 数据、风险叠加 L1 止损反逻辑, 这三件事必须在 v2 解决, 否则上仓位就是送钱。

**当前 YAML baseline 的真相** (用户最容易误解的点):
- `walk_forward_baseline.avg_oos_sharpe: 0.725` — 8 窗口 OOS 均值
- `walk_forward_baseline.stability: 0.625` — 5/8 窗口 Sharpe > 0
- `walk_forward_baseline.decision: "CONDITIONAL"` — 没达到 P0 通过门槛 (>0.5 **且** ≥70%)

**v2 不是"再优化一遍"**, 而是把当前 CONDITIONAL 决策"上调到 PASS 或下调到 FAIL", 并补 3 个新发现的硬伤。决策树在 §7。

**给用户的 5 个最关键动作**:
1. 重跑 per-window grid search (W1v2), 真正 OOS 测一次, 不要循环论证
2. 去掉 W4 的 L1 止损层 (反逻辑已证实), 只保留 L2/L3 + 加 regime gate
3. 把 W6 混合框架的 `HybridStrategy` 类实现完(目前只有接口)
4. 把 plan B (ETF 轮动) 跑出对比报告, 作为个股方案失效时的备选
5. 写 `07_followup_completion_report.md` 做最终 GO/NO-GO 决策 (§6.7)

---

## §1 现状盘点 — 实际跑出来的 vs 方案写的

### 1.1 工作流状态对照

| ID | 名称 | v1 计划状态 | 实际状态 | 主要差距 |
|:--:|------|:-----------:|:--------:|---------|
| W1 | True Walk-Forward | "P0, 3-4 天, 432 回测" | ✅ 跑了 8 窗口 (v2 加的扩展) | 但**不是真正 OOS**: W2 用了全周期 grid search, 见 §2.1 |
| W2 | 策略锁定 | "P0, 1 天" | ✅ YAML frozen baseline 已存 | `decision=CONDITIONAL`, baseline 数字是带窥探的 |
| W3 | 现实成本/流动性 | "P1, 2 天" | ✅ 5 场景跑过, 容量 > 5亿 | ✓ 这部分是真完成的 |
| W4 | 回撤控制层 | "P1, 2 天" | ✅ L1+L2+L3 实现并跑过 | **L1 反逻辑 (Sh 0.674→0.539)**, 见 §2.2 |
| W5 | H2 概念数据基础 | "P2, 5-7 天" | ⏸ scaffold 阶段 (concept_rotation_test 613行) | 数据 PIT 还没建 |
| W6 | 混合框架 | "P3, 设计先行" | ⚠ 50% — 接口完整, **无 HybridStrategy 类** | 见 §2.3 |
| R5 | Paper Trading 30 天 | (08 新加) | ⏸ monitor 完整但没接 `--start/--end` | 见 §6.5 |
| R8 | Concept PIT | (08 新加) | ⏸ concept_industry_mapping.py 118 行 | 见 §6.4 |
| Plan B | ETF Rotation | (08 新加) | ⏸ etf_vs_stock_pick.py 739 行, 无对比输出 | 见 §6.6 |
| 07 | 完成报告 | — | ❌ 没写 | 见 §6.7 |

### 1.2 用户 5 个批评点 vs 现存方案覆盖度

| 用户批评 | 在 05/06/08 里的覆盖 | v2 需新增的动作 |
|---|:---:|---|
| (1) OOS 不真, grid search 见过 OOS 数据 | ⚠ W1 提了但只说"做 walk-forward", **没说必须 per-window grid search** | §3 W1v2: **per-window** grid search, 每个 train 选参数, 一次性 test |
| (2) 三份报告互相打架 (H/N/O 不同最优) | ⚠ W2 提了"锁定一个", **没说明怎么收敛** | §3.5 三策略收敛试验: 跑在真 OOS 上, 选实际最优 |
| (3) H2 完全没验证 | ⚠ W5 列了, 但只 P2, 没排期 | §6.4 排到 week 4 后台跑, 但 v2 主结论不依赖它 |
| (4) MDD -51.6% / 样本小 | ⚠ W4 提了, 但 L1 反逻辑没识别 | §4 W4v2: 砍 L1, 换 regime gate |
| (5) 成本模型偏理想化 | ✅ W3 已跑容量测试, 结论"5亿 AUM 可用" | §6.7 写在 07 报告里, 不再优化 |

### 1.3 已落地的基础设施(可直接复用, 不要重新造)

```
数据 / 算法层
├── analysis_v2/strategies/industry_rotation.py        # IndustryRotationV1 (frozen)
├── analysis_v2/strategies/_market_gate.py            # regime gate (08 §1 抽出的)
├── analysis_v2/backtesting/risk_drawdown.py          # L1+L2+L3 实现完整
├── analysis_v2/backtesting/market_impact.py          # Almgren-Chriss 函数齐备
├── analysis_v2/backtesting/walk_forward.py           # PurgedWalkForwardConfig
├── analysis_v2/api/industry_signal.py                # IndustrySignal dataclass
└── analysis_v2/api/human_picks.py                    # HumanPick dataclass

回测 / 验证层
├── scripts/research/industry_rotation_walkforward.py    # W1 基础(v2 要扩展, 见 §3)
├── scripts/research/industry_cost_stress_test.py        # W3 完整
├── scripts/research/industry_risk_overlay_test.py       # W4 基础(L1 部分重做)
├── scripts/research/industry_etf_vs_stock_pick.py       # Plan B 基础
└── scripts/monitor/industry_rotation_monitor.py         # R5 基础(加参数)

配置 / 注册
├── config/strategies/industry_rotation_v1.yaml           # FROZEN (要更新 baseline 字段, 不动 params)
└── analysis_v2/backtesting/strategies/registry.py       # 策略注册表

测试
├── tests/strategies/test_industry_rotation_oos_baseline.py  # OOS baseline 锁值
├── tests/strategies/test_market_gate.py                       # 08 加的, 3 用例
└── tests/api/test_hybrid_framework.py                         # 08 加的, 接口锁值
```

---

## §2 关键诊断 — v2 新发现的 3 个硬伤

这 3 个硬伤**在 05/06/08 里没有识别**, 是 v2 必须先讲清楚的不然一切都白做。

### 2.1 硬伤①: W1 的"8 窗口"实质上仍是带窥探的 OOS

**症状**:
- `scripts/research/industry_rotation_walkforward.py` 现在的逻辑: 每个 train 窗口只跑 `param_grid_size=1` (单参数集), 不是 grid search
- 但 YAML 锁定的 N=4/K=5/R=10/w_eps=0.5 这组参数, **是在 2020-2026 全周期 grid search 选出来的** (来自 `01_industry_rotation_v2.py` 的 top-10 结果表, 见 04_final_report §3.3)
- 然后这组参数被拿去 8 窗口回测, 报出 avg OOS Sharpe 0.725

**为什么是硬伤**:
这等于"用全周期(包含 2025-2026)选参数 → 再用同一组参数回测 2025-2026 窗口"。
参数搜索过程见过 OOS 数据, 报出来的 OOS Sharpe **必然高估**。

**修复**: §3 详述, 核心是 **per-window grid search**——每个 train 窗口自己选参数, 不允许用全周期选好的参数。

### 2.2 硬伤②: W4 的 L1 止损层已被证实反逻辑

**症状** (`industry_risk_overlay_test.py` 实跑结果):
- 基准 (无风险叠加) Sharpe = **0.674**, MDD = -28.34%
- 仅 L1 止损叠加 Sharpe = **0.539**, MDD = -29.10% (Sharpe **变差**)
- L2/L3 不触发 (回测全程回撤没到 -15%)

**反逻辑根源**:
- 行业轮动本质是**反转**: 买超跌行业, 期望均值回归
- L1 止损触发 = "过去亏了 → 减仓", 但**反转策略正好相反**: 过去亏的可能是"已经在超跌位, 准备反弹"的品种
- 实操上变成"低位割肉 → 反弹踏空", 这是 L1 触发后最常见的微结构, 实盘会反复出现

**修复**: §4 详述, **砍 L1**, 只保留 L2 (vol targeting) + L3 (sector cap), 并加 regime gate (`_check_market_gate` 抽出后已可用) 作为真正的市场层风控。

### 2.3 硬伤③: W6 混合框架只做了 50%

**症状**:
- `analysis_v2/api/industry_signal.py`: `IndustrySignal` dataclass ✅
- `analysis_v2/api/human_picks.py`: `HumanPick` dataclass ✅
- `tests/api/test_hybrid_framework.py`: 接口锁值 ✅
- **缺**: `analysis_v2/strategies/hybrid_rotation.py` 里**没有** `HybridStrategy` 类实现
- 用户原话 "行业信号 + 人工选股结合的框架", 落不到代码上

**为什么是硬伤**:
用户已经明确表示对"纯量化选不出茅台"这件事有疑虑, 混合框架不是锦上添花, 是用户的**核心需求之一**。如果只有接口没实现, 等于这条线没做。

**修复**: §5 详述, 给出 `HybridStrategy` 类的完整设计 (3 模式: `quant_only` / `human_only` / `hybrid`)。

---

## §3 W1v2 — Per-Window Grid Search (P0, 2天)

> 这是 v2 的核心, 决定了**整个方案 GO 还是 NO-GO**。

### 3.1 重新定义"真正 OOS"的判定逻辑

| 流程 | 是否带窥探 | v2 是否接受 |
|------|:-----------:|:-----------:|
| A: 全周期 grid search → 选 best params → 在 test 段测 | ❌ 带窥探 | ✗ |
| B: 全周期定一组 params → 8 段 walk-forward (现在的做法) | ⚠ 部分窥探 | ✗ |
| **C: 每 train 窗口独立 grid search → 各自 best → 测各自 test** | ✅ 真正 OOS | ✓ |

**C 流程的关键约束**:
- 每个 train 窗口的 grid search **不能见到 test 段任何数据**
- 每个 test 段**只测一次**, 不允许回头调参
- 报出来的 OOS Sharpe 是 8 段独立值的均值, 不允许"取最好的那一段"

### 3.2 时间轴 (沿用 05 的 9 窗口设计)

```
Window 1:  [Train 2020-01 ~ 2021-12] [Purge 5d] [Test 2022-01 ~ 2022-06]
Window 2:  [Train 2020-01 ~ 2022-06] [Purge 5d] [Test 2022-07 ~ 2022-12]
Window 3:  [Train 2020-01 ~ 2022-12] [Purge 5d] [Test 2023-01 ~ 2023-06]
Window 4:  [Train 2020-01 ~ 2023-06] [Purge 5d] [Test 2023-07 ~ 2023-12]
Window 5:  [Train 2020-01 ~ 2023-12] [Purge 5d] [Test 2024-01 ~ 2024-06]
Window 6:  [Train 2020-01 ~ 2024-06] [Purge 5d] [Test 2024-07 ~ 2024-12]
Window 7:  [Train 2020-01 ~ 2024-12] [Purge 5d] [Test 2025-01 ~ 2025-06]
Window 8:  [Train 2020-01 ~ 2025-06] [Purge 5d] [Test 2025-07 ~ 2025-12]
Window 9:  [Train 2020-01 ~ 2025-12] [Purge 5d] [Test 2026-01 ~ 2026-06]
```

注: 原 05 是 6 个月 test / 9 窗口. v2 改 8 窗口配 8 test 段, 跟现有 YAML baseline (8 windows) 对齐。

**为什么 expanding 而不是 rolling**:
行业反转信号是**长周期因素** (composite_3f 用 60d 动量, 反转窗口需要足够样本), rolling window 可能丢掉 regime 信息, 现有代码是 expanding, 沿用。

**为什么 purge 5d**:
因子计算涉及 MA20/MA60, 调仓点用 10d, purge 5d 避免边界 lag 渗透。embargo 不需要——rebalance 10-20d, 不会在 purge 后立即交易同批股票。

### 3.3 参数空间 (锁定变种为 N_eps_dmi)

```python
PARAM_GRID = {
    "n_industries":     [2, 3, 4, 5],           # 行业数
    "stocks_per_industry": [5, 10],             # K, 15 不在范围 (太分散)
    "rebalance_days":   [10, 20],               # R
    "blend_weight_eps": [0.2, 0.3, 0.5],        # w_eps
}
# 4 × 2 × 2 × 3 = 48 组合 / 窗口, 8 窗口 = 384 次回测
```

**先跑 N_eps_dmi 一个变种**, 通过后**再**跑 H_eps_reversal 和 O_eps_mfs_reversal 做收敛确认(见 §3.5)。

### 3.4 输出指标 + 判定逻辑

```python
@dataclass
class WalkForwardWindow:
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict              # 这次 train 选出来的
    test_sharpe: float
    test_ar: float
    test_mdd: float
    test_turnover: float
```

| 指标 | 定义 | 通过门槛 |
|------|------|----------|
| `avg_oos_sharpe` | 8 窗口 test_sharpe 均值 | **> 0.5** |
| `oos_sharpe_std` | 跨窗口标准差 | 越小越好, 不卡死 |
| `stability` | test_sharpe > 0 的窗口占比 | **>= 0.75** (6/8) |
| `sharpe_drop` | 全周期 Sharpe - avg_oos_sharpe | < 0.5 不过拟合 |
| `param_stability` | 8 窗口 best_params 众数占比 | > 50% 为强稳定 |

**判定规则** (按优先级):
- PASS: avg_oos_sharpe > 0.5 **且** stability >= 0.75
- CONDITIONAL: 单边达标 → 报告明示, 由 07 决策文档处理
- FAIL: 双边都不达 → 触发 §6.6 Plan B

### 3.5 三策略收敛试验 (并发, 不增加 W1v2 时间)

为了让 v1 锁定有依据, 在 per-window grid search 完成后, **用同一个流程跑 H_eps_reversal 和 O_eps_mfs_reversal**:

| 变种 | 依据来源 (04_final_report) | 期望结论 |
|------|--------------------------|----------|
| N_eps_dmi | 2020-2026 Sharpe 1.197 排第 1 | v2 期望再次胜出 |
| H_eps_reversal | Phase 3 报告推荐 | 应被 N_eps_dmi 超过 |
| O_eps_mfs_reversal | 2014-2026 完整周期第 1 | v2 跑 2020-2026 期望劣于 N |

**如果 v2 OOS 结果三策略不分上下 (Stdev 区间重叠)**, 触发"**三版本稳定性测试**": 在 384 次回测的子集上, 对每个变种重跑一遍, 看哪一版在更多子集上是赢家。赢家定为 v1 锁定。

### 3.6 W1v2 的实现补丁清单

需要改的不是从零写, 而是对 `industry_rotation_walkforward.py` 做 4 处补丁:

```python
# === 补丁 1: 加 per-window grid search 入口 ===
def grid_search_in_window(
    close, ind_close, factor_panels,
    train_start, train_end,
    param_grid: dict,
    base_kwargs: dict,
) -> dict:
    """在 train 窗口内做 grid search, 返回 best_params dict."""
    best = {"params": None, "train_sharpe": -np.inf}
    for params in iter_param_grid(param_grid):
        bt = backtest_strategy(
            ..., **base_kwargs, **params,
            start=train_start, end=train_end,
        )
        s = compute_sharpe(bt)
        if s > best["train_sharpe"]:
            best = {"params": params, "train_sharpe": s}
    return best

# === 补丁 2: train/test pipeline 不共享参数缓存 ===
def run_one_window(close, ..., window_def):
    base_kwargs = {...}                   # base, 不含 params
    best = grid_search_in_window(         # 自己选
        ..., train_start=w.train_start, train_end=w.train_end,
    )
    test = backtest_strategy(             # 一次性 test
        ..., **best["params"], start=w.test_start, end=w.test_end,
    )
    return WalkForwardWindow(..., best_params=best["params"])

# === 补丁 3: 8 窗口报告 ===
def summarize_windows(windows: list[WalkForwardWindow]) -> dict:
    sharpes = [w.test_sharpe for w in windows]
    return {
        "avg_oos_sharpe": np.mean(sharpes),
        "oos_sharpe_std": np.std(sharpes),
        "stability": np.mean([s > 0 for s in sharpes]),
        "sharpe_drop": full_sharpe - np.mean(sharpes),
        "param_mode": mode_of_params(windows),
    }

# === 补丁 4: YAML baseline 字段更新函数 ===
def update_yaml_baseline(summary: dict, run_id: str) -> None:
    """更新 industry_rotation_v1.yaml 的 walk_forward_baseline 字段.
    严禁动 params (FROZEN)."""
    ...
```

**保留兼容**:
- 现有的 `IndustryRotationV1.generate()` 接口不动
- 现有 `test_industry_rotation_oos_baseline.py` 签名不动 (但 baseline 数值会更新, 见 §3.7)
- 现有 `IndustryRotationV1._check_market_gate` 委派给 `_market_gate.check_market_gate` (08 §1 已抽)

### 3.7 YAML baseline 字段更新模板

W1v2 通过后, 更新**只**这几个字段, 严禁动 params:

```yaml
walk_forward_baseline:
  avg_oos_sharpe: <W1v2 数字>
  oos_sharpe_std: <W1v2 数字>
  sharpe_drop: <W1v2 数字>
  stability: <W1v2 数字>
  param_mode: {n: <W1v2 众数>, k: ..., r: ..., w: ...}
  decision: "PASS" | "CONDITIONAL" | "FAIL"     # ← 根据 §3.4 判定
  run_id: "industry_wf_v2_<时间戳>"
  revalidation_date: "<本次 W1v2 日期>"
```

### 3.8 不变量检查 (防自欺欺人)

W1v2 报告里必须包含一份"自检清单", 否则不算完成:

| 自检项 | 检查方法 |
|--------|---------|
| 每窗口 test 段**严格不重叠** | 时间轴断言, 不允许重叠 > 1d |
| 每窗口 train 段**递增** (expanding) | assert train_end[i] < train_end[i+1] |
| 每窗口 grid search **只看 train** | 代码静态检查, test 数据不能进 grid |
| 每个 test 段**只跑一次** | 调用栈记录, 不能多次回测后挑最好 |
| best_params 不允许"取最好" | 不允许 `argmax(test_sharpe)` 用作选参依据 |

---

## §4 W4v2 — 砍 L1 + 加 Regime Gate (P0, 1天)

### 4.1 重设计 (基于 W4 实跑结果)

| 风险层 | 来源 | v2 决定 |
|--------|------|:--------:|
| L1 回撤止损 | `risk_drawdown.apply_drawdown_stop` | **✗ 砍掉** — 反逻辑 |
| L2 波动率目标 | `risk_drawdown.apply_volatility_target` | ✓ 保留, 但只在 vol > 25% 时触发 |
| L3 行业集中度 | `risk_drawdown.apply_sector_cap` | ✓ 保留, 上限 35% (略降) |
| **L0 市场 gate** (新增) | `IndustryRotationV1._check_market_gate` 已实现, 08 §1 抽出 | ✓ **核心**, 默认 ON |

**L0 市场 gate 的逻辑** (来自 08 §1 已抽出的 `check_market_gate`):
```python
def check_market_gate(
    close_panel: pd.DataFrame,
    date_pos: int,
    breadth_threshold: float = 0.25,      # 5 日内创新低比例 < 25% = panic
    vol_spike_multiple: float = 2.5,      # 60 日波动率倍数 > 2.5 = panic
    breadth_window: int = 5,
    vol_window: int = 60,
) -> tuple[bool, str]:
    """返回 (is_safe_to_trade, reason)."""
    ...
```

触发逻辑:
- **Breadth panic**: 5 日内 close < MA20 的股票占比 < 25% → 全市场急跌 → 暂停买入
- **Vol spike**: 当日波动率 > 60 日中位数 2.5x → 暂停买入
- 暂停信号意味着"持仓不变, 不开新仓", 不是清仓

**和 L1 止损的关键区别**:
| 维度 | L1 回撤止损 (砍) | L0 市场 gate (新) |
|------|------------------|-------------------|
| 触发基础 | 自身组合**历史回撤** | **市场截面状态** |
| 触发时机 | 已经亏了 | 还没亏 (但市场状态差) |
| 反应方向 | 反逻辑 (反转策略致命) | 正逻辑 (cash is a position) |
| 实盘体验 | 反复割肉踏空 | 提前离场, 拿着现金等机会 |

### 4.2 W4v2 回测变种矩阵

| 变种 | L0 gate | L2 vol target | L3 sector cap | 期望 Sharpe | 期望 MDD |
|------|:--:|:--:|:--:|------:|------:|
| baseline (无风险) | ✗ | ✗ | ✗ | 基线 | 基线 |
| 仅 L0 | ✓ | ✗ | ✗ | 与 baseline 接近 | 微降 |
| L0 + L2 | ✓ | ✓ | ✗ | 持平或微降 | 降 (高波市场) |
| L0 + L3 | ✓ | ✗ | ✓ | 持平 | 微降 |
| 全开 (L0+L2+L3) | ✓ | ✓ | ✓ | **优先** | **优先** |

判定:
- 全开 Sharpe 比 baseline 不退化 (> 0.5\*baseline), 且 MDD 改善 ≥ 5 个百分点 → ON
- Sharpe 退化 > 30% → OFF, 改只挂 L0 gate

### 4.3 YAML 风险控制字段更新 (W1v2 通过后)

```yaml
risk_controls:
  market_gate:                          # 新增 L0
    enabled: true
    breadth_threshold: 0.25
    vol_spike_multiple: 2.5
  volatility_target: 0.20               # L2 不变
  max_sector_exposure: 0.35             # L3 略紧 (从 0.40)
  max_drawdown_exit: null               # L1 砍掉
  drawdown_reduce_50: null              # L1 砍掉
```

---

## §5 W6v2 — 量化+人工混合框架完整设计 (P1, 3天)

> 这是用户**明确要求**的部分, 必须从"只有接口"做到"可跑端到端"。

### 5.1 设计目标

```
+-----------------------------------------------------+
|              Quant + Human Hybrid Rotation            |
+-----------------------------------------------------+
|                                                       |
|  +-------------------+      +----------------------+  |
|  | Quant Industry    |      | Human Stock Picker   |  |
|  | Layer             |      |                      |  |
|  | composite_3f      |      | CSV / Excel / Notion |  |
|  | -> bottom-N 行业  |      | industry,symbol,w,理由|  |
|  +---------+---------+      +-----------+----------+  |
|            \                            /            |
|             +-------+----+------+--------+            |
|                     |    |     |                      |
|               +-----v----v-----v-------+              |
|               | HybridStrategy         |              |
|               | mode: hybrid           |              |
|               | quant_industries: auto |              |
|               | human_industries: 手动 |              |
|               +-----------+------------+              |
|                           |                           |
|                  +--------v-----------+               |
|                  | Portfolio Builder  |               |
|                  | - 权重融合         |               |
|                  | - 行业层风控 (L0/L2)|              |
|                  | - 集中度限制       |               |
|                  +--------+-----------+               |
|                           |                           |
|                  +--------v-----------+               |
|                  | 回测 / Paper / Live|               |
|                  +--------------------+               |
+-----------------------------------------------------+
```

### 5.2 三种运行模式

| 模式 | 谁选行业 | 谁选股 | 用途 |
|------|---------|--------|------|
| `quant_only` | 策略 (composite_3f) | 策略 (N_eps_dmi 或行业反转 stock) | 当前回测基线 |
| `human_only` | 用户 CSV 指定 | 用户 CSV 指定 | 完全人工 + 系统风控 |
| **`hybrid`** (默认) | 策略指定 N 个; 剩余槽位给人工指定 | 行业层: 量化; 行业内: 人工 | **用户最关心的形态** |

### 5.3 HybridStrategy 类设计

**新建** `analysis_v2/strategies/hybrid_rotation.py`:

```python
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional
import pandas as pd

class HybridMode(str, Enum):
    QUANT_ONLY = "quant_only"
    HUMAN_ONLY = "human_only"
    HYBRID = "hybrid"


@dataclass
class HybridConfig:
    """混合策略配置."""
    mode: HybridMode = HybridMode.HYBRID

    # 行业层 (量化部分)
    quant_industry_signal: str = "composite_3f"
    quant_n_industries: int = 4              # quant_only/HYBRID 用

    # 行业层 (人工部分)
    human_picks_path: Optional[Path] = None  # CSV 路径
    human_n_industries: int = 0              # hybrid 时留给人

    # 个股层
    quant_stock_factor: str = "dmi"          # quant_only/HYBRID 默认
    quant_stocks_per_industry: int = 5
    human_stocks_per_industry: int = 5       # human_only/HYBRID 时人工给

    # 调仓 / 持仓
    rebalance_days: int = 10
    max_positions: int = 20
    weighting: str = "equal"                 # equal / score_weighted

    # 风控 (走 analysis_v2.backtesting.risk_drawdown, 不再单独实现)
    use_market_gate: bool = True
    volatility_target: Optional[float] = 0.20
    max_sector_exposure: float = 0.35

    # 输出
    output_dir: Path = ...


class HybridStrategy:
    """混合策略主类. 三模式共用.

    调用方式:
        strat = HybridStrategy(cfg)
        nav, positions = strat.run(start, end, initial_cash)
    """

    def __init__(self, cfg: HybridConfig):
        self.cfg = cfg
        self._load_panels()             # close, factors, industry map

    def _load_panels(self) -> None:
        """复用 FactorCache + IndustryMapping, 不重写 IO."""
        ...

    def _quant_industries(
        self, rebal_date: pd.Timestamp,
    ) -> list[str]:
        """composite_3f bottom-N."""
        ...

    def _quant_stocks(
        self, industry: str, rebal_date: pd.Timestamp,
    ) -> list[str]:
        """行业内 DMI/EPS 截面排名 top-K."""
        ...

    def _human_picks(
        self, rebal_date: pd.Timestamp,
    ) -> dict[str, list[str]]:
        """读 human_picks_path 的 CSV, 筛选截至 rebal_date 的记录."""
        ...

    def _build_target_portfolio(
        self, rebal_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """核心: 三模式分流的组合构建."""
        if self.cfg.mode == HybridMode.QUANT_ONLY:
            industries = self._quant_industries(rebal_date)
            stocks_map = {
                ind: self._quant_stocks(ind, rebal_date)
                for ind in industries
            }
        elif self.cfg.mode == HybridMode.HUMAN_ONLY:
            human_map = self._human_picks(rebal_date)
            stocks_map = human_map
        else:  # HYBRID
            quant_inds = self._quant_industries(
                rebal_date,
            )[: self.cfg.quant_n_industries - self.cfg.human_n_industries]
            human_map = self._human_picks(rebal_date)
            human_inds = list(human_map.keys())[: self.cfg.human_n_industries]
            all_inds = quant_inds + human_inds

            stocks_map = {}
            for ind in all_inds:
                if ind in human_map:
                    stocks_map[ind] = human_map[ind]
                else:
                    stocks_map[ind] = self._quant_stocks(ind, rebal_date)
        # 风控 + 集中度限制
        return self._apply_risk_overlay(stocks_map, rebal_date)

    def _apply_risk_overlay(self, ...):
        """复用 risk_drawdown 模块, 不再实现 L0/L2/L3."""
        from analysis_v2.backtesting.risk_drawdown import (
            apply_market_gate, apply_volatility_target, apply_sector_cap,
        )
        ...

    def run(
        self, start: str, end: str, initial_cash: float,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """端到端回测. 返回 (nav_series, positions_df)."""
        ...
```

### 5.4 人工选股输入 CSV 格式

```csv
date,industry_code,symbol,weight,rationale
2026-07-15,801010.SI,600519.SH,0.30,"高端白酒龙头, Q2 业绩超预期"
2026-07-15,801010.SI,000858.SZ,0.25,"白酒次选, 估值修复空间"
2026-07-15,801080.SI,002475.SZ,0.50,"精密制造, AI 服务器订单"
2026-07-22,801080.SI,300750.SZ,0.50,"锂电龙头, 出货量回升"
```

字段:
- `date`: 适用日期 (≥ 此日期生效, 直至下次覆盖或过期)
- `industry_code`: SW L1 代码
- `symbol`: 个股代码
- `weight`: 行业内权重 (0-1, 默认等分)
- `rationale`: 选股理由 (审计用, 不进策略逻辑)

### 5.5 三件套输出

`HybridStrategy.run()` 输出三件套 (遵循 AGENTS.md 强制约定):

```
data_cache/temp/research/hybrid_v1_<run_id>/
├── result.json
│   ├── mode: "hybrid" | "quant_only" | "human_only"
│   ├── nav: {start, end, total_return, sharpe, mdd, ...}
│   ├── positions_per_rebal: [..., {date, holdings, weights}, ...]
│   ├── human_contribution: {  # human slots 占比
│       "pct_human_industries": 0.5,
│       "pct_human_stocks": 0.25,
│       "alpha_attribution": ...
│   }
│   └── vs_baseline: {quant_only_sharpe, hybrid_sharpe, delta}
├── report.md   # Markdown 报告, 人读
└── manifest.json   # 命令 / 参数 / git SHA / 时间
```

### 5.6 测试用例 (`tests/strategies/test_hybrid_strategy.py` 新增)

| 用例 | 检查 |
|------|------|
| `test_quant_only_equivalence` | mode=quant_only 时, Sharpe 与原 N_eps_dmi baseline 偏差 < 5% |
| `test_human_only_loads_csv` | 人为构造 5 行业 × 3 股的 CSV, 能完整加载并跑完 |
| `test_hybrid_default_split` | hybrid 默认 quant_n=3, human_n=1, slots 不重叠 |
| `test_human_overrides_quant_slot` | 当 human 行业数 > human_n, 多出的丢弃 |
| `test_missing_csv_raises` | human_only 模式 CSV 不存在时明确报错 |
| `test_market_gate_integration` | L0 gate 触发日持仓不变, 不开新仓 |

### 5.7 优先级与时间表

W6v2 用 3 天:
- Day 1: `HybridStrategy` 类实现 + 单元测试
- Day 2: `quant_only` 模式回归测试, 与现有 baseline 对齐
- Day 3: `hybrid` 模式跑一个示意回测 (手工指定 1 行业 + 策略指定 3 行业), 写 `result.json`

---

## §6 其他工作线 (R5/R8/Plan B/07)

### 6.1 R5 — Paper Trading 实跑 (3 天, 排在 W1v2 通过之后)

**目标**: 用最新 30 个交易日跑出 `nav_history.csv` + `signal_*.csv`, 看实盘 (paper) vs W1v2 数字差距。

**前置补丁**: `industry_rotation_monitor.py` 加 `--start --end --aum` 参数。

**跑法**:
```bash
# warm-up 60 天 (因子计算需要)
uv run python3 scripts/monitor/industry_rotation_monitor.py \
  --start 2026-04-15 --end 2026-07-14 --aum 1000000 \
  --strategy-config config/strategies/industry_rotation_v1.yaml
```

**验收**:
- nav_history.csv 行数 = 实际交易日数
- 调仓频率 ≈ 30 天 / 10 ≈ 3 次
- 期间 Sharpe vs W1v2 baseline 比值 ∈ [0.5, 1.5] (允许放宽)
- 写 `tests/monitor/test_monitor_output_invariants.py` 检查:
  - NAV 不能为负
  - 调仓日 = d, t+1 不应有买卖 (无 look-ahead)
  - L0 gate 触发日持仓与前日相同

### 6.2 R8 — Concept PIT 数据基础 (后台, 1.5h/8 天)

**目标**: 拉到 5+ 年的 concept_member 历史快照, 落 `data_cache/market_data/meta/concept_pit/`.

**数据源选择** (08 §2.4):
| 来源 | 接口 | 时间范围 | 评估 |
|------|------|---------|------|
| Tushare | `pro.concept_detail(trade_date='YYYYMMDD')` | 2018+ | **首选** (若 token 有效) |
| AKShare | `ak.stock_board_concept_hist_em` | 2020+ | 备选 |
| 东财爬虫 | 自实现 | 2014+ | 高成本, 不做 |

**实现路径** (`scripts/data/backfill_concept_pit.py`):

```python
#!/usr/bin/env python3
"""R8: 历史概念成分股快照补全.

存储格式 (hive 分区):
  data_cache/market_data/meta/concept_pit/date=<dt>/data.parquet
"""
import argparse
from pathlib import Path
import pandas as pd

def fetch_concept_detail(date: str, pro_client) -> pd.DataFrame:
    """单日快照."""
    try:
        df = pro_client.concept_detail(trade_date=date.replace("-", ""))
    except Exception as e:
        return pd.DataFrame()      # 拉不到不报错, 落空表
    if df is None or df.empty:
        return pd.DataFrame()
    df["date"] = date
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    out_root = Path("data_cache/market_data/meta/concept_pit")
    out_root.mkdir(parents=True, exist_ok=True)

    for dt in trading_days(args.start, args.end):
        out = out_root / f"date={dt}" / "data.parquet"
        if out.exists():
            continue          # 断点续传
        df = fetch_concept_detail(dt, get_pro_client())
        if not args.dry_run and not df.empty:
            out.parent.mkdir(exist_ok=True)
            df.to_parquet(out)
        sleep(0.3)            # tushare 200/min 限频


if __name__ == "__main__":
    main()
```

**接入映射**: 改 `concept_industry_mapping.py` 加 `load_pit_concept_mapping(date)`, 优先 PIT, fallback 当前快照。

**配额与时间**:
- Tushare 日 8000 calls, 5 年 × 240 交易日 × 250 概念 ≈ 30 万 calls → 不可一次拉完
- v2 缩小范围: 2020-01 ~ 2025-12 = 6 年, ~6000 calls → **2 天**分摊
- 跑后台, 不影响 W1v2 主路径

### 6.3 Plan B — ETF Rotation 备选方案 (条件触发)

**触发条件**:
- W1v2 **FAIL** (avg_oos_sharpe < 0.5 且 stability < 0.75)
- **或** 用户主动要求 Plan B

**前置**: `industry_etf_vs_stock_pick.py` 已经有 739 行骨架, 含 ETF 列表 + 动量评分 + 行业 ETF 回测框架, **但没有 main() 输出三件套**.

**补完步骤**:
1. 确认 `main()` 是否存在; 不存在 → 写一个最小 main, 输出 `result.json/report.md/manifest.json`
2. 跑 `uv run python3 scripts/research/industry_etf_vs_stock_pick.py`
3. 把结果和 industry rotation V1 base 放进对比表:

| 方案 | Sharpe | AR | MDD | 换手 | AUM |
|------|--------|-----|------|------|-----|
| Industry V1 (W1v2) | ? | ? | ? | 80% | ~5000万 |
| ETF rotation (Plan B) | ? | ? | ? | ~20% | ~1亿+ |

**判定**:
- ETF Sharpe > Industry + 0.5 → 推荐 ETF 为主
- ETF Sharpe ≤ Industry → 写"60% 量化行业 + 40% ETF" 混合 (Plan C)

### 6.4 07 — 最终决策报告 (`07_followup_completion_report.md`)

**结构** (强制三段式):

```markdown
# Industry Rotation Follow-Up — Completion Report

## TL;DR
[3 行: W1v2 PASS/FAIL, 最终推荐方案 (Industry / ETF / Hybrid), 实盘建议]

## §1 W1v2 结果与决策
- 8 窗口 OOS 数据表
- 判定 (PASS/CONDITIONAL/FAIL)
- param_mode 锁定参数

## §2 W4v2 结果
- L0 gate 触发频次与影响
- 三层叠加 vs baseline 对比
- 实际保留的风险层

## §3 W6v2 混合框架
- HybridStrategy 三模式回测对比
- (若有) hybrid 相对 quant_only 的 alpha 增量

## §4 R5 实跑
- 30 天 paper trading 结果
- 实测 Sharpe vs W1v2 baseline 偏差
- 实盘滑点估计

## §5 R8 PIT 进度
- 数据覆盖范围 (哪几年)
- concept rotation 是否可用

## §6 Plan B (仅当 W1v2 FAIL 触发)
- ETF vs Industry 对比
- 推荐混合比例

## §7 Final Recommendation
- GO (实盘) / GO-WITH-CONDITIONS / NO-GO (继续研究)
- 推荐仓位 (基于 W3 容量)
- 必须人工复核清单

## §8 Open Risks
- L1 止损已砍 (理由记录)
- 三策略版本稳定性 (W1v2 跑出来的稳定性)
- 实盘滑点偏差

## Appendix
- 数据源 / 时间戳 / git SHA / 涉及文件清单
```

### 6.5 优先级总览

| 顺序 | 工作 | 优先级 | 工作量 | 依赖 |
|:----:|------|:------:|:------:|------|
| 1 | W1v2 per-window grid search (§3) | **P0** | 2 天 | 无 |
| 2 | W4v2 砍 L1 + 加 L0 (§4) | **P0** | 1 天 | 08 §1 已抽 `_market_gate` |
| 3 | W6v2 HybridStrategy 类 (§5) | P1 | 3 天 | §3 后做 (否则对比无意义) |
| 4 | R5 paper trading 30 天 (§6.1) | P1 | 1 天 + 30 天等待 | §1, §2 通过 |
| 5 | R8 PIT 后台拉取 (§6.2) | P2 | 后台 1.5h × 2 天 | 与 1-4 并行 |
| 6 | Plan B ETF 对比 (§6.3) | 条件 | 1 天 | W1v2 FAIL 时触发 |
| 7 | 07 完成报告 (§6.4) | P0 | 1 天 | 1-6 全部完成 |

---

## §7 决策树

```
                  ┌─────────────────────────────┐
                  │ 跑 §3 W1v2 per-window 8 窗  │
                  │ (真正 OOS)                   │
                  └──────────────┬───────────────┘
                                 │
                ┌────────────────┼──────────────────────┐
                │                │                       │
        ┌───────▼────────┐ ┌─────▼──────┐ ┌──────────────▼────────────┐
        │ avg_oos > 0.5  │ │ 单边达标    │ │ 双边都不达                 │
        │ stability ≥ 0.75│ │             │ │ (avg_oos < 0.5 且 < 0.75) │
        └───────┬─────────┘ └─────┬──────┘ └──────────────┬────────────┘
                │                │                        │
                ▼                ▼                        ▼
        ┌───────────────┐ ┌──────────────┐     ┌──────────────────────┐
        │ W1v2 PASS     │ │ CONDITIONAL  │     │ W1v2 FAIL            │
        └───────┬───────┘ └──────┬───────┘     └──────────┬───────────┘
                │               │                          │
                ▼               ▼                          ▼
        ┌──────────────┐ ┌──────────────┐         ┌──────────────────┐
        │ §4 跑 W4v2  │ │ §4 跑 W4v2  │         │ §6.3 跑 Plan B   │
        │ (风险叠加测试)│ │ (看哪一边)    │         │ ETF 对比         │
        └──────┬───────┘ └──────┬───────┘         └─────────┬────────┘
               │                │                           │
               ▼                ▼                           ▼
        ┌──────────────┐ ┌──────────────┐         ┌──────────────────┐
        │ 写 07 GO 推荐 │ │ 写 07 COND   │         │ ETF Sharpe 更好  │
        │ 更新 YAML    │ │ 决策需用户   │         │ → 推荐 ETF 主策略 │
        │ baseline=PASS│ │ 拍板         │         │                  │
        └──────┬───────┘ └──────────────┘         │ ETF Sharpe 持平  │
               │                                  │ → 60/40 混合     │
               ▼                                  └─────────┬────────┘
        ┌──────────────┐                                    │
        │ §5 跑 W6v2  │                                    ▼
        │ HybridStrategy│                          ┌──────────────────┐
        │ 三模式对比   │                           │ 写 07 GO-WITH-    │
        └──────┬───────┘                           │ MIXED            │
               │                                   └──────────────────┘
               ▼
        ┌──────────────┐
        │ §6.1 R5 跑  │
        │ 30 天 paper │
        │ trading      │
        └──────┬───────┘
               │
               ▼
        ┌──────────────┐
        │ 实盘 GO/NO-GO│
        │ 在 07 末段   │
        └──────────────┘
```

---

## §8 时间线

```
Week 1 (Day 1-2)
  └── §3 W1v2 per-window grid search
        Day 1: 改 industry_rotation_walkforward.py 4 个补丁 + 单元测试
        Day 2: 跑 8 窗 × 48 = 384 回测 (~30 min) + 出报告

Week 1 (Day 3) — 并行
  ├── §4 W4v2: 砍 L1 + 加 L0 gate
  │     Day 3: 改 risk_drawdown / IndustryRotationV1 + 4 变种回测 (~4h)
  │
  └── §6.2 R8: 后台拉概念 PIT
        Day 3-4 后台 (并行)

Week 2 (Day 4-6)
  └── §5 W6v2 HybridStrategy 类
        Day 4: 类实现 + 5 单元测试
        Day 5: quant_only 回归 (与 baseline 偏差 < 5%)
        Day 6: hybrid 示意回测 + 输出三件套

Week 3 (Day 7-8) — 与 §6 平行
  └── §6.1 R5 paper trading 30 天实跑
        Day 7: 改 monitor 加 --start/--end (Day 0)
        Day 7-37: 跑 30 天 (等待真实时间)
        注: 这段可与 Plan B 并行, 因 R5 跑完才进 07

Week 4 (Day 9-10)
  └── §6.4 07 完成报告
        Day 9: 汇总 W1v2/W4v2/W6v2/R5 + Plan B 数据
        Day 10: 用户 review + GO/NO-GO 拍板

备选 (若 W1v2 FAIL 触发)
  Day 9': §6.3 Plan B ETF 对比 (~1 天)
  Day 10': 写 07 (ETF 或混合方案)
```

**关键里程碑**:
- **Day 2 末**: W1v2 8 窗口数字出来 → 立即判定 PASS/CONDITIONAL/FAIL
- **Day 3 末**: W4v2 风险叠加方案确认
- **Day 6 末**: HybridStrategy 可跑端到端
- **Day 10 末** (+ 30 天 paper) : 07 报告出, GO/NO-GO 拍板

---

## §9 风险与红线

### 9.1 硬红线 (升级用户, 不擅自动)

| 操作 | 后果 | 红线等级 |
|------|------|:--------:|
| 改 `config/strategies/industry_rotation_v1.yaml` 的 `strategy.*` 字段 (params 段) | 破坏 FROZEN 契约, 触发回归测试全红 | ✗✗✗ |
| 改 `core/config.py` 路径常量 | 影响 14 个消费者 | ✗✗✗ |
| `git push --force` | 破坏协作 | ✗✗✗ |
| `git reset --hard` | 丢 WIP | ✗✗ |
| `rm -rf data_cache/` | 事实来源 | ✗✗✗ |
| 动用户未提交的 WIP 文件 | 用户工作丢失 | ✗✗ |
| 删任何 `data_cache/market_data/` 下的文件 | 数据回填需要重新拉 | ✗ |

### 9.2 灰区 (做完即报, 不预批)

| 操作 | 范围 |
|------|------|
| 改 `01_industry_rotation_v2.py` | 研究脚本, 兼容性 self-check |
| 新建 `analysis_v2/strategies/_market_gate.py` (08 已抽, 不重新做) | 已是灰区 |
| 新建 `analysis_v2/strategies/hybrid_rotation.py` (§5) | 纯新增 |
| 新建 `scripts/data/backfill_concept_pit.py` (§6.2) | 纯新增 |
| 新建 `tests/strategies/test_hybrid_strategy.py` | 测试 |

### 9.3 自检流程

每改一处 + 每跑完一个工作流, 必须:
1. `git status --short` 跑前跑后对比
2. `ruff check . && ruff format . --check`
3. `mypy analysis_v2/` 增量 (新文件必须通过)
4. `uv run pytest tests/strategies/test_industry_rotation_oos_baseline.py --no-cov -q` (签 baseline 不能回归)

### 9.4 方案本身的方法论风险

| 风险 | 缓解 |
|------|------|
| per-window grid search 总耗时超 30 min | 先跑 3 窗口小样本看分布, 估算全量 |
| L0 gate 在 2024-2026 部分时间不触发 (vol/spike 没到) | 实测触发频次 < 5%, 提示阈值需重检 |
| HybridStrategy 实测发现 human_only 没收益 | 写进 07 报告"人机接口需重设计", 不当 bug 处理 |
| 三策略收敛试验跑完发现 H/N/O 仍不分胜负 | 升级到月度再平衡 + 加更多参数维度 |
| 实盘 (R5) 30 天结果与 W1v2 baseline 偏差 > 1σ | 视为正常样本噪声, 延长到 60 天 |

---

## §10 成功标准

### 10.1 P0 必达 (任何不达即升级用户)

| 里程碑 | 标准 |
|--------|------|
| W1v2 完成 | 8 窗口 per-window grid search 跑通 + 自检清单通过 |
| W1v2 通过 | `avg_oos_sharpe > 0.5` **且** `stability >= 0.75` |
| W4v2 完成 | 全开 (L0+L2+L3) vs baseline 不退化 > 30% |
| 07 报告完成 | 三件套齐 + GO/NO-GO 推荐有数据支撑 |

### 10.2 P1 应达 (尽力)

| 里程碑 | 标准 |
|--------|------|
| W6v2 完成 | HybridStrategy 三模式回测对比表 + 至少 5 单元测试 |
| R5 完成 | 30 天 paper Sharpe vs W1v2 baseline 偏差 < 1σ |
| R8 进度 | 概念 PIT 覆盖 2020-2024 (4 年) |

### 10.3 终态判定

**GO (小仓位实盘)**:
- W1v2 PASS
- W4v2 通过
- HybridStrategy 至少 hybrid 模式有可用代码路径
- 07 报告把"小仓位/可监控/可降级"作为前提

**GO-WITH-CONDITIONS**:
- W1v2 CONDITIONAL
- 单一短板具体写明, 加 regime filter / 加人工复核层

**NO-GO**:
- W1v2 FAIL
- 触 Plan B ETF, 不直接进 industry rotation V1 实盘
- 07 写明"为何不直接 industry" + "Plan B 结果"

### 10.4 不允许的"成功"

明确以下不能算成功:
- W1v2 平均 Sharpe 看起来不错, 但窗口分布一半负一半正 (稳定性是 P0)
- L0 gate 没触发就认为"安全" (只是当前数据没触发, 不代表未来)
- HybridStrategy 类跑通 quant_only 但 hybrid/human_only 没测
- 07 报告写了 GO 但没列红线清单

---

## §11 跨参考

### 11.1 上游文档 (本方案的依据)

| 文档 | 用途 |
|------|------|
| `00_research_plan.md` | 研究方法论 |
| `04_final_report.md` | Phase 1-4 完整结论 |
| `05_followup_technical_plan.md` | 原 6 工作流方案 |
| `06_implementation_plan.md` | 实现阶段方案 |
| `08_followup_technical_plan.md` | v2 上一步 (W1a gate 版) |
| `09_followup_technical_plan_v2.md` | **本文件** |

### 11.2 关键代码锚点

| 路径 | 说明 |
|------|------|
| `config/strategies/industry_rotation_v1.yaml` | FROZEN 配置 (§3.7 字段更新模板) |
| `analysis_v2/strategies/industry_rotation.py` | `IndustryRotationV1._check_market_gate` (委派) |
| `analysis_v2/strategies/_market_gate.py` | regime gate 抽出 (08 §1) |
| `analysis_v2/strategies/hybrid_rotation.py` | **§5 新建** |
| `analysis_v2/api/industry_signal.py` | `IndustrySignal` dataclass |
| `analysis_v2/api/human_picks.py` | `HumanPick` dataclass |
| `analysis_v2/backtesting/risk_drawdown.py` | L1/L2/L3 实现 (改 L1 注释 / 不删代码) |
| `analysis_v2/backtesting/market_impact.py` | Almgren-Chriss |
| `analysis_v2/backtesting/walk_forward.py` | `PurgedWalkForwardConfig` |

### 11.3 关键脚本路径

| 路径 | 角色 |
|------|------|
| `scripts/research/industry_rotation_walkforward.py` | **§3 W1v2 主改对象** |
| `scripts/research/industry_risk_overlay_test.py` | **§4 W4v2 主改对象** |
| `scripts/research/industry_cost_stress_test.py` | W3 已完成, 不再优化 |
| `scripts/research/industry_etf_vs_stock_pick.py` | §6.3 Plan B |
| `scripts/research/concept_rotation_test.py` | 06 已 scaffold, 不在本方案重点 |
| `scripts/monitor/industry_rotation_monitor.py` | §6.1 R5 |
| `scripts/data/backfill_concept_pit.py` | **§6.2 R8 新建** |
| `scripts/_shared_backtest.py` | `position_turnover` 复用 |

### 11.4 关键测试路径

| 路径 | 状态 |
|------|------|
| `tests/strategies/test_industry_rotation_oos_baseline.py` | OOS baseline 锁值 (W1v2 后数字更新) |
| `tests/strategies/test_market_gate.py` | 08 已加, 3 用例 |
| `tests/strategies/test_hybrid_strategy.py` | **§5.6 新建, 6 用例** |
| `tests/data/test_concept_pit_loader.py` | §6.2 应新建, 3 用例 |
| `tests/monitor/test_monitor_output_invariants.py` | §6.1 应新建, 2 用例 |
| `tests/scripts/test_position_turnover.py` | 不动 |
| `tests/api/test_hybrid_framework.py` | 已有, 不动 |

### 11.5 任务模板调用入口

在 `AGENTS.md` 任务模式表里, 本方案适用:
- 用户说"实盘吗" → 走 §7 决策树读 07 报告
- 用户说"回测 + 评估" → 走 `docs/tasks/backtest.md`, 但参数从 09 §3.3 拿
- 用户说"对比 ETF" → 走 §6.3 Plan B
- 用户报错 → 走 `docs/tasks/error_recovery.md`

---

## §12 元数据

| 项 | 值 |
|----|----|
| 文件 | `docs/research/industry_rotation_research/09_followup_technical_plan_v2.md` |
| 创建日期 | 2026-07-14 |
| 创建者 | 后接 W1a 已落地的 v2 阶段 (基于 08 + 用户 review) |
| 适用范围 | Industry Rotation V1 + Plan B ETF (条件) |
| 下游必读 | `07_followup_completion_report.md` (待写, §6.4) |
| 上游必读 | 04/05/06/08 |

---

*本方案建立在 W1a 已落地、`_market_gate` 已抽出、`IndustryRotationV1` 已 frozen、`backtesting/risk_drawdown` 三层已实现、`backtesting/walk_forward` PurgedWalkForward 已就绪、`api/industry_signal` + `api/human_picks` 接口已存在的前提上。W1a 之前的工作不在本文讨论范围。*
