# Industry Rotation Research — Follow-Up Technical Plan

> 范围: `06_implementation_plan.md` 的 W1/W3/W4/W5/W6/R5/R8
> 起点: W1~W4/W6 已落地,R5/R8/W5/Plan B 未跑实数据
> 目标: 把 6 个工作流推进到能拍板是否实盘的状态

---

## 0. 现状核对

| 项 | 状态 | 文件 | 备注 |
|---|---|---|---|
| W1 walk-forward | done | industry_rotation_walkforward.py (509行) | 8窗, avg_oos=0.725, stability=62.5% |
| W2 strategy lock | done | industry_rotation_v1.yaml + industry_rotation.py | YAML 标 FROZEN |
| W3 cost stress | done | industry_cost_stress_test.py (456行) | AUM 10K-1亿 Sh 温和衰减 |
| W4 risk overlay | done | industry_risk_overlay_test.py (487行) | L1止损伤害策略 (Sh 0.674->0.539) |
| W6 hybrid framework | done | api/industry_signal.py + human_picks.py + tests | API 完整 |
| R5 monitor | scaffold | industry_rotation_monitor.py (612行) | 未跑过真实30天 |
| R8 PIT mapping | scaffold | concept_industry_mapping.py (118行) | 只有映射函数 |
| Plan B ETF | scaffold | industry_etf_vs_stock_pick.py (739行) | 未跑对比报告 |
| W5+W4 联用 | not_started | - | concept baseline Sh+0.46, MDD-60.4% |
| 07_followup_completion_report.md | not_started | - | 决策汇总未写 |

### 0.1 架构耦合点

walkforward 用的是 `01_industry_rotation_v2.py` 的 `backtest_strategy()`,不是 `IndustryRotationV1.generate()`。

```python
# scripts/research/industry_rotation_walkforward.py:61
backtest_strategy = _v2_mod.backtest_strategy
# line 138: grid_search_in_window 调用
# line 230: test window 调用
```

后果: `IndustryRotationV1._check_market_gate()` 已实现但**未被 walkforward 触及**。
要把 regime gate 接入 W1, 需要在 v2 的 `backtest_strategy()` 上加 kwarg (详见 §1)。

---

## 1. 架构决策: 抽 `_check_market_gate()` 为共享原语

**问题**: 静态方法硬编码在策略类里, v2 复制会漂移。

**方案**: 抽到 `analysis_v2/strategies/_market_gate.py` (新文件, ~80行),
让 `IndustryRotationV1._check_market_gate` 和 v2 `backtest_strategy` 都委派给它。

签名保持不变, 参数: `breadth_threshold=0.25`, `vol_spike_multiple=2.5`,
`breadth_window=5`, `vol_window=60`。

`IndustryRotationV1._check_market_gate` 改成 `return check_market_gate(...)`,
body 委托, `test_industry_rotation_oos_baseline.py` 不动。

**为什么动 `01_industry_rotation_v2.py`**: 它在 `docs/research/` (研究代码),
冻结性低于 `analysis_v2/`, 且 gate 接入只新增一个 `if` 分支 (5 行)。

---

## 2. 工作流详细方案

### 2.1 W1a — Regime Gate 启用 + 重跑 (最高优先级)

**目标**: 把 `use_market_gate=True` 接入 v2 `backtest_strategy()`, 重跑 walkforward,
看 `avg_oos_sharpe > 0.5` AND `stability > 70%` 是否能达成。

**判定阈值**:
- 通过: `avg_oos_sharpe > 0.5` 且 `stability >= 70%` (5/8 窗口 Sh > 0)
- Conditional: 单边达标
- 失败: 两边都未达 → 触发 Plan B (ETF)

#### 实现步骤

1. **抽 `_check_market_gate()`**
   - 新建 `analysis_v2/strategies/_market_gate.py`
   - 复制现有 staticmethod 逻辑 (不重写)
   - 加 `tests/strategies/test_market_gate.py`: 3 用例 (panic, normal, insufficient data)

2. **`IndustryRotationV1._check_market_gate` 改为委派**
   - 保留方法签名 + 默认参数
   - body 改为 `return check_market_gate(...)`
   - 跑 `test_industry_rotation_oos_baseline.py` 确认不动

3. **给 `01_industry_rotation_v2.py` 的 `backtest_strategy()` 加 kwarg**
   ```python
   def backtest_strategy(
       ...,  # 现有参数
       use_market_gate: bool = False,
       gate_breadth_threshold: float = 0.25,
       gate_vol_spike_multiple: float = 2.5,
   ) -> dict:
   ```

   在 `is_rebal` 分支顶部插入:
   ```python
   if use_market_gate:
       date_pos = close_stock.index.get_loc(dt)
       is_safe, _ = check_market_gate(
           close_stock, int(date_pos),
           breadth_threshold=gate_breadth_threshold,
           vol_spike_multiple=gate_vol_spike_multiple,
       )
       if not is_safe:
           daily_ret[dt] = np.nan
           pos = set()  # 平仓
           continue
   ```
   加 import: `from analysis_v2.strategies._market_gate import check_market_gate`

4. **walkforward 加 CLI flag**
   ```python
   parser = argparse.ArgumentParser()
   parser.add_argument("--use-market-gate", action="store_true")
   args = parser.parse_args()
   ```
   `grid_search_in_window` 加参数 `use_market_gate: bool = False`,
   在 `backtest_strategy(...)` 调用里透传。`run_walkforward` 同样加透传。

5. **跑命令**
   ```bash
   # 单元测试先过
   uv run pytest tests/strategies/test_market_gate.py \
     tests/strategies/test_industry_rotation_oos_baseline.py --no-cov -q

   # 主跑 (~80 min)
   nohup uv run python3 scripts/research/industry_rotation_walkforward.py \
     --use-market-gate > /tmp/walkforward_gate.log 2>&1 &
   ```

6. **决策**
   - 通过: 改 `IndustryRotationV1` 把 `use_market_gate=True` 设为默认, 更新 YAML 注释 (不动 params)
   - 失败: 跳 §2.3 (Plan B ETF)

#### 风险
- `01_industry_rotation_v2.py` 在 `docs/research/`, 先确认它没别人在改:
  `git log --oneline -- docs/research/industry_rotation_research/01_industry_rotation_v2.py | head -5`

### 2.2 W5 + W4 — Concept Rotation 跑 Risk Overlay

**目标**: 看 W4 风险叠加能否把 concept rotation 的 MDD 从 -60.4% 压到 -40% 以内。

**前置**: W4 已实现 3 个 risk layers
(`apply_drawdown_stop`, `apply_volatility_target`, `apply_sector_cap`),
但只在 industry rotation 上测过。W5 concept rotation 的
`backtest_concept_rotation()` (line 271) 没接入。

#### 实现步骤

1. **改造 `backtest_concept_rotation()`**
   - 在 rebal day 选完股票后, 调用 `risk_drawdown.risk_overlay()`
     传入 `current_weights`, `prev_weights`, `close_panel`
   - 三层都开 (L1+L2+L3), 对比 baseline

2. **复用 `position_turnover()` helper**
   - `_shared_backtest.py` 已有, 不重写

3. **跑命令**
   ```bash
   uv run python3 scripts/research/concept_rotation_test.py --enable-risk-overlay
   ```

4. **输出**
   - `data_cache/temp/research/concept_risk_overlay_<run_id>/`
   - `result.json`: `{baseline: {sharpe, ar, mdd}, with_overlay: {...}, layer_effects: {...}}`
   - `report.md`: 哪些 layer 触发, 触发频次, MDD 变化

#### 决策标准
- MDD 改善 >= 10 个百分点且 Sharpe 不退化 → risk overlay 默认开
- Sharpe 退化 > 0.1 → 不开 overlay (跟 industry 同样的结论)
- L1 止损依然伤害 → 在 `07_followup_completion_report.md` 写明「止损阈值需要重检」

### 2.3 Plan B — ETF Rotation 备选方案 (条件触发)

**触发条件**: W1a 失败 (regime gate 救不回来) **或** 用户主动要求 Plan B。

**前置**: `scripts/research/industry_etf_vs_stock_pick.py` 已存在 (739行),
有完整 ETF 列表 + momentum 评分 + 行业 ETF 回测框架。但**没有产出对比报告**。

#### 实现步骤

1. **检查 ETF 脚本是否完整**
   ```bash
   grep -n "result.json\|report.md\|main" scripts/research/industry_etf_vs_stock_pick.py
   ```
   如果 `main()` 已经能输出三件套 → 直接跑

2. **跑命令**
   ```bash
   uv run python3 scripts/research/industry_etf_vs_stock_pick.py
   ```

3. **产出对比报告**
   把 ETF rotation 结果和 industry rotation (N_eps_dmi) 放进同一张表:

   | 方案 | Sharpe | AR | MDD | 换手 | AUM 可承载 |
   |---|---|---|---|---|---|
   | Industry rotation V1 | 0.674 | +10.59% | -28.34% | 80% | ~5000万 |
   | ETF rotation (TBD) | ? | ? | ? | ~20% | ~1亿+ |

4. **写入完成报告**
   - ETF Sharpe > industry + 1.0 且 MDD < -25% → 推荐 ETF 为主策略
   - 否则 → 写「行业 + ETF 混合 (60/40 或 70/30)」作为 Plan C

### 2.4 R8 — Concept PIT 数据基础建设

**目标**: 拿到 5+ 年的日频 concept_member 历史快照,
落到 `data_cache/market_data/meta/concept_pit/`。

**现状**: 只有映射函数 (基于当前快照)。

#### 数据源候选

| 来源 | 接口 | 时间范围 | 限频 | 优先级 |
|---|---|---|---|---|
| Tushare | `pro.concept_detail(trade_date='YYYYMMDD')` | 2018+ | 200/min | 首选 |
| Tushare | `pro.concept()` 拿概念列表 | 全量 | 一次性 | 必需 |
| AKShare | `ak.stock_board_concept_hist_em(...)` | 2020+ | 高频 | 备选 |

#### 实现步骤

1. **新建 `scripts/data/backfill_concept_pit.py`**
   ```python
   #!/usr/bin/env python3
   """R8: 历史概念成分股快照补全。

   每日拉一次 concept_detail, 落到 data_cache/market_data/meta/concept_pit/
   """
   ```
   - 入参: `--start 2018-01-01 --end <today> --workers 4`
   - 断点续传: 检查 `concept_pit/date=<dt>/data.parquet` 是否存在
   - 限频: tushare 200/min → sleep 0.3s

2. **存储格式** (hive 分区)
   ```
   data_cache/market_data/meta/concept_pit/
   └── date=2020-01-02/
       └── data.parquet  # columns: [concept_code, concept_name, symbol, name]
   ```

3. **接入映射**
   - 在 `concept_industry_mapping.py` 加 `load_pit_concept_mapping(date: str)` 函数
   - 优先 PIT, 没有才 fallback 当前快照

4. **验证**
   - 写 `tests/data/test_concept_pit_loader.py`: 3 用例 (PIT 命中, fallback, 缺失报错)

5. **跑命令**
   ```bash
   # 先单日验证
   uv run python3 scripts/data/backfill_concept_pit.py \
     --start 2024-01-02 --end 2024-01-02 --dry-run
   # 全量 (断点续传, ~1.5h)
   uv run python3 scripts/data/backfill_concept_pit.py \
     --start 2018-01-01 --end 2026-07-13
   ```

#### 风险
- **Tushare 配额**: 日 8000 calls,
  5年 × 240交易日 × 250概念 ≈ 30万 calls → **不可能一次拉完**。
  需要每月只补 ±5 年范围 (2020-2025), 约 6 万 calls → 分 8 天跑
- 数据合规: `git status` 检查 `data_cache/` 是否在 `.gitignore`

---

### 2.5 R5 — Paper Trading 实跑

**目标**: 用最新 30 个交易日跑出 `nav_history.csv` + `signal_*.csv`,
存到 `data_cache/temp/monitor/industry_rotation_<run_id>/`。

**前置**: monitor 脚本完整, 但 `run_batch()` (line 422) 没接真实日期范围参数。

#### 实现步骤

1. **CLI 参数检查**
   ```bash
   grep -n "argparse\|args\." scripts/monitor/industry_rotation_monitor.py
   ```
   如果没有 → 加 `argparse`: `--start <date> --end <date> --aum 1000000`

2. **确定回看窗口**
   - 30 个交易日 ≈ 2026-06-01 → 2026-07-13
   - 但 monitor 需要 ≥60 天 warm-up 计算 factor → start 设为 2026-04-01

3. **跑命令**
   ```bash
   uv run python3 scripts/monitor/industry_rotation_monitor.py \
     --start 2026-04-01 --end 2026-07-13 --aum 1000000
   ```

4. **产出校验**
   - `nav_history.csv` 行数 = 实际交易日数
   - `signal_*.csv` 每行一个调仓日
   - `report.md` 应有: 累计收益, 最大回撤, 调仓次数, gate 触发次数

5. **测试不变量**
   - NAV 不能为负数
   - 调仓频率应匹配 rebal_days (10) → 30 天约 3 次调仓
   - 写 `tests/monitor/test_monitor_output_invariants.py` (可选)

### 2.6 07 — 最终决策报告

**目标**: `docs/research/industry_rotation_research/07_followup_completion_report.md`,
汇总所有工作流结论 + 实盘 GO/NO-GO 决策。

#### 结构

```markdown
# Industry Rotation — Follow-Up Completion Report

## TL;DR
[3 行: W1a 通过/失败, 最终推荐方案, 实盘建议]

## 1. W1a: Regime Gate 验证
- 8 窗口 OOS 结果
- 决策: 通过/Conditional/失败
- 改动: YAML 注释 + IndustryRotationV1 default

## 2. W5 + W4: Concept Risk Overlay
- MDD 改善幅度
- 决策: overlay 默认开/关

## 3. Plan B: ETF Rotation (若触发)
- 对比表
- 决策: 作为主/备/混合

## 4. R8: PIT 快照
- 数据量, 年份覆盖
- 下游影响 (concept rotation 可用性)

## 5. R5: Paper Trading 30 天
- 实测 Sharpe / MDD vs backtest 对比
- 滑点估计

## 6. Final Recommendation
- GO/NO-GO/GO-WITH-CONDITIONS
- 推荐仓位 (基于 W3 容量测算)
- 必须人工复核的事项

## 7. Open Risks
- L1 止损无效 (待重检)
- 三策略版本不一致 (待收敛)
- 实盘滑点 (待 R5 验证)

## Appendix
- 数据源 / 时间戳 / git SHA
```

---

## 3. 实施顺序与依赖

```
                    ┌─────────────┐
                    │  §1 抽 _market_gate │
                    └────────┬────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        ┌─────────┐    ┌─────────┐    ┌─────────┐
        │ 单元测试  │    │ v2 接入  │    │ wf 接入  │
        │ test_market_gate │ use_market_gate │ --use-market-gate flag │
        └─────────┘    └────────────┘    └────┬────┘
                                            │
                                  ┌─────────┴─────────┐
                                  ▼                   ▼
                            ┌──────────┐        ┌──────────┐
                            │ W1a 跑     │        │ Plan B 准备│
                            │ ~80 min   │        │ ETF 脚本  │
                            └─────┬─────┘        └────┬─────┘
                                  │ 通过              │ 失败时触发
                                  ▼                   ▼
                            ┌──────────┐        ┌──────────┐
                            │ W5+W4     │        │ ETF 对比报告│
                            │ ~20 min  │        │ ~30 min   │
                            └─────┬─────┘        └────┬─────┘
                                  │                   │
                                  └────────┬──────────┘
                                           ▼
                                    ┌──────────┐
                                    │ R8 PIT    │  (并行, 可后台)
                                    │ ~1.5h    │
                                    └─────┬─────┘
                                          │
                                          ▼
                                    ┌──────────┐
                                    │ R5 跑 30 天│
                                    │ ~5 min   │
                                    └─────┬─────┘
                                          │
                                          ▼
                                    ┌──────────┐
                                    │ 07 报告   │
                                    └──────────┘
```

**总耗时估算**: ~3-4h 主路径 + 1.5h PIT (可后台)

---

## 4. 测试矩阵

| 测试 | 当前 | 改后预期 | 文件 |
|---|---|---|---|
| `test_position_turnover.py` | 6 passed | 6 passed | 不动 |
| `test_industry_rotation_oos_baseline.py` | passed | passed (签名兼容) | 不动 |
| `test_hybrid_framework.py` | passed | passed | 不动 |
| `test_industry_rotation_monitor.py` | passed | passed | 不动 |
| `test_market_gate.py` | - | 3 passed | 新增 |
| `test_concept_pit_loader.py` | - | 3 passed | 新增 |
| `test_monitor_output_invariants.py` | - | 2 passed | 可选 |

跑全量:
```bash
uv run pytest tests/strategies/test_market_gate.py \
  tests/strategies/test_industry_rotation_oos_baseline.py \
  tests/api/test_hybrid_framework.py \
  tests/monitor/test_industry_rotation_monitor.py \
  tests/scripts/test_position_turnover.py \
  tests/data/test_concept_pit_loader.py \
  --no-cov -q
```
预期: 21+ passed.

---

## 5. 风险与红线

### 红线 (升级用户, 不擅自动)
- 改 `config/strategies/industry_rotation_v1.yaml` 的 `walk_forward_baseline` 字段 (frozen)
- 改 `core/config.py` 路径常量
- `git push --force` / `git reset --hard`
- 删 `data_cache/` 任何东西
- 动用户未提交的 192 个文件 (ml 平台重构)

### 灰区 (做完即报)
- 改 `docs/research/industry_rotation_research/01_industry_rotation_v2.py`
  (研究脚本, gate 接入只新增 if 分支)
- 新建 `scripts/data/backfill_concept_pit.py`
- 新建 `analysis_v2/strategies/_market_gate.py`

### 自检
- `git status --short` 跑前跑后对比, 只应有新增文件 + §1/§2/§2.1 改动
- 所有 commit 不动用户 WIP 文件

---

## 6. 决策树

```
W1a 通过 (avg_oos_sharpe > 0.5 AND stability >= 70%)
  └─→ 推荐主策略 industry rotation V1 + regime gate ON
      └─→ R8 PIT 可选 (用于 H2 增强)
      └─→ R5 实跑验证滑点
      └─→ 07 报告写 GO

W1a Conditional (单边达标)
  └─→ 把 gate OFF 与 ON 的差异写进报告
      └─→ 倾向 GO-WITH-CONDITIONS
          └─→ R5 必须跑, 看实盘是否支持 gate ON

W1a 失败
  └─→ 触发 Plan B (ETF rotation)
      ├─→ ETF Sharpe > industry → 推荐 ETF
      └─→ ETF Sharpe ≤ industry → 推荐混合 (60% ETF + 40% industry)
          └─→ 07 报告写 GO-WITH-MIXED

W5+W4 让 concept MDD < -40% 且 Sharpe 不退化
  └─→ 把 concept rotation 列为"二线策略"备选

R8 PIT 完成
  └─→ 在 07 报告里更新 H2 可行性结论
```

---

## 7. 关键文件路径速查

```
分析 / 决策
├── docs/research/industry_rotation_research/
│   ├── 06_implementation_plan.md              # 原始方案
│   ├── 07_followup_completion_report.md       # 待写最终报告
│   ├── 08_followup_technical_plan.md          # 本文档
│   └── 01_industry_rotation_v2.py             # W1a 要改的研究脚本
代码
├── analysis_v2/strategies/
│   ├── industry_rotation.py                   # IndustryRotationV1 + _check_market_gate
│   └── _market_gate.py                        # 新增 (W1a)
├── analysis_v2/data/concept_industry_mapping.py  # R8 接入点
└── analysis_v2/backtesting/risk_drawdown.py   # W4 复用

脚本
├── scripts/research/industry_rotation_walkforward.py  # W1a
├── scripts/research/concept_rotation_test.py          # W5
├── scripts/research/industry_etf_vs_stock_pick.py     # Plan B
├── scripts/monitor/industry_rotation_monitor.py        # R5
└── scripts/data/backfill_concept_pit.py                # R8 新增

测试
├── tests/strategies/test_market_gate.py               # 新增
├── tests/strategies/test_industry_rotation_oos_baseline.py  # 不动
├── tests/data/test_concept_pit_loader.py              # 新增
└── tests/monitor/test_industry_rotation_monitor.py    # 不动
```

---

## 8. 当前步立即可做

按 §3 顺序, 先跑 §1 (抽 `_check_market_gate`), 预计 30 分钟:

```bash
# 1. 新建 _market_gate.py
# 2. 改 IndustryRotationV1._check_market_gate 委派
# 3. 写 test_market_gate.py
uv run pytest tests/strategies/test_market_gate.py \
  tests/strategies/test_industry_rotation_oos_baseline.py --no-cov -q

# 4. v2 backtest_strategy 加 use_market_gate kwarg
# 5. walkforward 加 --use-market-gate flag

# 6. 后台跑 walkforward (~80 min)
nohup uv run python3 scripts/research/industry_rotation_walkforward.py \
  --use-market-gate > /tmp/wf_gate.log 2>&1 &

# 7. 同时跑 §2.4 R8 PIT (并发, 不冲突)
nohup uv run python3 scripts/data/backfill_concept_pit.py \
  --start 2020-01-01 --end 2024-12-31 > /tmp/pit.log 2>&1 &
```

等 walkforward 跑完, 看 `decision` 字段再走 §6 决策树。
