# I4：P4 调研补做提前到 M0a，M5 承诺推迟

> 改进对象：v1 主方案 §「P4 → legacy 19 与 ETF 轮动族补做」与 §「里程碑 → M5」。
> 状态：草案，2026-07-14 基线。
> 影响阶段：**M0a（doc gate，从 milestone 表外移，v2 命名）** / M5 重排。

## 问题陈述

v1 §附「未覆盖调研的后补计划」明确说"ETF 轮动族 7 个策略 + legacy 19 个策略的 2 个子 agent 被取消，P4.0 阶段必须补做"。

但里程碑表 M5 行**仍然给了硬承诺**：

```
M5 (P4) | legacy 19 + ETF 7 调研与壳化 | 8 commit | ~1500 | 整体壳化率 75%+
```

在调研未补、未知 legacy 19 实际形态时，M5 commit 数 8、删行数 1500 都是**凭空拍脑袋**。一旦调研显示 legacy 多数是"多段筛选 + 路径依赖"型（`strat_10_three_round_screen` / `strat_12_breadth_gated_position` 标题已经暗示），壳化率远达不到 75%；M5 milestone 会成为截止日期陷阱。

实测 legacy 19 标题：

```
strat_03_rsrs_timing.py        ← RSRS 阻力位，必留代码
strat_04_fscore_rsrs.py        ← F score + RSRS 复合，可能半壳
strat_10_three_round_screen.py ← 三段筛选，可能必留代码
strat_11_pb_value_dual_stop.py ← 双止损，路径依赖，壳化困难
strat_12_breadth_gated_position.py ← breadth 路径依赖，壳化困难
strat_16_freeze_stop.py        ← 冻结止损，路径依赖
strat_19_quality_defense.py    ← quality 防御，可能半壳
```

> 7/19 标题已暗示路径依赖，"预期 8-10 个壳化"上限可能差。

## 设计目标

> **v2 修订（gate 性质）**：
> v1 草稿说"调研提前到 P0 之前"——但 P0-c1 落地后字段集才冻结，
> 调研若在 P0 之前做不知道字段集是什么 → 调研输出对 P0 没约束力。
> v2 改为：
> - **M0a 不在 P0 之前**，在 **P0-c1 之后** 启动（依赖 P0-c1 锁定的 8 字段集）
> - M0a 输出对 P1-P3 字段集有约束力（不能再加 P0 字段，但可加 P1-P3 字段）
> - P0 字段冻结门（见 overview P0 commit 分配表）= M0-c2 + P0-c1 合并时锁定
>
> 原文"M5 行数预算从主表移除"+"调研输出影响 P0 字段集"两条**保留**（M5 不硬承诺，调研输出可触发 I7 cap 扩/不扩决策）。
- **M0a 输出必含字段缺口清单**：若 legacy 19 中有策略需要新字段（如双止损 = `stop_loss_chains: list[str]`），P1-P3 之间补一个 P-x 阶段处理。
- **P0 字段定稿前 freeze 期权**：M0-c2 + P0-c1 合并时锁定 P0 字段集，之后 P1 启动前不准改 P0 字段。

## M0a 任务清单（新增）

> **v2 修订（命名 + 失败路径）**：
> v1 草稿把 M0a 放在里程碑表里但 commit 数 = 0、删行 = 0，
> 与"里程碑 = 实质交付单位"的定义矛盾（一个空 milestone 没有意义）。
> v2 改名 **M0a（doc gate）**，从 milestone 表移到"前置门"，不参与 M 行 commit 计数。
> 触发条件：P0-c1（FScoreQuality 壳化）合并后，**P4 启动前必须 M0a 通过**。
> 通过条件：`docs/refactor/strategy_shell_p4_research.md` 存在 + 含 26 个 strategy 调研 + `test_p4_research_in_place.py` 绿。
>
> **失败路径（v2 增）**：
> v1 草稿说"调研产出超过 3 个新字段 → 走 I7 第二轮治理扩 cap"。
> 但实测 legacy 19 + ETF 7 标题已暗示 `stop_loss_chains` / `pipeline` / `two_layer_rotation` / `breadth_state` 至少 4 个新字段需求，
> 3 个 cap 几乎必然超。v2 改：
> - 软上限 3 → **5**（接近 v1 余量 4，I7 v2 上限 42）
> - 超 5 个时**拒绝壳化多余字段对应的 strategy**（这些 strategy 标 REJECTED 进 shim register），
>   **不**扩 cap。理由：扩 cap 是 v1 35→40 通胀的同款病；consolidate-before-add 才是治理
>   （见 I7 v2 "consolidate-before-add 原则"）
> - 调研报告里**显式列**"哪些 strategy 被 REJECTED" + "为什么"（不进 shim register 的 REJECTED 状态）
> - REJECTED 的 strategy **不**走壳化，保留代码；M5 commit/edit/delete 预算不含它们

### M0a-1：legacy 19 调研子 agent

每个文件产出一份调研报告，模板：

```
策略名: strat_10_three_round_screen
原文件: analysis_v2/strategies/legacy/strat_10_three_round_screen.py:163-XXX (YYY 行)
继承: BaseStrategy → generate 的实际算法描述（计算图）

[分类]
☐ 纯因子壳化   (静态 directional_weights 即可)
☐ 因子+择时阀门 (P2 universe_filter / regime_cash_gate 能壳)
☐ 因子+止损     (需要新 stop_loss_chains 字段？)
☐ 多段筛选     (需要新 pipeline 字段？)
☐ 必留代码     (路径依赖，类不删)

[P0-P3 字段是否足够]
☐ 完全够         → 标 P4-immediate
☐ 够，但需新字段  → 列出字段名 + 用法（同时进 I7 字段治理流程）
☐ 不够           → 进 P4 必留代码清单，类不删

[壳化建议]
[bash 命令] 当 P4 启动时，第一步用此 metadata 替换源文件。
```

### M0a-2：ETF 7 调研子 agent

类似模板，重点探查"硬算法残留"：

| ETF 文件 | 已知层面 | 重点调研点 |
|---|---|---|
| `etf_rotation.py` | 轮动 | 轮动算法是否可用 universe_filter + weight_compose 表达 |
| `etf_rotation_rsrs_strategy.py` | RSRS 阻力位 | RSRS 状态是否能 factor 化（RSRS 因子已存在） |
| `etf_momentum_gated.py` | 动量+gate | gate 类型是否能用 P2 字段表达 |
| `etf_kalman_rotation.py` | Kalman 状态 | 是否需要新增 `state_provider: str` 字段 |
| `etf_alpha_two_layer.py` | 两层轮动 | 是否需要新增 `layered_rotation: dict[str, dict]` 字段 |
| `industry_rotation.py` | 行业轮动 | 是否能复用 `industry_provider` |
| `hybrid_rotation.py` | human picks | human picks 不可壳化，但 metadata 包装可行？ |

### M0a-3：调研报告汇总

输出 `docs/refactor/strategy_shell_p4_research.md`，含：

- 19 + 7 = 26 个策略每个的调研结论（按上面模板）。
- 新字段清单（如有），与 I7 字段治理用同模板：
  ```
  候选字段: stop_loss_chains: list[Dict[str, Any]]
  必要性: legacy 19 中 4 个策略（strat_11、strat_16 等）和 strat_03 双止损用法都需要
  ROI: 壳化 ~5 个策略
  风险: 与现有 stop_loss_config 语义重叠
  ```
- 修订里程碑 M5：调研完成后 M5 行（commit 数、删行数、壳化率）填回主方案。

### M0a-4：新字段 PRD（如有）

调研产出的新字段若被 I7 通过，立 PRD 进 P-x 阶段：

```
docs/refactor/strategy_shell_p4_extension.md
├── §1 字段名 / 类型 / 取值集
├── §2 _runtime/ 新增模块组织
├── §3 候选策略 + 壳化路径
├── §4 等价性审计 baseline（与 I1 联动）
└── §5 验收
```

## 主方案 milestone 重排

v1：

| M | 内容 | commit | 删行 |
|---|---|---|---|
| M0 | 阶段 0 守门 | 1 | 0 |
| M1 (P0) | 5 字段 + 5 策略壳化 | 6 | ~400 |
| M2 (P1) | regime 4 字段 + S2/S4 壳化 | 4 | ~200 |
| M3 (P2) | universe 5 字段 + 11/26 production 壳化 | 5 | ~600 |
| M4 (P3) | conditional/event 4 字段 + S1/SecondBoard/Combined 壳化 | 5 | ~500 |
| M5 (P4) | legacy 19 + ETF 7 调研与壳化 | 8 | ~1500 |

v2（本方案，**M0a 不在 milestone 表里**——见上节命名修订）：

| M | 内容 | commit | 删行 |
|---|---|---|---|
| M0 | 阶段 0 守门 + I6 shim register 双向对账机制 | 2 | 0 |
| M1 (P0) | 5 字段 + FScoreQuality 模板 + 5 策略壳化 | 7 | ~400 |
| M2 (P1) | regime 4 字段 + S2/S4/S3 壳化 | 4 | ~200 |
| M3 (P2) | universe 5 字段 + 11/26 production 壳化 | 5 | ~600 |
| M4 (P3) | conditional/event 4 字段 + S1/SecondBoard/Combined 壳化（I3 lazy dispatch） | 6 | ~500 |
| M4.5 (新字段补缺) | 仅当 M0a 调研产出新字段时启用 | TBD | TBD |
| M5 (P4 实施) | legacy 19 + ETF 7 壳化（行数预算由 M0a 报告产出） | TBD | TBD |

> **v2 关键变化**：
> 1. **M5 不再硬承诺**；M0a 不写代码、不删行（不在 M 表里），但**必须产出 P4 commit/edit/delete 行预算 + 调研结论 markdown**，否则 P4 不准启动。
> 2. M1 commit 数从 6 提到 7：M0-c1 / M0-c2 拆出来后，P0-c1 同时落 I1+I2+I5+I7（"最小可跑"），所以 P0-c1 比 v1 草稿重。
> 3. 调研发现超过 5 个新字段 → **拒绝壳化多余 strategy**（REJECTED 进 shim register），不扩 cap。

## CI 守门

新增 `tests/strategies/test_p4_research_in_place.py`：

```python
def test_p4_research_file_exists():
    p = Path("docs/refactor/strategy_shell_p4_research.md")
    assert p.exists() and p.stat().st_size > 5000, (
        "P4 调研文件未生成或过短 — 在 P4 实施前必须完成 M0a-3（调研报告汇总）"
    )

def test_p4_research_covers_all_legacy():
    research = (Path("docs/refactor/strategy_shell_p4_research.md")
                .read_text(encoding="utf-8"))
    legacy_files = sorted(Path("analysis_v2/strategies/legacy").glob("strat_*.py"))
    for f in legacy_files:
        assert f.stem in research, f"{f.name} 未在 P4 调研文件中覆盖"

def test_p4_research_covers_all_etf():
    ...  # 同上 for etf_* files
```

> **v2 修订（CI 时机）**：
> v1 草稿说"CI 在 P0-P3 commit 时跑（守门只挡 P4 启动）"——但 P0-P3 commit 触发守门时
> 调研报告**还不存在**（M0a 在 P0-c1 之后才启动），所以守门永远 fail。
> v2 改为：
> - M0-c1 落 P4 调研文件的**空骨架**（仅含 26 个 strategy 名字占位 + "TODO: 调研"）
> - M0a 在 P0-c1 之后启动调研，PR 形式提交（可能跨多天）
> - M0a PR 合并后 `test_p4_research_in_place.py` 守门 P4 启动
> - P0-c1 之前不跑这个守门（因为调研文件还是骨架）

## 取舍记录

- **不取消 P4 调研的"先调研后实施"原则**：v1 已经在附附中说，本方案只是把它前移。
- **不接受 P4 启动时一次性调研**：P0 字段定稿后再做调研，字段缺口被锁，无法低成本补回。
- **M0a 不在 M 表里**：调研无代码，只产出 markdown；如需提交调研报告，算 1 个 docs commit，不计 P0-P5 main line。

## 阶段验收

- **M0a 完成**：调研报告 + 新字段 PRD（如有）+ M5 行预算回填主方案。
- **M0a 失败时的回退**（v2 修订）：
  - 调研产出 ≤ 5 个新字段 → I7 治理扩 cap 到 42 → 进入 P4 实施
  - 调研产出 > 5 个新字段 → **拒绝壳化多余字段对应的 strategy**（标 REJECTED 进 shim register），
    不扩 cap。理由：扩 cap 是 v1 35→40 通胀同款病；consolidate-before-add 才是治理
    （见 I7 v2 "consolidate-before-add 原则"）
  - 调研产出 0 个新字段 → 19 + 7 = 26 全部可壳化，M5 预算 = 调研报告
