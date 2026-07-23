# 全因子表 Lookahead Bias 审计与分类方案

> **状态**：DRAFT（待用户确认）
> **日期**：2026-07-23
> **触发**：`data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/full_eval_all_1405/full_eval.html` 中 1405 因子全表 IC 评估，部分因子 IC/IR 高得异常（如 `future_return_1d` IC=0.56 / IR=5.08 / LS Sharpe=15.6；`dt_strength` IR=22.08 / `dt_net_amount` IR=18.93）。需先做完整审计，而非直接剔除。
> **范围**：仅分析与归类，不修改任何代码或缓存。

---

## 0. 设计原则（重要前提）

1. **存在未来函数 ≠ 该因子无效**。`future_return_1d`、`returns` 等是 ML 用 label 列，被错误地塞进因子表参与 IC 排名是 bug；但字段本身存在是合法的。
2. **不预设判决**。本方案不直接判定"哪些因子该删"，只输出**分类标签**和**可疑度评分**，最终处置由人工 review 或后续 PRD 决定。
3. **不改代码、不改缓存**。所有分析写到一个独立的诊断 run 目录下：`data_cache/temp/audit/audit_lookahead_<ts>/`。
4. **复用现有设施**：
   - `analysis_v2.core.FactorCache` 拉面板
   - `analysis_v2.evaluation.statistics.facade.FactorEval` 算 IC
   - 不重新发明 IC 计算、不重写面板加载

---

## 1. 目标与产出

### 1.1 目标

将 1405 个因子**逐一打分类标签**和**lookahead 可疑度评分**，输出可解释的分析报告。

### 1.2 产出（5 份）

全部落到一个 run 目录：`data_cache/temp/audit/audit_lookahead_<ts>/`

| 文件 | 内容 | 用途 |
|---|---|---|
| `factor_inventory.csv` | 1405 行 × ~15 列：name / class / source_module / definition / lookahead_score / t_vs_t_ic / t_vs_t1_ic / sign_flip / n_dates / coverage / 类别名 / 备注 | 主表，人工 review 入口 |
| `factor_inventory.html` | 同 CSV，可排序、可搜索、含颜色高亮（红/橙/黄/绿） | 用户浏览 |
| `report.md` | 分析报告：分类汇总、TOP 可疑清单、关键 statistics、采样验证案例 | 决策依据 |
| `manifest.json` | run 元数据（git SHA、起止时间、参数、退出码） | 审计复现 |
| `checkpoints/*.csv` | 每 50 个因子一个 checkpoint 落盘 | 跑到一半崩了能续 |

---

## 2. 因子分类体系（6 大类，27 子类）

### 2.1 主类 `class`

| class | 含义 | 处置建议（仅分析，不在此方案执行） |
|---|---|---|
| `label` | ML 训练用标签列（如 `future_return_1d`、`returns_5d`） | 不应进因子排名；保留为 label 用 |
| `raw_price_volume` | 原始行情快照列（close/open/high/low/amount/volume），常以 `*_lag0..N` 形式存面板 | 看面板对齐是否反号 |
| `event_flow` | 事件型资金流（龙虎榜 `dt_*`、大单 `raw_money_flow_*`、大宗交易 `block_*`） | 高优先级 audit，逐因子查 PIT |
| `derived_alpha` | 由表达式引擎派生的标准因子（alpha101、prod_*、emac_*、cr_*、talib_*） | 主体，逐类抽样验证 |
| `macro_factor` | 宏观因子（`gold_*` `oil_*` `fx_*` `agriculture_*` 等，n_dates 极小） | 薄样本，需 min_dates 门槛 |
| `meta_data` | 元数据列（`ann_date`、`end_date`、`report_type`、`symbol`、`name`），非因子 | 直接不进评估 |

### 2.2 子类 `subclass`（在同一 class 内细化）

例：

- `class=label, subclass=future_return` → `future_return_1d`
- `class=event_flow, subclass=dragon_tiger` → `dt_strength` / `dt_net_amount` / `dt_buy_sell_ratio` / ...
- `class=derived_alpha, subclass=alpha101` → `alpha101_001`..`alpha101_101`
- `class=derived_alpha, subclass=qlib_alpha158` → `qlib_alpha158_*`
- `class=derived_alpha, subclass=production_pool` → `prod_*`（28 个）
- `class=derived_alpha, subclass=talib` → `talib_rsi_14` 等

subclass 在 step 3 自动派生。

---

## 3. Lookahead 可疑度评分（0-100，越高越可疑）

**5 个独立的 detector，每个 0/1/2 分，加权求和到 [0,100]：**

### Detector 1 — 显式未来函数（权重 30）
- 2 分：因子定义里含 `shift(-` 或 `forward` 或 `lead(` 或未来日标的 join
- 1 分：名字以 `future_*` / `next_*` / `forward_*` / `lead_*` 开头，但表达式未确认
- 0 分：无未来引用

### Detector 2 — t-vs-t vs t-vs-t+1 IC 对照（权重 25）
> 见 `🎯 关键诊断`，核心思路

对每个因子同时跑：
- `ic_correct(f_t, rets_{t+1})`：t 日因子 vs t+1 日收益的标准 IC
- `ic_misaligned(f_t, rets_t)`：t 日因子 vs t 日收益（错位相关）

打分：
- 2 分：`|ic_misaligned| > |ic_correct| × 1.5` 且 sign 不反（强同向 → 面板 t 行可能装了 t 收益信息）
- 1 分：sign 发生反转（lag0 这类典型症状，或 |ic_misaligned| > |ic_correct| 但 < 1.5×）
- 0 分：`|ic_misaligned| < |ic_correct| × 1.0`

### Detector 3 — lag 衰减方向性（权重 15）
> 仅对 `*_lag{0..N}` 家族用

对每族 lag{0..59} 检查 |IC| 是否随 lag 单调衰减：
- 2 分：`lag0` 对应 |IC| 比其他 lag 平均低 ≥ 30%（lag0 反最弱/反号）
- 1 分：lag0~3 不单调、抖动
- 0 分：lag0 最强、随 lag 单调衰减（合理）

### Detector 4 — IR 与样本量匹配性（权重 20）
- 2 分：`|IR| ≥ 5` 且 `n_dates ≥ 60`（统计显著但 IR 异常高 → 强疑似 future leak）
- 1 分：`|IR| ≥ 3` 且 `n_dates < 30`（薄样本灌水）或 `|IR| ∈ [3, 5]` 且 `n_dates ≥ 60`
- 0 分：`|IR| < 3` 或 `|IR| < 5` 且 `n_dates < 30`

### Detector 5 — 经济含义大致合理性（权重 10）
- 2 分：因子名暗示是"被动统计/汇总"（如成交量、市值、波动率，本质不应预测短期收益），但 IC 远超合理范围
- 1 分：因子是事件因子（龙虎榜、增减持），经济上短期应有 alpha 但 IR 不该 5+
- 0 分：alpha 因子（alpha101、emac、cr、rsi 等），IR 1-3 合理

### 总分 → 风险分级

| 总分 | level | 颜色 | 含义 |
|---|---|---|---|
| ≥ 70 | **critical** | 🔴 | 必须人工 audit；不能进任何 IC 排名 |
| 40-69 | **high** | 🟠 | 高度可疑，需抽样复测 |
| 20-39 | **medium** | 🟡 | 留观 |
| 0-19 | **low** | 🟢 | 正常 |

---

## 4. 执行步骤（8 step）

### Step 0：参数固定

```python
START = "2024-01-01"
END = "2026-07-21"
# 与 evaluation_full-scan_20260722_164516_df3217 完全相同，便于对比
```

### Step 1：拉取因子列表与 source 模块信息

- 输入：`data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/full_eval_all_1405/full_eval.csv`（已有 1405 个 factor 名）
- 对每个 factor：
  1. 通过 `FactorRegistry.all()` 查注册信息（name / aliases / source module path）
  2. 通过 `factors/commercial_bridge.py` 的 dict 取表达式 `expr`
  3. 通过 `consolidated_v3` schema 验证列存在

→ 输出 `factor_inventory_base.csv`：name / source_module / registry_registered (Y/N) / expr_str

### Step 2：基于名字 → class + subclass 自动归类

规则（按优先级）：

```
if name in {'future_return_1d', 'returns', 'returns_5d', 'fwd_return_5d',
            'target_*', 'label_*'} → class=label, subclass=<具体>
elif name startswith 'dt_' or 'block_deal_' or 'dragon_tiger_' → class=event_flow
elif name startswith 'raw_money_flow_' → class=event_flow, subclass=money_flow
elif name endswith r'_lag\d+$' → class=raw_price_volume, subclass=<前缀>
elif name in {'close','open','high','low','amount','volume','vwap',
              'pe','pb','ps','pcf','market_cap',...} → class=raw_price_volume
elif name startswith 'alpha101_' → class=derived_alpha, subclass=alpha101
elif name startswith 'qlib_alpha158_' → class=derived_alpha, subclass=qlib_alpha158
elif name startswith 'talib_' → class=derived_alpha, subclass=talib
elif name startswith 'prod_' → class=derived_alpha, subclass=production_pool
elif name startswith 'emac_' or 'mac' or 'cr_' or 'rsi' or 'mfi' → class=derived_alpha, subclass=classic_ta
elif name in {'gold_*', 'oil_*', 'fx_*', 'agriculture_*', 'cpi_*', 'pmi_*'} → class=macro_factor
elif name in {'ann_date','end_date','symbol','name','industry'} → class=meta_data
else → class=derived_alpha, subclass=other
```

→ 追加列 `class`, `subclass`

### Step 3：表达式 lookahead 扫描（Detector 1）

对每个有 `expr_str` 的因子：
- 检查 `shift(-`, `lead(`, `forward`, `t+1`, `tomorrow`, `next_day`

→ 追加列 `d1_score` (0/1/2), `d1_reason`

### Step 4：t-vs-t / t-vs-t+1 IC 对照（Detector 2）

对每个因子：

```python
f = cache.get(name, START, END)
rets_t1 = close.shift(-1) / close - 1    # 正确 label
rets_t0 = close.pct_change()              # 错位对照

ic_correct = evaluator.ic(f, rets_t1)     # 已有
ic_wrong   = evaluator.ic(f, rets_t0)
```

打分：
- `d2_score = 2 if |ic_wrong.mean| > 1.5 * |ic_correct.mean| and sign(ic_wrong.mean) == sign(ic_correct.mean) else (1 if sign_flip else 0)`
- 追加列 `d2_score`, `ic_correct_mean`, `ic_wrong_mean`, `sign_flip`

**只对 n_dates_ic ≥ 30 的因子打分；< 30 直接标 d2_score=2 (因为小样本不可信本身就是另一类问题)。**

### Step 5：lag 家族方向性检测（Detector 3）

只对 `subclass in {raw_price_volume_lagN, raw_money_flow_lagN}` 跑：
- 按 `(class, prefix)` groupby，每组取 lag=0/1/5/10 的 IC 均值
- 检查是否单调衰减

→ 追加列 `d3_score`, `lag0_ic`, `lag1_ic`, `lag5_ic`, `monotonic_decay`

### Step 6：IR 与样本量匹配（Detector 4）

直接用 `full_eval.csv` 已有的 `ic_ir`, `n_dates_ic`：
- 打分按 §3 Detector 4 表

→ 追加列 `d4_score`

### Step 7：经济含义合理性（Detector 5）

按 subclass 给先验分：
- production_pool (prod_*)、event_flow (dt_* / money_flow)、raw_price_volume → 先验高
- alpha101 / qlib_alpha158 / talib / emac → 先验低

若 `|IR| > subclass_median × 2` → d5_score=2，否则逐步下降。

→ 追加列 `d5_score`

### Step 8：汇总、写 report.md

对每个因子算 `lookahead_score = d1*30 + d2*25 + d3*15 + d4*20 + d5*10`，按 §2.1 表归到 critical/high/medium/low。

`report.md` 包含：

1. **总体统计**：1405 因子按 class 分布、按 level 分布
2. **Critical 清单**（红色，按 score 降序）：完整列出（预计 ≤ 30 个）
3. **高可疑 TOP-50**（橙色）：表格 + each 备注
4. **lag 家族衰减图**：6 个家族的 |IC| vs lag 曲线
5. **抽样验证案例**（每个 class 取 2-3 个）：写明结果如何被解读，给人工 review 参考
6. **README 建议下一步**：哪些可直接进 PRD / 哪些需要补审计 / 哪些正常

---

## 5. 工作量与时间估计

| 阶段 | 工作内容 | 时间 |
|---|---|---|
| Step 1-2 | 名字→class 归类、拉 expr | 5-10 分钟 |
| Step 3 | Expr lookahead 扫描 | 1 分钟 |
| Step 4 | t-vs-t / t-vs-t+1 IC 对照 | 1405 因子 × ~3秒/因子 = **70 分钟**（瓶颈） |
| Step 5 | lag 家族方向性 | 5 分钟（仅 600 个 lag 因子中的少数家族） |
| Step 6-7 | 打分汇总 | 1 分钟 |
| Step 8 | 写 report.md | 10 分钟 |

**总计约 90 分钟单进程；可 workers=4 并行到 25 分钟。**

---

## 6. 风险与边界

1. **不修改**任何 factor registry、metadata、panel cache
2. **不重新计算**因子面板，仅读 consolidated_v3
3. **不下结论"哪些该删"**——只输出 class / score / level，最终判决交人工 review
4. **Detector 2 的错位对照** 是诊断信号而非证明，可能因为因子本身的 mean-reversion 性质导致 t-vs-t 与 t-vs-t+1 IC 差异大（typical：成交量类因子本身就 mean-revert），所以 d2 不是充分条件
5. **Detector 3 lag0 反号** 也可能因为 close-to-close ret 与 intraday amount 关系，需 cross-validate，不可单独判
6. **小样本因子**（n_dates < 30）会被自然 lousiness 误伤，需在 report 中单独列：薄样本问题 vs lookahead 问题 区别对待

---

## 7. 验证用例（抽样对照，不全部跑）

为防止 detector 误报，每个 class 至少取 2 个采样手工验证：

| class | 抽样 | 预期 |
|---|---|---|
| label | `future_return_1d` | d1=2, d2=2, total ≥ 70 → critical（已知） |
| event_flow | `dt_strength`, `dt_buy_sell_ratio` | 已观测 d2=2, d4=2 → critical |
| event_flow | `raw_money_flow_super_large_net_inflow_lag0` | d2=2 (sign flip), d3=2 → critical |
| raw_price_volume | `raw_daily_amount_lag0` | d2=2 (sign flip), d3=2 → high |
| raw_price_volume | `close` (本身) | d1=0, d2=0, d4=0 → low |
| derived_alpha | `alpha101_022` | d4=2 (n=8), 其他低 → medium |
| derived_alpha | `qlib_alpha158_MA5` | 各 detector 0~1 → low |
| derived_alpha | `prod_amt_std` | d4=2 (IR=8.9), 但 d2 取决于错位 IC → high/critical |
| macro_factor | `gold_vol` | d4=2 (n=6) → medium |
| meta_data | `symbol` (若有) | class=meta, 不进 |

---

## 8. 完成后的下一步（不在本方案内）

只是告知用户本方案之后可能的 follow-up：

1. `report.md` review → 列出 critical 清单 → 单独写 PRD 决定处置
2. 对 critical 因子单独做 PIT audit（追溯到 factors/commercial_bridge.py 表达式 + 面板 build 路径）
3. 在 `_full_eval_v5_run_full.py --all-schema` 加 blocklist / class filter，排除 label、meta_data、critical 因子
4. 加 `min_dates_ic >= 30` 门槛，重跑 evaluation_full-scan

本方案仅做到第 1 步产出 inventory + report。

---

## 9. 执行入口（用户确认后再跑）

```bash
# 建议命名
uv run python3 scripts/debug/_audit_lookahead_fullscan.py \
    --src data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/full_eval_all_1405/full_eval.csv \
    --start 2024-01-01 --end 2026-07-21 \
    --workers 4 \
    --out data_cache/temp/audit/audit_lookahead_<ts>
```

输出在 `data_cache/temp/audit/audit_lookahead_<ts>/`：

- `factor_inventory.csv`
- `factor_inventory.html`
- `report.md`
- `manifest.json`
- `checkpoints/checkpoint_*.csv`

退出码 0 = 完成；1 = 参数错；2 = 部分失败。

---

## 10. 待用户确认的关键决策点

1. ** Detector 2 (t-vs-t IC 对照) 是否对所有因子都跑？** 还是只对 subclass=raw_price_volume / event_flow / production_pool 跑？前者更全面但要 25-90 分钟，后者只跑 ~250 个因子 < 10 分钟。
2. **min_dates 过滤是否在评分前就应用？** 如对 n_dates < 30 的因子，d4 直接给 2 分（薄样本灌水），不跑 d2。
3. **报告语言**中文（默认）还是英文？
4. **是否在报告里同时附 fine-grained score breakdown（每个 detector 子分）？** 还是只给总分 + level？

→ 确认后开始执行。
