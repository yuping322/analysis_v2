# 可转债 Alpha 执行方案（Phase 0–4）

> **状态**: 执行方案（待 TUSHARE_TOKEN 解锁后启动） | **创建**: 2026-07-27
> **上游（设计假设、边界）**: [convertible_bond_alpha_design_20260727.md](convertible_bond_alpha_design_20260727.md)
> **目标系统**: short-alpha-admission（个券日频多头） | **不修改外部仓库**
> **唯一前置**: TUSHARE_TOKEN 解锁

---

## 0. 文档定位

设计文档回答"为什么做、做什么、什么时候停"。本方案回答"**谁来做、怎么做、产出在磁盘哪里、如何验收**"。

执行规范（强制）：

- 三件套落盘：每个 phase 一个 `run_dir`，含 `result.json` / `report.md` / `manifest.json`，沿用 `scripts/research/bplus_unmined_20260723/_shared.py::RunContext`。
- 路径常量：所有输出落到 `data_cache/temp/research/convertible_bond_20260727/`，禁止硬编码其他路径。
- 闸门命名：`kill_0/kill_1/kill_2/gate_3` 写死字段名，跨 phase 共享，方便后续自动化。
- 失败归档：任何 Kill 触发即写 `conclusion_kill_*.md`，停止后续 phase，路线关闭。
- trial census 必填：每个 phase 调参网格 + 选参依据，缺一不放过。

---

## 1. 现有可复用资产（直接复用，禁止重写）

| 资产 | 路径 | 用途 |
|---|---|---|
| Phase D0 脚本 | `scripts/research/bplus_unmined_20260723/phase_d0_convertible_bonds.py` | 数据可得性基线（方案再跑一次） |
| Phase D1 脚本 | `scripts/research/bplus_unmined_20260723/phase_d1_convertible.py` | akshare 双低子集验证（必须被 Phase 1 替代） |
| RunContext 三件套 | `scripts/research/bplus_unmined_20260723/_shared.py` | `result.json`/`report.md`/`manifest.json` 落盘 |
| 面板评估入口 | `analysis_v2/evaluation/unified.py::FactorEval` | IC / IR / 分组收益 / 显著性 / quality |
| 快速 IC | `analysis_v2/core/fast_ic.py::fast_ic_eval` | 向量化分组收益 + 显著性 |
| 成本模型 | `analysis_v2/backtesting/cost_model.py::DEFAULT_COSTS` | Phase 1 暂用，Phase 3 新增 `CBOND_COSTS` |
| 因子实现 | `analysis_v2/factors/cb_factors.py` | 8 个已有因子（见 §5.1） |
| 表 schema | `analysis_v2/core/schemas/meta.py::CONVERT_BOND_HIST` | 已注册 universe="cbond" |
| 质量门 | `analysis_v2/core/store/quality_gate.py::QualityGate` | 写入侧 PK 唯一性 + 空值校验 |
| 写盘底座 | `analysis_v2/core/store/manager.py::StoreManager.upsert_write` | PIT 写入 + 校验 |
| Schema 读侧对齐 | `analysis_v2/core/store/manager.py::_align_read_schema` | 字段缺失自动补齐 |

**新增不重写**：本方案新建 `scripts/research/convertible_bond_20260727/` 目录，**直接 `import _shared` 复用 bplus_unmined 的 RunContext**，不另起一套。

---

## 2. 目录与文件布局

```
scripts/research/convertible_bond_20260727/
├── _shared.py                 # 复用 bplus_unmined_20260723/_shared.py 的 RunContext
├── phase_0_ingest.py          # 数据入库 + 退市券审计 + PIT 校验
├── phase_1_baseline.py        # 双低 walk-forward（替代 D1）
├── phase_2_enhance.py         # 进攻因子增强 + 正交校验
├── phase_3_tradability.py     # 可成交性 + 成本压力
├── phase_4_import_package.py  # trial census + 迁入包草案（仅 Phase 1–3 全过）
├── _lib_cb_schemas.py         # 4 张新表（CONVERT_BOND_UNIVERSE / CONVERT_BOND_DAILY / CONVERT_BOND_TERMS / CONVERT_BOND_DERIVED）
├── _lib_cb_pit.py             # conv_price PIT 校验
├── _lib_cb_retired.py         # 退市券覆盖审计
├── _lib_cb_universe.py        # 全集（含退市）构造
├── _lib_cb_events.py          # PIT 事件因子（下修/强赎/回售）
├── _lib_cb_liquidity.py       # 流动性过滤 + 临停检测
├── _lib_cb_impact.py          # 冲击成本与持仓集中度
└── _lib_census.py             # trial census 写盘

data_cache/temp/research/convertible_bond_20260727/
├── phase_0_<run_id>/{result.json, report.md, manifest.json, run.log}
├── phase_1_<run_id>/
├── phase_2_<run_id>/
├── phase_3_<run_id>/
├── phase_4_<run_id>/
├── trial_census/phase_{1,2,3}_census.csv
├── conclusion_{pass,kill_0,kill_1,kill_2,gate_3}.md
└── import_package/            # Phase 4 产物
    ├── strategy_card.yaml
    ├── known_gaps.yaml
    ├── factor_evidence.md
    └── backtest_summary.md
```

---

## 3. Phase 0 — 数据入库（3–5 天，Kill 0）

### 3.1 任务清单

1. **注册 4 张新表** 到 `analysis_v2/core/schemas/meta.py`（在 `CONVERT_BOND_HIST` 之后追加）：

   | 表名 | partition_by | 关键字段 | 备注 |
   |---|---|---|---|
   | `CONVERT_BOND_UNIVERSE` | `list_date` | `ts_code, bond_name, stock_code, list_date, delist_date, conv_price, issue_size, maturity_date, rating, _source` | PK = ts_code |
   | `CONVERT_BOND_DAILY` | `trade_date` | `ts_code, trade_date, open, high, low, close, pre_close, volume, amount, change_pct, conv_price_pit, remain_size, _source` | PK = (ts_code, trade_date) |
   | `CONVERT_BOND_TERMS` | `ann_date` | `ts_code, ann_date, event_type, trigger_price, effective_date, _source` | event_type ∈ {down_revision, call, put, maturity}；PK = (ts_code, ann_date, event_type) |
   | `CONVERT_BOND_DERIVED` | `trade_date` | `ts_code, trade_date, premium_rate, double_low, ytm, delta_proxy, _source` | PK = (ts_code, trade_date) |

2. **tushare 适配器** 补接口（`analysis_v2/data/tushare_adapter.py`）：

   - `get_convert_bond_basic() → CONVERT_BOND_UNIVERSE`
   - `get_convert_bond_daily(ts_code, start, end) → CONVERT_BOND_DAILY`（含 `conv_price` 字段）
   - `get_convert_bond_issue() → CONVERT_BOND_UNIVERSE` 补充发行条款
   - `get_convert_bond_call() → CONVERT_BOND_TERMS`（回售/赎回，**逐字段核实 ann_date 是首次披露日而非生效日** —— 设计文档 §9.3 已标红）

3. **akshare 适配器** 补接口（`analysis_v2/data/eastmoney_adapter.py`）：

   - `get_cb_adj_logs_jsl() → CONVERT_BOND_TERMS`（下修纪要日 + 生效日，**逐条确认 ann_date 语义**）

4. **PIT 校验脚本** `_lib_cb_pit.py`：

   - 输入：`CONVERT_BOND_TERMS`（下修事件） + `CONVERT_BOND_DAILY.conv_price_pit`
   - 抽样 5 只下修券，对比 (`ann_date`, `effective_date`) 与 `conv_price_pit` 切换日
   - 任意一只不匹配 → `kill_0_pass = false`

5. **退市券覆盖审计** `_lib_cb_retired.py`：

   - `CONVERT_BOND_UNIVERSE` 中 `delist_date` 非空的券数 = X
   - 这些券的 `CONVERT_BOND_DAILY` 拉到退市日比率 ≥ 95%
   - 覆盖范围自检：是否含 2018 年至今所有退市券

### 3.2 脚本入口

```bash
# 必须先注册表（Python-side）
uv run python3 scripts/research/convertible_bond_20260727/phase_0_ingest.py \
  --start 2018-01-01 --end $(date +%Y-%m-%d) --workers 4
```

### 3.3 验收口径（Kill 0）

```jsonc
// result.json 关键字段（schema 校验必含）
{
  "kill_0_pass": true,
  "cb_universe_total": 920,         // 含退市
  "cb_universe_active": 480,        // 仍交易
  "cb_universe_retired": 440,       // delist_date 非空
  "retired_daily_coverage_ratio": 0.97,  // ≥ 0.95
  "pit_conv_price_mismatch": 0,     // 必须 0
  "cb_terms_ann_date_verified": ["down_revision", "call", "put"]
}
```

### 3.4 Kill 0 失败处理

- 退市券日线拉不全 → 整个方案降级为"纯 forward"
- 写 `conclusion_kill_0.md`，明确"历史样本无法支撑回测"
- 后续 phase 全部 skip，路线关闭
- 不修改 `analysis_v2/core/schemas/` 中的旧 cb 表（向后兼容）

---

## 4. Phase 1 — 双低 baseline walk-forward（1 周，Kill 1）

### 4.1 任务清单

1. **双低因子**（复用 `analysis_v2/factors/cb_factors.py::cb_double_low`，公式 0.6×rank(price)+0.4×rank(premium)）
2. **Top-N 持有期网格**（trial census 必填）：

   | 参数 | 网格 |
   |---|---|
   | N | {15, 20, 30, 50} |
   | 持有期 | {5, 10, 20} |
   | 调仓频率 | {5, 10} 日 |
   | 评分 | {双低, 双低+ytm, 双低+正股动量} |

3. **walk-forward 切窗**（沿用 short-alpha lockbox）：

   - research：2019-01 ~ 2024-06（避免 2017–2018 早期小样本）
   - validation：2024-07 ~ 2025-06
   - lockbox：2025-07 ~ 2026-06

4. **扣成本**：Phase 1 暂用 `cost_model.DEFAULT_COSTS`（保守）；Phase 3 校准转债专属成本
5. **关键基线**：0 自由度先验（price+premium 等权）作为对照锚，**任何"调参后 Sharpe 提升"的结论必须相对此锚**

### 4.2 脚本入口

```bash
uv run python3 scripts/research/convertible_bond_20260727/phase_1_baseline.py \
  --start 2019-01-01 --end 2026-06-30 --workers 2
```

### 4.3 验收口径（Kill 1）

```jsonc
// result.json 关键字段
{
  "kill_1_pass": true,
  "lr_sharpe_gross": 1.2,           // 扣前
  "lr_sharpe_net": 0.65,            // 扣成本后 ≥ 0.5
  "annual_excess_net": 0.09,        // 净超额年化 ≥ 0.08
  "top_minus_bottom_group_returns": {...},
  "n_dates": 1800,
  "n_dates_ic": 1750,
  "coverage": 0.97,
  "kill_1_check": "(lr_sharpe_net >= 0.5) AND (annual_excess_net >= 0.08)"
}
```

### 4.4 Kill 1 失败处理

- 写 `conclusion_kill_1.md`，明确"这个市场 alpha 厚度不足以支撑 sleeve"
- 路线关闭，归档

### 4.5 trial census 落盘

```
data_cache/temp/research/convertible_bond_20260727/trial_census/phase_1_census.csv
```

字段：`param_N, param_hold, param_rebal, param_score, lr_sharpe_net, annual_excess_net, ir, n_dates, note`

---

## 5. Phase 2 — 进攻因子增强 + 正交校验（1–2 周，Kill 2）

### 5.1 因子清单（mapping 已有 + 新增）

| 因子 | 来源 | 增强假说 | 状态 |
|---|---|---|---|
| `cb_premium_reversal` | `cb_factors.py` | 20d 溢价率反转 | 已有，复用 |
| `cb_underlying_momentum` | `cb_factors.py` | 正股 60d 动量驱动转债 | 已有，复用 |
| `cb_delta` | `cb_factors.py` | 股性弹性（cv/(cv+bv)） | 已有，复用 |
| `cb_ytm` | `cb_factors.py` | 到期收益 proxy | 已有，复用 |
| `cb_size_anomaly` | `cb_factors.py` | 小盘转债异常 | 已有，复用 |
| `cb_implied_vol_skew` | `cb_factors.py` | ATM IV 偏度 | 已有，复用 |
| `cb_event_downrev` | 新增，`_lib_cb_events.py` | 下修事件 7d/30d 收益 | 新增 |
| `cb_event_call` | 新增，`_lib_cb_events.py` | 强赎/回售事件 7d/30d 收益 | 新增 |

### 5.2 边际贡献验证

每个因子做：

1. **单独 IC**：直接对该因子跑 `FactorEval.ic_summary`
2. **分层叠加**：双低分层后再叠加该因子，看 IR 增量
3. **正交残差**：双低中性化后该因子的纯 IC

判定阈值（任意一条满足即认为有边际）：

- 分层叠加 IR 增量 > 0.05
- 双低中性化后 |IC| > 0.02 且 t-stat > 2

### 5.3 脚本入口

```bash
uv run python3 scripts/research/convertible_bond_20260727/phase_2_enhance.py \
  --factors cb_premium_reversal,cb_underlying_momentum,cb_event_downrev,cb_event_call \
  --start 2019-01-01 --end 2026-06-30
```

### 5.4 验收口径（Kill 2）

```jsonc
{
  "kill_2_pass": true,
  "factors_with_marginal": ["cb_underlying_momentum", "cb_event_downrev"],
  "marginal_table": {
    "cb_premium_reversal": {"layered_ir_delta": 0.01, "residual_ic": 0.005},
    "cb_underlying_momentum": {"layered_ir_delta": 0.08, "residual_ic": 0.025}
  },
  "ensemble_ir": 0.85,   // 多因子合成 IR
  "best_ensemble": "double_low + cb_underlying_momentum + cb_event_downrev"
}
```

### 5.5 Kill 2 失败处理

- 所有增强因子对双低边际 ≤ 0 → 只保留双低作 beta sleeve
- 写 `conclusion_kill_2.md`，明确"双低是上限"
- 仍可进入 Phase 3（验证双低本身的可成交性），但不进入 Phase 4 迁入包

### 5.6 trial census

`data_cache/temp/research/convertible_bond_20260727/trial_census/phase_2_census.csv`

字段：`factor, alone_ic, alone_ir, layered_ir_delta, residual_ic, residual_t, ensemble_weight, ensemble_ir`

---

## 6. Phase 3 — 可成交性 + 成本压力（3–5 天，Gate 3）

### 6.1 任务清单

1. **流动性过滤** `_lib_cb_liquidity.py`：

   - `amount` rolling 20d 均值 < 5000 万 → 剔除
   - 当日 `change_pct.abs() > 0.20` → 标记临停，该日停买

2. **冲击成本** `_lib_cb_impact.py`：

   - 短期冲击：按单券 `amount` 计算理论可成交份额
   - 动态滑点：仓位 / 当日成交额 × 系数
   - 与 short-alpha §8 流动性衰减逻辑对齐

3. **集中度**：

   - 单券持仓上限 5%
   - HHI 阈值 ≤ 0.15

4. **成本模型新增** `analysis_v2/backtesting/cost_model.py`：

   ```python
   # 新增常量（与 DEFAULT_COSTS 同模块）
   CBOND_COSTS = TradingCosts(
       commission=0.0001,   # 转债无最低 5 元限制、万一
       slippage=0.001,      # 小盘券冲击
       stamp_tax=0.0,       # 无印花税
       stamp_tax_direction="sell",
       risk_free_rate=0.03,
   )
   ```

   - 写入受 `quality_gate.run` 校验
   - 同步更新 `analysis_v2/backtesting/cost_model.py` 模块 docstring 列出 `CBOND_COSTS`

### 6.2 脚本入口

```bash
uv run python3 scripts/research/convertible_bond_20260727/phase_3_tradability.py \
  --input data_cache/temp/research/convertible_bond_20260727/phase_2_<run_id>/result.json
```

### 6.3 验收口径（Gate 3）

```jsonc
{
  "gate_3_pass": true,
  "tradable_sharpe_net": 0.55,      // > 0
  "tradable_annual_excess_net": 0.07,
  "hhi": 0.12,                       // ≤ 0.15
  "max_single_position": 0.045,     // < 0.05
  "tradable_decay": 0.15,           // 相对 raw 衰减
  "halt_days_filtered": 28,
  "liq_filtered_bonds": 71
}
```

### 6.4 Gate 3 失败处理

- tradable net Sharpe ≤ 0 或 HHI > 0.15 → 纸面信号，止损
- 写 `conclusion_gate_3.md`，明确"信号无法落地成交"
- 路线关闭

### 6.5 trial census

`data_cache/temp/research/convertible_bond_20260727/trial_census/phase_3_census.csv`

字段：`liq_filter_threshold, haltp_threshold, max_position, slippage_bp, raw_sharpe, tradable_sharpe, hhi`

---

## 7. Phase 4 — trial census + 迁入包草案（1 周，Phase 1–3 全过才启动）

### 7.1 任务清单

1. **汇总 trial census**：从 phase_1/2/3 的 `trial_census.csv` 合并，写 `trial_census_full.md`（含选择逻辑、最终参数、为何排除其他组合）
2. **strategy_card.yaml**（对齐 short-alpha `STRATEGY_IMPORT_GUIDE.md`）：

   ```yaml
   strategy_id: cb_alpha_v1
   asset_class: convertible_bond
   signal_target: long_only
   universe_provider: cb_basic
   rebalance_frequency: {phase_1 中选定的频率}
   hold_period: {phase_1 中选定的周期}
   factors:
     - name: cb_double_low
       weight: 0.6
     - name: {phase_2 中选定的增强因子}
       weight: 0.4
   cost_model: CBOND_COSTS
   risk:
     max_single_position: 0.05
     hhi_max: 0.15
     liq_filter: amount_20d >= 50_000_000
   lockbox: 2025-07-01 ~ 2026-06-30
   ```

3. **known_gaps.yaml**（迁入前必填）：

   ```yaml
   gaps:
     - id: gap_cb_universe_provider
       severity: blocker
       description: short-alpha LocalTushareProvider.universe() 当前仅实现 csi1000
       required_action: 新增 convert_bond universe provider
       files_to_touch: short-alpha-admission/src/data/universe.py
     - id: gap_cb_cost_model
       severity: blocker
       description: cost_model.DEFAULT_COSTS 不含可转债档位
       required_action: 迁入 CBOND_COSTS 定义
       files_to_touch: analysis_v2/backtesting/cost_model.py
     - id: gap_signal_board_schema
       severity: minor
       description: signal_board 需新增 asset_class 维度
       required_action: schema 扩展
   ```

4. **factor_evidence.md** + **backtest_summary.md**：从 phase_1/2/3 的 `report.md` 提炼

### 7.2 迁入包路径

```
data_cache/temp/research/convertible_bond_20260727/import_package/
├── strategy_card.yaml
├── known_gaps.yaml
├── factor_evidence.md
├── backtest_summary.md
└── trial_census_full.md
```

迁入包本身**不直接迁入 short-alpha-admission**，而是给准入侧工程师评审。

---

## 8. 决策闸门汇总（与设计文档 §7 对齐）

| 闸门 | 位置 | 通过条件 | 不通过 → |
|---|---|---|---|
| Kill 0 数据 | Phase 0 | 退市券历史齐 + PIT 溢价率可算 + conv_price 切换日匹配 | 降级纯 forward，写 `conclusion_kill_0.md` |
| Kill 1 厚度 | Phase 1 | 双低扣成本 Sharpe ≥ 0.5 **且** 净超额年化 ≥ 8% | 写 `conclusion_kill_1.md`，路线关闭 |
| Kill 2 增强 | Phase 2 | 至少 1 个增强因子边际 > 0（分层叠加 IR 增量 > 0.05 或中性化残差 \|IC\| > 0.02） | 写 `conclusion_kill_2.md`，只留双低（仍可走 Phase 3 验可成交） |
| Gate 3 可成交 | Phase 3 | tradable net Sharpe > 0 **且** HHI ≤ 0.15 | 写 `conclusion_gate_3.md`，纸面信号，路线关闭 |

---

## 9. 风险与回滚

| 风险 | 触发条件 | 回滚动作 |
|---|---|---|
| **tushare 接口变动** | `cb_basic/cb_daily` 字段缺失 | 立即 Kill 0，写结论 |
| **conv_price PIT 错位** | `cb_terms.effective_date` 与 `cb_daily.conv_price_pit` 不匹配 | Kill 0，**绝不出回测**（设计文档 §9.3 标红） |
| **ann_date 语义歧义** | akshare/tushare `ann_date` = 首次披露 vs 生效日 | 抽样核实，错则 Kill 0 |
| **算力/IO** | cb_daily 全量近 10 年 × 数千券 | 走 pyarrow + `ProcessPoolExecutor`（参考 Bug 23 修复方案） |
| **重跑** | 脚本异常中断 | 每 phase 独立 `run_dir`，删除不影响其他 phase |
| **trial census 缺漏** | 调参网格不全 | 纸面信号结论前冻结，禁止回填 |
| **conftest/yaml 漂移** | 迁入包 schema 与 short-alpha 现行不一致 | 重新对齐 `STRATEGY_IMPORT_GUIDE.md` |

---

## 10. 验收清单（最终交付前自检）

- [ ] 4 张新表 schema 已 `Registry.register` 并通过 `schema list-table | grep cb` 可见
- [ ] `CBOND_COSTS` 已写入 `analysis_v2/backtesting/cost_model.py` 并 ruff/mypy 通过
- [ ] Phase 0–4 全部或部分 `run_dir` 在 `data_cache/temp/research/convertible_bond_20260727/`
- [ ] 每个 phase 至少 1 份 `result.json` 通过 jsonschema 校验
- [ ] 每个 phase 至少 1 份 `trial_census/phase_X_census.csv`
- [ ] 至少 1 份 `conclusion_*.md` 给出明确 go/no-go
- [ ] 若全过：迁入包 4 个文件齐 + known_gaps.yaml 至少含 2 条 blocker
- [ ] 若 Kill：负结论文档齐 + 路线关闭说明

---

## 11. 命令清单（速查）

```bash
# 安装 / 校验
uv sync && ruff check scripts/research/convertible_bond_20260727 && mypy scripts/research/convertible_bond_20260727

# Phase 0: 数据入库
uv run python3 scripts/research/convertible_bond_20260727/phase_0_ingest.py \
  --start 2018-01-01 --end $(date +%Y-%m-%d) --workers 4

# Phase 1: 双低 baseline
uv run python3 scripts/research/convertible_bond_20260727/phase_1_baseline.py \
  --start 2019-01-01 --end 2026-06-30 --workers 2

# Phase 2: 进攻因子增强
uv run python3 scripts/research/convertible_bond_20260727/phase_2_enhance.py \
  --factors cb_premium_reversal,cb_underlying_momentum,cb_event_downrev,cb_event_call \
  --start 2019-01-01 --end 2026-06-30

# Phase 3: 可成交性 + 成本
uv run python3 scripts/research/convertible_bond_20260727/phase_3_tradability.py \
  --input data_cache/temp/research/convertible_bond_20260727/phase_2_<run_id>/result.json

# Phase 4: 迁入包（仅 Phase 1–3 全过）
uv run python3 scripts/research/convertible_bond_20260727/phase_4_import_package.py

# 健康检查
ls -lt data_cache/temp/research/convertible_bond_20260727/ | head -10
```

---

## 12. 与设计文档的差异说明

| 维度 | 设计文档 | 本方案 |
|---|---|---|
| 路径 | 仅给概念（`data_cache/temp/research/convertible_bond/`） | 精确到 `phase_X_<run_id>/result.json` |
| 脚本 | 提及 D0/D1 已有 | 明确 `scripts/research/convertible_bond_20260727/` 全新目录 + 复用 `_shared.py` |
| 验收 | "扣成本 Sharpe ≥ 0.5" | 给出 `result.json` 字段名 + jsonschema 校验路径 |
| trial census | 概念 | 落盘到 `trial_census/phase_X_census.csv` + 字段约定 |
| 成本模型 | "需要新增可转债档位" | 给出 `CBOND_COSTS` 具体字段值 |
| 迁入包 | "迁入包草案（含 cb universe provider 缺口登记）" | 拆成 4 个文件 + `known_gaps.yaml` 模板 |

设计文档是"为什么"，本方案是"怎么做"。两者必须同步维护。
