# 可转债 Alpha 详细设计方案（短周期进攻换资产路线）

> **状态**: 设计方案（待 token 解锁后启动） | **创建**: 2026-07-27
> **上游**: `docs/research/ammo_exhaustion_and_dimension_pivot_20260727.md` §4.1
> **已有实证**:
>   - `scripts/research/bplus_unmined_20260723/phase_d0_convertible_bonds.py`（D0 数据 go/no-go）
>   - `scripts/research/bplus_unmined_20260723/phase_d1_convertible.py`（akshare 双低子集验证）
>   - D0 结论：CONDITIONAL 2.25/4（缺 tushare token，30 只快照，退市券覆盖不足）
> **目标系统**: short-alpha-admission（个券日频多头，可套进 signal_board schema）
> **边界**: 全部研究在 analysis_v2 内完成，产物（因子、回测、迁入包草案）由准入侧
> 另行决定是否消费；**不修改 short-alpha-admission 仓库**。

---

## 0. 一句话定位

可转债不是"又一个防御资产"。它 T+0 回转、无涨跌停（仅临停）、散户主导、波动可比
小盘股、条款博弈事件密集——是 A 股现存**最契合"短周期进攻"定位的资产类**，而且
容量小到机构看不上，正是个人量化的相对优势区。本方案先用最便宜的路径证伪"这个
市场的 alpha 够不够厚"，够厚再建正式管道。

## 1. 为什么可转债契合"短周期进攻"，且不与底仓重叠

| 特性 | 对进攻定位的意义 | 与底仓（债券/中性/套利）的关系 |
|---|---|---|
| T+0 回转 | 日内纠错、快进快出，短周期天然 | 底仓是 T+1 股票/债券，机制不同 |
| 无涨跌停（仅临停） | 不受一字板不可买困扰，可成交性远好于打板股 | — |
| 债底保护 + 股性弹性 | 下有债底（跌幅有限）、上跟正股（涨幅可观）——**非对称**，进攻的理想形态 | 债底部分有防御性，但双低/下修博弈的超额来自股性与条款，是进攻 alpha |
| 条款博弈（下修/强赎/回售） | 事件驱动、路径清晰、可提前定位 | 底仓无此类事件 alpha |
| 散户主导、容量小 | 定价无效率多，个人可参与 | 机构因容量不做，无拥挤 |

**诚实边界（先写在前面）**：可转债有债底，意味着它**不是纯进攻**——极端行情下债底
提供的防御性会稀释进攻性。但本方案的 alpha 来源（双低收敛、下修博弈、正股联动的
delta 弹性）是股性/条款驱动的进攻信号，不是靠债底吃防御收益。这与场外债券底仓的
收益来源不同，不构成重复暴露。

## 2. 数据层设计（token 解锁是唯一前置）

### 2.1 D0 已确认的数据现状

| 问题 | akshare（现状） | tushare（token 解锁后） |
|---|---|---|
| 日线行情 | ✗ 无日线接口，仅 `bond_cb_jsl` 现价快照 | ✓ `cb_daily`（转债价/成交额/涨跌幅） |
| 条款 + 公告日 | ✓ `bond_cb_adj_logs_jsl`（下修纪要日+生效日） | ✓ `cb_issue`（发行条款）、`cb_call`（回售/赎回，含 `ann_date`） |
| 转股溢价率 | ✓ `bond_cb_jsl` 现价+转股价+正股价三齐，可自算 | ✓ 同上，且历史可回溯 |
| 退市券覆盖 | ⚠ 仅 30 只（含 1 退市），远不足 | ✓ `cb_basic` 含 `delist_date`，历史退市券可全覆盖 |

**结论**：token 解锁后 4 个问题全绿，D0 自动从 CONDITIONAL(2.25/4) 升 GO。

### 2.2 字段白名单与入库（Phase 0）

复用 analysis_v2 的 `data_download/schemas/` + FieldGuard + PIT 校验机制，新增
可转债契约：

```
cb_universe        # ts_code, bond_name, stock_code, list_date, delist_date,
                   # conv_price, issue_size, maturity_date, rating
cb_daily           # ts_code, trade_date, close, pre_close, amount, vol,
                   # conv_price(PIT), remain_size
cb_terms           # ts_code, ann_date, event_type(下修/强赎/回售/到期),
                   # trigger_price, effective_date  ← 全部带 ann_date 做 PIT
cb_derived         # ts_code, trade_date, premium_rate(自算), double_low,
                   # ytm, delta_proxy(正股联动弹性)
```

**PIT 铁律**：`conv_price`（转股价）会因下修变化，必须按 `cb_terms.effective_date`
做 point-in-time，绝不能用最新转股价回算历史溢价率——这是可转债回测最容易踩的
前视陷阱。

### 2.3 退市券覆盖（幸存者偏差防治，Kill 0）

可转债生命周期短（多数 2–6 年触发强赎退出），**只用存量券回测 = 严重幸存者偏差**
（活下来的多是没强赎的弱势券，系统性低估双低策略收益）。Phase 0 验收硬门槛：

- `cb_basic` 拉全部含 `delist_date` 的历史券，覆盖 ≥ 2018 年至今；
- 退市券的 `cb_daily` 历史必须能拉到退市日；
- 若退市券日线拉不全 → **Kill 0，整个方案降级为纯 forward（等新样本）**，不用
  残缺历史出可信回测。

## 3. 因子层设计（双低 baseline → 进攻增强）

### 3.1 Baseline：双低（已有 D1 实现，直接产品化）

```
double_low = rank_pct(price) + rank_pct(premium_rate)   # 越低越好
```

D1 已实现（`phase_d1_convertible.py::rank_double_low`）。Phase 1 把它接上
`cb_daily` 历史 + 退市券，做 walk-forward。**这是校准"市场 alpha 厚度"的基准**，
不是最终策略。

### 3.2 进攻增强因子（Phase 2，逐个做正交校验）

| 因子 | 经济逻辑 | 进攻性 | 数据依赖 |
|---|---|---|---|
| **溢价率收敛** | 低溢价率转债股性强，正股上涨时弹性大 | 高 | premium_rate（自算） |
| **正股联动 delta** | 正股短期动量 × 转债 delta → 传导未反映的涨幅 | 高 | 正股 daily + conv_price |
| **下修博弈** | 接近下修触发线（正股跌破转股价 N%）+ 大股东有下修动机 → 下修公告前定位 | 高（事件驱动） | cb_terms(PIT) + 正股价 |
| **强赎退出** | 接近强赎触发（正股 > 转股价 130% 持续）→ 避免被强赎敲出，或博弈赎回前冲高 | 中（风控为主） | cb_terms(PIT) + 正股价 |
| **低价高波动** | 低绝对价格（<115）+ 高换手转债，散户投机弹性最大 | 最高 | cb_daily |
| **临期收益博弈** | 临近到期的低价券 YTM 保护 + 触发下修/回售概率上升 | 中 | maturity + ytm |

**去重原则**：每个增强因子先算与双低 baseline 的相关性（|ρ|≥0.6 → 并入 baseline
不单列），再算相互之间的正交性。避免把"低价"和"低溢价率"当成两个独立 alpha
（它们高度相关）。

### 3.3 组合形态

- **主打**：双低 + 溢价率收敛 + 正股联动，等权或 IC 加权，Top 20–30，周频或
  事件触发调仓，D5–D10 持有。
- **事件叠加**：下修博弈作为 overlay（小仓位、事件触发），不作主仓。
- **风控层**：强赎临近强制减仓（避免敲出损失），临停不可交易过滤。

## 4. 执行 / 可成交性设计

可转债的可成交性风险与股票不同，执行层要重新定义：

| 检查 | 可转债特有规则 |
|---|---|
| 流动性过滤 | 剩余规模 < 1 亿 或 日成交额 < 阈值 → 剔除（小盘券易被操纵、冲击成本高） |
| 临停过滤 | 涨跌幅触发临时停牌（20%/30%）时段不可成交 |
| 价格上限 | 高价券（>130）债底保护消失、纯股性投机 → 降权或标记 |
| 成本模型 | 转债佣金（无印花税，成本低于股票）+ 买卖价差（小盘券价差大）+ 冲击成本 |
| T+0 处理 | 回测默认 T+1 建仓保守口径；T+0 日内能力单独作为增强场景评估，不混入主口径 |

**raw vs tradable**：同 short-alpha §8，输出 `tradable_decay`。可转债因无涨跌停，
预期衰减远小于打板股，但小盘券的冲击成本衰减需实测。

## 5. 与 short-alpha 准入系统的对接

### 5.1 schema 兼容性（关键：可转债套得进 signal_board）

与 ETF 轮动（月频、标的是 ETF、被 feasibility 文档判定套不进 schema）不同，可转债
是**个券、日频、多头**——`signal_board` 一行 = 一只转债在 signal_date 的目标仓位，
schema 完全兼容。唯一需要新增的是 **universe 维度标记**（`asset_class=convertible_bond`），
与股票 universe 分开统计。

### 5.2 已知工程缺口（如实登记，同 micro_cap 先例）

- short-alpha 的 `LocalTushareProvider.universe()` 目前只实现 csi1000，**没有可转债
  universe**。迁入前需新增 cb universe provider——这是明确的工程前置，登记在迁入包
  的 known_gaps。
- 可转债的执行/成本模型与股票不同，`cost_model.py::DEFAULT_COSTS` 需要新增
  可转债档位，不能复用股票成本假设。

### 5.3 trial census（防选择偏差）

可转债因子研究的搜索规模远小于量价挖矿（条款博弈逻辑清晰，非海量搜索），但仍须
如实登记：测了几个溢价率窗口、几个下修触发阈值、几个持有期。双低 baseline 是零
自由度的先验基准，可作为过拟合的对照锚。

### 5.4 lockbox

沿用 short-alpha 现行日期边界（research/validation/lockbox）。注意可转债市场
2017–2018 扩容前样本稀疏，research 期起点建议 2019，避免早期小样本主导结论。

## 6. 分阶段计划与 Kill Gate

```text
Phase 0  数据入库（token 解锁后，3-5 天）
  ├─ cb universe + 退市券 + cb_daily + cb_terms(PIT) 入 FieldGuard
  ├─ 转股溢价率自算 + PIT conv_price 校验
  └─ Kill 0：退市券日线拉不全 → 降级纯 forward，不出历史回测

Phase 1  双低 baseline walk-forward（1 周）
  ├─ 含退市券的双低 Top-20/30，D5/D10，扣成本
  ├─ 校准"市场 alpha 厚度"
  └─ Kill 1：扣成本 + 可成交后 Sharpe < 0.5（或净超额年化 < 8%）
             → 这个市场 alpha 不够厚，止损，只留结论文档

Phase 2  进攻因子增强 + 正交校验（1-2 周）
  ├─ §3.2 逐因子相对双低的边际贡献
  ├─ 下修/强赎博弈的事件 PIT 验证
  └─ Kill 2：所有增强相对双低无边际 → 只保留双低作为 beta sleeve

Phase 3  可成交性 + 成本压力（3-5 天）
  ├─ 流动性/临停/冲击成本，raw vs tradable
  └─ Gate：tradable + net Sharpe 仍为正，收益不集中在极少数券

Phase 4  trial census + 迁入包草案（仅当 Phase 1-3 全过，1 周）
  └─ strategy_card + import_package（含 cb universe provider 缺口登记）
```

**总工时估算**：token 解锁后，证伪早停约 1 周；全程走通约 4–5 周。

## 7. 决策闸门汇总

| 闸门 | 位置 | 通过条件 | 不过 → |
|---|---|---|---|
| Kill 0 数据 | Phase 0 | 退市券历史齐全，PIT 溢价率可算 | 降级纯 forward |
| Kill 1 厚度 | Phase 1 | 双低扣成本 Sharpe ≥ 0.5 且净超额 ≥ 8% | 止损（市场 alpha 不够厚） |
| Kill 2 增强 | Phase 2 | 至少 1 个增强因子相对双低有正边际 | 只留双低 beta sleeve |
| Gate 3 可成交 | Phase 3 | tradable net Sharpe > 0，不集中 | 纸面信号，止损 |

## 8. 预期产出

1. `data_cache/temp/research/convertible_bond/` 下的双低 + 增强因子回测证据；
2. 一份《可转债 alpha 厚度结论》——回答"值不值得为它建正式数据管道"；
3. 若 Phase 1-3 全过：`strategy_card.yaml` + import_package 草案（对齐
   short-alpha `STRATEGY_IMPORT_GUIDE.md`，含 cb universe / 成本模型工程缺口登记）；
4. 若 Kill：明确的负结论文档，归档，可转债路线关闭。

## 9. 诚实声明

1. **容量天花板真实存在**：可转债单券流动性有限，小盘券易被操纵。这决定了它只能
   是**小容量 sleeve**，不承担大仓位——但这与 short-alpha"窗口化小仓位"的定位一致。
2. **债底稀释进攻性**：极端下行时债底提供防御，会让它在纯进攻口径下"不够猛"。
   接受这一点——它的价值是**非对称收益 + 与股票 sleeve 低相关**，不是绝对进攻性最强。
3. **条款博弈依赖 PIT**：下修/强赎的 alpha 全靠公告真实发布时间；`cb_call.ann_date`
   的语义（是首次披露日还是生效日）必须在 Phase 0 逐一核实，否则事件因子会前视。
4. **不预设方向**：双低是否仍有效、增强因子是否有边际，都留给 walk-forward 回答。
   本方案设计成尽早证伪，不是为了证明可转债一定行。
