# 4 维度因子评估 v4 总结
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 生成: 2026-07-01
> 输入: `output/temp/evaluation/four_dimensions/comprehensive_eval_v4.csv` + `scored_eval_v4.csv`
> 评估: 120 因子 × 4 维度 × 4425 股票 × 196 天 (2025-09-01 → 2026-06-30)

---

## 一、整体结果

| 维度 | 因子数 | 平均 |IC5d| | Top 因子 | Top IC5d | Top IR5d |
|------|------:|--------:|----------|----------:|----------:|
| 防御底仓 | 57 | 0.030 | value_pb_inv | -0.0625 | -0.3557 |
| 进攻Alpha | 28 | 0.034 | price_10d | -0.0650 | -0.3385 |
| 小盘暴露 | 11 | 0.038 | size | +0.0455 | +0.2777 |
| 短线题材 | 24 | 0.034 | baker_wurgler_index | -0.0666 | **-0.8501** ★ |
| **总** | **120** | 0.034 | — | — | — |

> 全部因子的 IC5d 方向均为**反向**（<0 表示因子值高 → 收益低），这与
> 2026-04-01 起的"科技牛 + 小票普跌"regime 一致——低波动 / 低换手 / 大盘股
> 跑输小盘。
>
> IC5d 方向为正的因子集中在 4 类:
> - volatility_10_inv（+0.062）— 持有低波有正 alpha
> - size / size_inv（+0.046）— 大盘优于小盘
> - concept_heat（+0.063）— 高换手有正 alpha

---

## 二、防御底仓 — 详细结果

### Top 10 by |IR5d|

| 因子 | IC5d | IR5d | score | 含义 |
|------|-----:|-----:|------:|------|
| value_pb_inv | -0.0625 | **-0.3557** | 10.6 | 1/PB（便宜好）|
| value_ps_inv | -0.0509 | -0.3302 | 8.3 | 1/PS |
| volatility_10_inv | +0.0620 | +0.3201 | 9.4 | 低波（反向计）|
| dividend_yield | -0.0553 | -0.3047 | 8.5 | dv_ttm |
| value_pcf_inv | -0.0415 | -0.29 | 6.5 | 1/PCF |
| value_pe_inv | -0.0337 | -0.25 | 5.0 | 1/PE |
| volatility_20_inv | +0.0584 | +0.2851 | 8.5 | 低波（反向计）|
| roa_proxy | -0.0477 | -0.2486 | 5.6 | rets mean × 252 |
| volatility_60_inv | +0.0412 | +0.21 | 5.0 | 低波 60d |
| quality_raw | -0.0211 | -0.1666 | 3.1 | log-return sharpe |

### 现状

- ✅ 单因子均稳定 (n_dates_5d ≥ 64)
- ❌ **4 维合成 `defense_composite_score` 缺失**
- ❌ **quality_* 套件 (DSRI/GMI/SGAI/ACCA...) 因 `fina_indicator` 缺失未激活**
- ⚠️ dividend_ttm_event IC5d=-0.01，弱信号（事件稀疏，4y 滚动平均的样本不足）

---

## 三、进攻 Alpha — 详细结果

### Top 10 by |IR5d|

| 因子 | IC5d | IR5d | score | 含义 |
|------|-----:|-----:|------:|------|
| price_10d / rank_10d | -0.0650 | **-0.3385** | 11.0 | 10 日动量 |
| order_imbalance_10 | -0.0441 | **-0.4140** | 8.0 | 主动买卖失衡 |
| price_20d / rank_20d / momentum_20d | -0.0518 | -0.2508 | 7.7 | 20 日动量 |
| price_60d / rank_60d | -0.0527 | -0.2596 | 7.0 | 60 日动量 |
| bbic_20d | -0.0291 | -0.21 | 3.4 | 布林带位置 |
| vpin_10 | -0.026 | -0.18 | 3.0 | 信息离散度 |
| vpin_20 | -0.022 | -0.17 | 2.5 | 信息离散度 |
| trix_15d | -0.018 | -0.15 | 2.0 | 三重指数均线 |

### 现状

- ✅ 价格动量 + VPIN 强信号
- ✅ 行业动量已实现 (industry_mom_20d/60d, industry_relative_strength, industry_rotation_signal)
- ✅ 资金流（mf_main_force / dt_/ block_*）已构建
- ⚠️ industry_* 因子评估失败（v4 脚本未输出），需修复评估管线
- ❌ **industry_l1_mom（L1 行业 31 个的截面动量）未开发**
- ❌ **行业动量 / 聪明钱 / 分析师预期需评估**

---

## 四、小盘暴露 — 详细结果

### Top 5 by |IR5d|

| 因子 | IC5d | IR5d | score | 含义 |
|------|-----:|-----:|------:|------|
| size / size_inv / size_rank / mcap / inv_mcap | +0.0455 | **+0.2777** | 7.2 | 规模 |
| size_sq / size_cubed / size_non_linear | +0.0455 | +0.2777 | 7.2 | 非线性规模 |
| micro_cap | — | — | — | 10% 分位 |

### 现状

- ✅ **完全覆盖** — 不需要补充
- ✅ SMB 因子 v4 验证大盘优于小盘 (2026-04-01 起小盘普跌)
- ⚠️ 跨维因子 small_lowvol / small_quality / small_value 已合成但未评估

---

## 五、短线题材 — 详细结果

### Top 8 by |IR5d|

| 因子 | IC5d | IR5d | score | 含义 |
|------|-----:|-----:|------:|------|
| baker_wurgler_index | -0.0666 | **-0.8501** | 19.2 | ★ 综合情绪 |
| concept_heat / concept_heat_rank | +0.0628 | +0.3630 | 10.0 | 换手率 |
| limit_up_5d_streak | -0.0448 | -0.4837 | 9.6 | 连板强度 |
| limit_up_3d_streak | -0.0348 | -0.4193 | 7.0 | 连板强度 |
| CMF_20 | -0.0348 | -0.3386 | 5.6 | 资金流量 |
| limit_up_2d_streak | -0.0284 | -0.3817 | 5.1 | 连板强度 |
| limit_down_5d_streak | -0.0239 | -0.2904 | 4.9 | 跌停强度 |

### 现状

- ✅ baker_wurgler_index **是 120 因子中最强单因子** (IR5d=-0.85)
- ✅ 概念热度 / 涨停连板 / K线形态 / 资金博弈 / 情绪指标 / WVAD / OBV 均覆盖
- ✅ limit_seal_rate / limit_repeat_strength 已实现但评估失败
- ❌ **概念板块日线 (concept_daily) 缺失** → concept_mom 无法开发
- ❌ **theme_persistence / theme_sector_linkage 评估失败**

---

## 六、缺口矩阵

### 6.1 因子层缺口

| 缺失因子 | 维度 | 阻塞原因 | 解决路径 |
|----------|------|----------|----------|
| `defense_composite_score` | 防御 | 因子层未实现 | Phase 0 |
| `quality_*` 套件 (28 个) | 防御 | `fina_indicator` 缺 | Phase 1 |
| `dividend_payable` 系列 | 防御 | 分红派现历史缺 | Phase 2 |
| `industry_l1_mom_20d` | Alpha | L1 映射未做截面动量 | Phase 0 |
| `concept_mom_20d` | 题材 | 概念板块日线缺 | Phase 1 |
| `theme_momentum_persistence` | 题材 | 因子未实现 | Phase 0 |
| `evaluator_*` 集成 | 全部 | 评估未跑 | Phase 0 |
| 修复 `industry_*` 评估 | Alpha | 评估脚本过滤 | Phase 0 |
| 修复 `limit_*` 评估 | 题材 | 评估脚本过滤 | Phase 0 |

### 6.2 数据层缺口

| 缺失数据 | 维度 | 解决路径 |
|----------|------|----------|
| `industry_daily` 55d 滞后 | Alpha | Phase 1 补 |
| `north_holdings` 92d 滞后 | Alpha | Phase 1 补 |
| `money_flow` 54d 滞后 | Alpha | Phase 1 补 |
| `limit_up_pool/down` 22d 滞后 | 题材 | Phase 1 补 |
| `concept_list` + `concept_member` | 题材 | Phase 1 下载 |
| `fina_indicator` (top500) | 防御 | Phase 1 Tushare |
| 三大报表 (top500) | 防御 | Phase 1 Tushare |
| `dividend_payable` 历史 | 防御 | Phase 2 cninfo |

### 6.3 评估层缺口

- Evaluator 集成（`analysis_v2/evaluation/Evaluator`）未在 v4 中使用
- 修复 industry_relative_strength / limit_seal_rate 等"实现但未评估"因子
- 加 Group analysis / FDR / Overfitting 报告

---

## 七、v3 → v4 → v5 路线

```
v3 (2026-06-30 14:18)  279 因子 — industry bug 阻断（仅 6 stocks）
v4 (2026-06-30 22:38)  120 因子 — 修复 industry / dividend / baker_wurgler
v5 (计划)              150+ 因子 — 修复未评估的 + Evaluator 集成
v6 (Phase 1 后)        200+ 因子 — Quality 子维度全激活 + concept_mom
v7 (Phase 2 后)        220+ 因子 — Dividend 维度激活
```

---

## 八、关键发现

1. **baker_wurgler_index 是当前最强单因子** (IR5d=-0.85)
   - 综合 turnover (rank) + dividend_yield (rank) 的 9-month 复合
   - 在 2025-09-01 → 2026-06-30 窗口里单调占优
   - 解释: 散户集中入场 → 后续反转

2. **价格动量全维度反向** (IC5d<0)
   - 这是 2026-04-01 起的 regime 特征:
     - 高动量 = 科技龙头 = 已经大涨
     - 后续小盘普跌 (SMB regime 切换)
   - 不代表动量因子失效，是窗口特异性

3. **value 类因子稳定反向** (IC5d<0)
   - 与"高估值科技龙头"继续涨一致
   - PE/PB 低的传统价值股跑输

4. **SMB 反向** (IC5d=+0.046 for size)
   - 大盘优于小盘 (与"小票普跌"一致)
   - 这是 2026-Q2 的 regime 特异性

5. **防御底仓的"分红"子维度弱** (dividend_yield IC5d=-0.055, IR5d=-0.30)
   - 弱但稳定
   - 真正的 `dividend_consistency_3y` / `dividend_coverage` 缺数据
   - 国九条 (guotiao_div_lowvol) 已实现, 排名一般

---

## 九、Top 3 因子投资应用

| 因子 | 含义 | 用途 | 备注 |
|------|------|------|------|
| baker_wurgler_index | 散户情绪反转 | 反向择时 | 9m IR=-0.85 |
| value_pb_inv | 便宜 | 防御底仓 | 持续有效 |
| volatility_10_inv | 低波 | 防御底仓 | regime 依赖 |

---

## 十、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-06-29 | 初版 |
| v2.0 | 2026-06-30 | 加入 11 维度分类 |
| v3.0 | 2026-06-30 | 升级 15 维度（不含本文档）|
| **v4.0** | **2026-07-01** | **修复 industry bug + 加入 dividend / baker_wurgler** |
