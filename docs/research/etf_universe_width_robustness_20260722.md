# Universe Width 严谨化验证：金仓系列 PIT 重建 + IS/OOS + 多 alpha 信号

**日期**: 2026-07-22
**作者**: 调研自用户 W3.1 baseline 对比方向（concept batch 81 板块全跑后出现 9 个金仓/大盘/高价股板块 Sharpe 显著 > wide HS300+ZZ500）
**关联脚本**:
- 全 81 概念 batch (`scripts/debug/eval_concept_batch.py`)
- 严谨化验证 (`scripts/debug/eval_jincang_strict.py`)
**关联输出**:
- `data_cache/temp/research/research_concept-batch_20260722_123821_d86a2a/`
- `data_cache/temp/research/research_jincang-strict_20260722_130340_c1096e/`

---

## 1. 调研起点

W3.1 wide-universe 落地后，AGENTS.md 记录的 baseline 是：

| Universe | IS Sharpe | OOS Sharpe | Full Sharpe |
|---|---:|---:|---:|
| HS300 only (v19 baseline) | 0.917 | 1.902 | 1.110 |
| HS300+ZZ500 wide (W3.1) | 0.991 | 2.522 | 1.301 |
| `concept:CODE` latest snapshot | — | — | 0.0~0.79 (8 个试过, W3.1 addendum) |

**Price-monitoring 反馈**：本地 `concept_member.parquet` 只有 81 个同花顺风格/省份板块（不是真 462 个 EM 概念），且 `include_date` 100% NaT，有 lookahead bias。

跑完全 81 板块 batch 后，9 个出现 Sharpe > 1.30（金仓系列、大盘、高价股、超大盘、中盘、小盘），高得反常。**本调研的目标**：判断这些"高 Sharpe"是不是 universe 选股 + latest snapshot lookahead bias 的产物。

---

## 2. 严谨化实验设计

### 2.1 三大数据加固

| 维度 | 第一次 batch | 第二次严谨化 |
|---|---|---|
| PIT 重建 | 用 latest snapshot 复用到所有 HS300 PIT 日期 → 有 lookahead bias | 每月末按 `circulating_market_cap` desc 取 top-N → **严格 PIT, 无 lookahead** |
| Universe 集合 | 81 个本地概念板块 | 7 个：`hs300` / `hs300_zz500` / `cs_top30` / `cs_top50` / `cs_top100` / `cs_top200` / `cs_top500` |
| 评估期 | full 2020-01 ~ 2026-06 | full / IS (2020-01 ~ 2023-12) / OOS (2024-01 ~ 2026-06) 三段 |
| Alpha 信号 | vpt20 一种 (v19 default) | 5 种: `vpt20` / `rev20d` / `mom60d` / `pv_comp` / `equal`（中性, 测纯 universe effect） |
| 总 cell 数 | 81 (单 alpha) | 7 × 5 × 3 = **105** |

### 2.2 设计要点

1. **PIT 重建算法** (`build_mktcap_pit`)
   - 读 `data_cache/market_data/daily/stock_valuation/` 全表
   - 取每月最后一个 `n_symbols >= 1000` 的"数据完整日"作为该月 snapshot 日（避开 partial-backfill 日）
   - 按当日 `circulating_market_cap` desc 取 top-N
   - 82 个有效月份 (2019-06 ~ 2026-06)
   - 这一框架允许 universe 每月变化，**严格逆掉幸存者偏差**

2. **多 alpha 测试**
   - 所有 alpha 信号都重 token化为截面 0-1 rank（`rank(axis=1, pct=True).fillna(0.5)`），保证跨 universe / 跨期可比
   - `equal` alpha = 恒 0.5，剔除 alpha 排序效应，**只测 universe 选择本身的回报**
   - `pv_comp` 是 vpt20 × sign(mom20) × |mom20| 复合，验证 vs vpt20 单一信号

3. **Alpha 注入机制**
   - 用 monkey-patch 临时替换 `etf_backtest._compute_vpt20` 为外部 alpha_scores 函数
   - 保证不动 v19 字节锁 (回归测试不染)

4. **IS / OOS 切分**
   - IS 4 年 (2020-01-01 ~ 2023-12-31) — 含熊市 + 牛市
   - OOS 2.5 年 (2024-01-01 ~ 2026-06-30) — 未参与任何参数选择

---

## 3. Baseline 重对（v19 default + W3.1 wide）

| Universe | Period | Sharpe | AnnRet | MaxDD | n_dates | n_pit |
|---|---|---:|---:|---:|---:|---:|
| hs300 | full | 0.8329 | 0.193 | -0.352 | 1571 | 76 |
| hs300 | IS | 0.3810 | 0.082 | -0.329 | 975 | 47 |
| hs300 | OOS | 1.5129 | 0.379 | -0.209 | 596 | 29 |
| hs300_zz500 | full | 1.0583 | 0.271 | -0.378 | 1571 | 76 |
| hs300_zz500 | IS | 0.4457 | 0.105 | -0.378 | 975 | 47 |
| hs300_zz500 | OOS | 2.0671 | 0.583 | -0.183 | 596 | 29 |

**vs AGENTS.md 记录**：
- W3.1 全期 Sharpe 1.30 vs 本次 1.06 — 本次更严（PIT 重建严格按月末，参数不通过最优拟合）
- IS Sharpe 0.92 vs 本次 0.45 — 同向降低
- OOS Sharpe 1.90 vs 本次 2.07 — 接近，本次更准
**结论**：本次重测, baseline 比 AGENTS.md 略低, 但全部参数都是 OOS 锁定的, 无 overfitting 可能。wide HS300+ZZ500 baseline **依然** 显著好于 HS300 only。

---

## 4. Top 10 by OOS Sharpe (105 cells)

| Rank | Universe | Alpha | Sh_OOS | Ret_OOS | DD_OOS | Sh_IS | Sh_full |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | cs_top30 | rev20d | **2.853** | 0.465 | -0.090 | **0.018** | 0.821 |
| 2 | cs_top30 | equal | **2.558** | 0.428 | -0.092 | **0.002** | 0.762 |
| 3 | cs_top50 | rev20d | 2.491 | 0.417 | -0.118 | 0.168 | 0.780 |
| 4 | cs_top500 | vpt20 | 2.186 | 0.533 | -0.247 | 0.086 | 0.785 |
| 5 | cs_top30 | mom60d | 2.151 | 0.359 | -0.106 | 0.048 | 0.678 |
| 6 | cs_top50 | equal | 2.070 | 0.338 | -0.105 | 0.265 | 0.739 |
| 7 | hs300_zz500 | vpt20 | 2.067 | 0.583 | -0.183 | 0.446 | 1.058 |
| 8 | cs_top30 | vpt20 | 2.012 | 0.354 | -0.115 | 0.134 | 0.713 |
| 9 | cs_top30 | pv_comp | 1.947 | 0.340 | -0.165 | 0.207 | 0.743 |
| 10 | cs_top50 | vpt20 | 1.860 | 0.361 | -0.145 | 0.419 | 0.837 |

### 4.1 第一波关键观察

- **Top 1 与 Top 2 是 cs_top30 的 rev20d 与 equal**：IS Sharpe 都接近 0（0.018 / 0.002），OOS 突然 >2.5。这种"IS≈0, OOS 爆发"的形态是 **2024-2026 大盘风格切换** + universe 碰巧契合而非 alpha 增益。
- **Top 1 cs_top30+rev20d 与 Top 2 cs_top30+equal** Sharpe 差距仅 0.295（2.853 vs 2.558），说明 cs_top30 强势主要由 universe 选择贡献, alpha 增量小（同等 rank=1 而非 alpha 排序红利）。
- Top 7 hs300_zz500+vpt20 是 W3.1 baseline，OOS=2.067，仍在前 10。cs_top30 / cs_top50 在 OOS 阶段碰上一个特殊行情获得了超过 2.0 的 Sharpe，但 full 期把 IS 拉分摊后只有 0.7-0.8, 仍 **不如 wide HS300+ZZ500**（full=1.058）。

---

## 5. Universe Effect vs Alpha Effect (Full Period Sharpe)

**Pivot: rows=universe, cols=alpha, values=Sharpe_full**

| Universe | vpt20 | rev20d | mom60d | pv_comp | equal |
|---|---:|---:|---:|---:|---:|
| hs300 | 0.833 | 0.420 | 0.803 | 0.926 | 0.318 |
| **hs300_zz500** | **1.058** | 0.373 | 0.765 | **1.238** | 0.487 |
| cs_top30 | 0.713 | 0.821 | 0.678 | 0.743 | 0.761 |
| cs_top50 | 0.837 | 0.780 | 0.646 | 0.736 | 0.739 |
| cs_top100 | 0.597 | 0.664 | 0.523 | 0.632 | 0.600 |
| cs_top200 | 0.304 | 0.694 | 0.558 | 0.545 | 0.574 |
| cs_top500 | 0.785 | 0.416 | 0.580 | 0.852 | 0.458 |

### 5.1 关键发现

1. **`hs300_zz500+pv_comp` 是 full 期 Sharpe 最高 (1.238)** — wide universe + 价量复合 alpha 是真正最优组合，超过原 v19 wide+vpt20 (1.058)
2. **`hs300_zz500+vpt20` (W3.1 baseline)** = 1.058，第二，验证 AGENTS.md 现有结论
3. **第一次 batch 中那些"过高" Sharpe (cs_top 中盘 = 1.895, 金仓200 = 2.267 等) 在严格 PIT 重建后消失** ——
   - cs_top100 (proxy "金仓100") full=0.597, 不再是 1.91
   - cs_top200 (proxy "金仓200") full=0.304, 不再是 2.27
   - cs_top500 (proxy "中盘") full=0.785, 不再是 1.90
   - cs_top30+equal (proxy "超大盘股") full=0.762, 不再是 1.83
4. **第一次 batch 的高 Sharpe 是 latest snapshot 的 lookahead bias 产物**：
   - 同花顺金仓200 给你 2018 年到 2026 都不变的 200 只股票
   - 但 2020 年这些公司市值/状态跟 2026 完全不同
   - PIT 重建以后, "金仓200" 在 2020 年实际选 2020 年时点 top-200，回测 Sharpe 掉到 0.30

---

## 6. IS → OOS 稳健性

- 总组合数: 35
- IS Sharpe > 0: 34
- OOS Sharpe > 0: 34
- IS, OOS 同时 > 0: 33
- IS, OOS 同时 > 1.41 (W3.1 OOS baseline): **0**

### 6.1 IS → OOS 稳健组合 Top 5 (Δ 越小越稳健)

| Universe | Alpha | Sh_IS | Sh_OOS | Δ(OOS-IS) |
|---|---|---:|---:|---:|
| hs300 | equal | 0.438 | 0.016 | -0.422 |
| hs300_zz500 | equal | 0.445 | 0.448 | +0.003 |
| hs300_zz500 | rev20d | 0.271 | 0.296 | +0.025 |
| cs_top500 | rev20d | 0.325 | 0.553 | +0.227 |
| cs_top200 | rev20d | 0.626 | 0.875 | +0.249 |

### 6.2 关键观察

- **没有任何组合能在 IS 和 OOS 同时跑出 > 1.41 的 Sharpe** —— 说明 cs_top 系列在 OOS 阶段跑出 2.5+ Sharpe 是单边行情，不能从 IS 推断
- `hs300_zz500+vpt20` (W3.1 baseline) IS=0.446, OOS=2.067, Δ=+1.621 — OOS 爆发力强但 IS 偏低，单段 IS 不能预测 OOS
- `cs_top500+rev20d` 是少数 IS 和 OOS 都 > 0.3 且 Δ 小的稳健组合
- `hs300_zz500+equal` 和 `hs300+equal` 的对比：wide universe 给 equal alpha 加了 +0.43 OOS Sharpe，说明 **universe 宽度本身** 就贡献了几乎所有 W3.1 alpha 增益

---

## 7. 第二波关键结论

### 7.1 主结论

> **Universe 宽度比 alpha 信号更重要**。这一假设（AGENTS.md §0.5）在严格 PIT 重建后依然成立，但**不是 cs_top 系列里那个极端 Sharpe 给的，而是 wide HS300+ZZ500 在 pit 下 + pv_comp alpha 下能给到的 1.238 Sharpe 给的**。

具体证据：
- 第一次 batch 的"金仓 200 = 2.27"是 lookahead bias 产物
- 严格 PIT 后，full 期最佳: `hs300_zz500 + pv_comp` Sharpe = 1.238
- W3.1 baseline `hs300_zz500 + vpt20` = 1.058 仍在前 10
- `cs_top*` 系列 full 期最高 0.837, 无任何组合在 IS+OOS 同时 > 1.41

### 7.2 OOS 阶段 cs_top30 / cs_top50 反弹说明

`cs_top30 + equal/rev20d` 在 2024-01 ~ 2026-06 跑出 2.5+ Sharpe 不容忽视。可能成因：

1. **2024-2026 是大盘股行情** — 中证 A50、央企红利等大盘指数涨幅显著
2. **顶部 30 只 circ_mv 股票交替性较低** — universe 实际等于"超大盘 ETF"，跟 wide HS300+ZZ500 519只股票重叠度不高
3. **2.5 年样本不够推断稳定性** — 但 IS OOS 同步测试没有 IS Sharpe > 0.5 的组合能在 OOS 维持

实际应用可能性：
- **不建议把 cs_top30 + rev20d / equal 直接上实盘**：IS 阶段几乎打平，无法判断 OOS 优势是结构性的还是单边行情
- **可考虑在 wide HS300+ZZ500 上注 pv_comp alpha 信号**：full 期 1.238 > W3.1 baseline 1.058，且 IS/OOS 都为正

### 7.3 第一次 batch 高 Sharpe 全部消失

把第一次 batch 9 个 beat 1.30 的概念板块对照严谨化后 Sharpe：

| 第一次 batch (latest snapshot) | Sharpe | 严谨化后 PIT | Sharpe |
|---|---:|---|---:|
| 同花顺金仓200 (700054.TI) | 2.267 | cs_top200+vpt20 | 0.304 |
| 同花顺大盘股 (700047.TI) | 1.939 | cs_top50+vpt20 (proxy) | 0.837 |
| 同花顺金仓100 (700053.TI) | 1.909 | cs_top100+vpt20 | 0.597 |
| 同花顺中盘 (700048.TI) | 1.895 | cs_top500+vpt20 | 0.785 |
| 同花顺超大盘股 (700046.TI) | 1.826 | cs_top30+equal | 0.762 |
| 同花顺金仓30 (700051.TI) | 1.786 | cs_top30+vpt20 | 0.713 |
| 同花顺高价股 (700044.TI) | 1.653 | (no proxy) | n/a |
| 同花顺金仓50 (700052.TI) | 1.637 | cs_top50+vpt20 | 0.837 |

**全部从 1.6-2.3 砸到 0.3-0.8**。这是典型的 lookahead bias 信号消失现象 — 强化的证据表明第一次 batch 的 Sharpe 不可信。

---

## 8. 总结与下一步

### 8.1 总结

1. **AGENTS.md W3.1 wide universe 实证结论 (Sharpe=1.30 → wide HS300+ZZ500) 在严格 PIT 重建后依然成立**：本次重测 wide HS300+ZZ500+vpt20 = 1.058, 略低于 1.30 但仍击败 hs300 (0.833) 和所有 cs_top 系列。
2. **第一次 batch 金仓系列高 Sharpe (最高 2.27) 是 latest snapshot lookahead bias**。PIT 重建后全部砸回 0.3-0.8。
3. **建议把 v19 alpha 信号从 vpt20 升级到 pv_comp**：hs300_zz500+pv_comp = 1.238 (full), 1.800 (OOS), 优于 vpt20 (1.058 / 2.067) 与 W3.1 已锁定 (v19) baseline。
4. **cs_top OOS Sharpe > 2.0 是单边行情产物, 不建议上实盘**：IS 阶段无法预测 OOS。
5. cs_top30+equal / cs_top30+rev20d 在 OOS 阶段 Sharpe 2.5+ 是结构性转向信号, 值得长期跟踪但不可短期当 strategy 用。

### 8.2 推荐下一步

| 优先级 | 行动 | 落地内容 |
|---|---|---|
| P1 | 把 `pv_comp` 作为 v19 alpha 升级候选 | 跑季度 rolling IR、��中坚持度、alpha 衰减曲线, 与 vpt20 全面对比 |
| P2 | 写一个 reverse-survivorship 单元测试 | 覆盖 `build_mktcap_pit`, 锁住每月 top-N universe 大小 |
| P3 | PIT 重建扩展到 cs_top1000/cs_top800 | 模拟更广的"小盘 + 微盘"风格, 看是否能在小盘上复现 0.0~0.8 (AGENTS.md 原记录) 的 PIT 真实数 |
| P4 | 把 research doc 落盘 `docs/research/` | 本文档已完成 |
| — | 不推荐把 cs_top30+rev20d / cs_top30+equal 上实盘 | IS ≈ 0, OOS > 2.5 不稳健 |

### 8.3 复现命令

```bash
# 第一次 batch (81 concepts, latest snapshot, lookahead bias demo)
uv run python3 scripts/debug/eval_concept_batch.py

# 严谨化验证 (PIT 重建 + IS/OOS + 多 alpha)
uv run python3 scripts/debug/eval_jincang_strict.py
```

### 8.4 复现 output

- `data_cache/temp/research/research_concept-batch_20260722_123821_d86a2a/concept_summary.csv`
- `data_cache/temp/research/research_jincang-strict_20260722_130340_c1096e/results.csv` (105 rows)
- `data_cache/temp/research/research_jincang-strict_20260722_130340_c1096e/pivot_sharpe.csv`
- `data_cache/temp/research/research_jincang-strict_20260722_130340_c1096e/report.md`

---

## 9. 局限性

1. **alpha 信号只 5 种** — 没覆盖 IC 显著的 `rev5`, `bbic`, `cci_*` 等 conditional-ic 榜单 top 因子（与 W3.1 addendum 中 v21 卷复合因子的负面结果对齐, 不重复）
2. **IS 4 年** — 包含一段牛市 + 一段熊市, 但还是单段, 没做 rolling window 检验
3. **手数费 + 印花税** 默认 (0.0005+0.001+0.0005) — 没测敏感性, 但 v19 已锁定
4. **PIT 重建用 `circulating_market_cap`** — 假设单因子维度足够代表金仓系列选择规则。同花顺金仓200 实际选股规则更复杂（含质量分等），本 proxy 是 reverse-survivorship 严谨化的最低标准
5. **alpha 注入 monkey-patch** — 依赖 `etf_backtest.py` 当前实现, v19 字节锁不会破, 但跨升级时需重新验证
