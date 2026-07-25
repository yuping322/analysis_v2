# 条件 IC 全量诊断报告

**生成**: 2026-07-25  
**数据窗口**: 2024-01-01 ~ 2026-07-01  
**总可用因子**: 1281

---

## 1. 已运行的情况

### 1.1 v1 全量 (explorer.py)
- **108 因子** × **8 维** × ~61 切片 = **6696 条** ✅
- Class C (抗周期): 70 因子
- Class B (条件信号): 33 因子
- Class A (全局弱): 3 因子
- GRAY (噪声): 14 因子
- D (周期失效): 0 因子
- 输出: `cond_ic_v1_full.csv`, `validators_v1.csv`, `robust_score_v1.csv`, `comprehensive_v1.md`

### 1.2 v2 4维 (explorer_v2.py)
- ~108 因子 × 4 维 × 5 切片 = **1696 条** ✅
- 增加: 逐年IC, IC衰减比, 月度趋势
- 输出: `cond_ic_v2_4dim.csv`

### 1.3 v2 抗周期全量 (robust_score.py --full)
- **290 因子** ✅ (v1 108 + 新增 182)
- w=20/40/60 三级窗口
- `robust_score_v2_full.csv`

### 1.4 验证器 (validators_v*.py)
- **v1**: 6588 条 FDR+Bootstrap+稳定性验证 ✅
- **v2**: 50 条关键截面验证 ✅

### 1.5 模式发现 (discover_patterns.py)
- 热力图、稳定模式、选股信号 全部完成 ✅
- 输出: `patterns_factor_heatmap.csv`, `patterns_stable.csv`, `patterns_long_top50.csv`

### 1.6 财务因子 (cond_fundamental/)
- 55 财务因子 ⚠️ **大部分数据缺失**
- `cond_financial_full.csv`: 1080 行
- 财务因子数据覆盖率仅 13%-47% (大面积NaN)

---

## 2. 数据质量诊断

### 2.1 因子缓存文件状态

| 项目 | 状况 |
|------|------|
| 可用因子总数 | 1281 |
| v1 跑过 | 108 (8.4%) |
| v2 跑过 | 290 (22.6%) |
| **从未测试** | **991 (77.4%)** |
| factors_financial.parquet 文件数 | 2101 (每日) |
| **factors_financial 全NaN列比例** | **68% (183/269)** |
| consolidated_v3 | **0 个文件 (空目录)** |
| factors_defense_sector | **100% NaN** |

### 2.2 核心行情数据完整性

| 表 | 字段 | 覆盖率 | 来源 |
|------|------|--------|------|
| stock_valuation | pb_ratio | **99.2%** ✅ | daily_basic → stock_valuation |
| stock_valuation | pe_ratio | **72.1%** ✅ | daily_basic → stock_valuation |
| stock_valuation | market_cap | **100%** ✅ | daily_basic → stock_valuation |
| stock_valuation | dv_ratio | **68.2%** ⚠️ | 已 backfill，残余NaN = tushare下限 |
| stock_valuation | pe_ttm | **0%** ❌ | schema存在但无数据 |
| daily_basic | pb | 99.2% ✅ | 原始源 |
| daily_basic | pe_ttm | 72.2% ✅ | 原始源 |
| daily_basic | total_mv | 100% ✅ | 原始源 |

### 2.3 三类核心数据问题

**问题 A — factors_financial 68% 列全 NaN**:
- ROA1/ROA2: 35.7% ~ 40.7% 覆盖率
- YoY 成长因子: 13% ~ 46%
- ROE: 全NaN
- EPS: 全NaN
- root cause: factor_batch 的 `_phase_compute.py` 财务计算管线**从未真正运行过**；`backfill_slow_factors()` 只做 ffill 不做计算

**问题 B — consolidated_v3 空目录**:
- 合井脚本 `analysis_v2/factor_batch/consolidation/merge.py` 从未执行
- 即使跑, 68%NaN列也会导致合并结果不可用

**问题 C — pe_ttm (stock_valuation) 0% 数据**:
- schema 有 pe_ttm 字段但 daily_basic 写入时列名映射缺失
- 实际 daily_basic 有 pe_ttm 数据 72.2%

---

## 3. 短期运行测试 (计划)

建议直接在 explorer.py 框架下跑 16 个抽样因子验证通道完整性:

| 因子 | 类别 | 期望状态 |
|------|------|---------|
| cr_20 | 技术 | v1通过 |
| bear_power | TA | v1通过 |
| dt_strength | 资金流 | v1通过 |
| boll_pct_b | 布林带 | v1通过 |
| pb_ratio | 估值 | stock_valuation 99% |
| market_cap | 市值 | stock_valuation 100% |
| pe_ratio | 估值 | stock_valuation 72% |
| prod_close_std | prod量价 | v2通过 |
| prod_amt_std | prod量价 | v2通过 |
| cross_asset_momentum | 跨资产 | 未测试 |
| cycle_phase | 周期 | 未测试 |
| kdj | 超买超卖 | 未测试 |
| price_1w | 周价格 | 未测试 |
| cci_88 | 动量 | v2通过 |
| bsp | 资金流 | v2通过 |

---

## 4. 发现的规律总结

### 从 v1 结果提取的核心规律

**最稳定因子 (RobustScore > 0.86)**:
1. `prod_vwap_deviation_decay` (IC=-0.30, RS=0.91) — VWAP偏离均值回复
2. `prod_ret_vol_combo` (IC=-0.89, RS=0.90) — 量价组合反转
3. `dt_strength` (IC=+0.28, RS=0.89) — 聪明钱净流入
4. `dt_net_amount` (IC=+0.24, RS=0.89)
5. `prod_rel_volume_momentum` (IC=-0.20, RS=0.87)

**条件维度排名** (FDR显著率):
1. price_band (85.0%) — 股价作为投资者结构代理
2. listing_age (78.9%) — 信息成熟度代理
3. turn_30d_q5 (77.8%) — 流动性过滤器
4. pb_q5 (73.1%) — 增长/价值分类
5. market_cap_q5 (70.0%) — 规模效应
6. industry_l1 (64.7%) — 行业间定价差异
7. vol_60d_q5 (54.8%) — 情绪放大器

**换手率** 是条件提升率最高的维度 (71.3%)；**price_band** 是 FDR显著率最高的 (85.0%)。

---

## 5. 下一步建议

### P0 — 修复财务因子数据管道
```bash
# 检查 financial category 是否在 factor_batch config 中注册
uv run python -c "from analysis_v2.factor_batch.config import BACKFILL_CATEGORIES; print(BACKFILL_CATEGORIES)"
# 运行财务计算
uv run python -m analysis_v2.factor_batch --categories financial --mode full --start 2024-01-01 --end 2026-07-31
```

### P1 — 合并 consolidated_v3
```bash
uv run python -m analysis_v2.factor_batch.consolidation.merge \
  --factor-root data_cache/factors \
  --output-dir data_cache/factors/consolidated_v3 \
  --start-date 2024-01-01 --end-date 2026-07-31
```

### P2 — 扩展 cond_ic 到全量因子
按优先级分批:
1. **P2a** — 未测试但邻居因子已在 v1/v2 通过的类别 (corr_, boll, cci 变体等) → ~200 因子
2. **P2b** — prod_ 系列 (prod_fund, prod_amplitude 等) → ~50 因子
3. **P2c** — raw_ 系列 (raw_daily, raw_money, raw_valuation) → ~480 因子
4. **P2d** — 财务类 (等 P0 修复后) → ~100 因子

### P3 — 短期验证
```bash
uv run python3 scripts/cond_diag/short_run.py
```
用 16 个抽样因子跑全局IC + 前 3 个条件切片验证通道完整性。
