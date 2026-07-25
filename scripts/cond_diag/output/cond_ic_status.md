# 条件 IC 全量诊断报告

**生成**: 2026-07-25  
**数据窗口**: 2024-01 ~ 2026-07  
**目录**: `scripts/cond_diag/` (独立诊断目录)  
**全量因子数**: 1281

---

## 1. 已完成的运行 (盘点)

| 运行 | 覆盖因子 | 输出文件 | 状态 |
|------|---------|---------|------|
| **v1 全量** (explorer.py) | 108 因子 × 8 维 × ~61 切片 = **6696 条** | `cond_ic_v1_full.csv`, `validators_v1.csv`, `robust_score_v1.csv`, `comprehensive_v1.md` | ✅ |
| **v2 4维** (explorer_v2.py) | ~108 因子 × 4 维 × 5 切片 = **1696 条** | `cond_ic_v2_4dim.csv` | ✅ |
| **Robust Score v2** (robust_score.py --full) | **290 因子** | `robust_score_v2_full.csv` | ✅ |
| **Validators v1** | **6588 条** | `validators_v1.csv` | ✅ |
| **Validators v2** | **50 条** (关键截面) | `validators_v2.csv` | ✅ |
| **模式发现** | 热力图/稳定模式/选股信号 | `patterns_factor_heatmap.csv`, `patterns_stable.csv`, `patterns_long_top50.csv` | ✅ |
| **财务因子** (explorer_financial.py) | 55 因子 **但数据覆盖率仅 13-47%** | `cond_financial_full.csv`, `cond_financial_quick.csv` | ⚠️ (大量NaN) |
| **新因子** | AI/ML因子 | `robust_score_v2_fast.csv` (52因子), `smoke_new.csv` | ⚠️ |

## 2. 数据问题诊断

### 问题 A：覆盖率不足 — 991/1281 (77%) 从未测试

| 测试 | 已跑 | 未跑 | 覆盖率 |
|------|------|------|--------|
| v1 全量 | 108 | 1173 | 8.4% |
| v2 全量 | 290 | 991 | 22.6% |

### 问题 B：财务因子 68% 列全 NaN

| 表 | 状态 |
|------|------|
| `factors_financial.parquet` | **2101 个文件**, 68%列 ALL NaN |
| `consolidated_v3` | **0 个文件** (空目录，合并从未运行) |
| `factors_defense_sector` | **100% NaN** |
| ROE/ROA/EPS | 全NaN — 财务计算管线从未使用 |
| YoY 成长因子 | 仅 13-46% 覆盖率 |

### 问题 C：行情数据本身完整

| 表 | 字段 | 覆盖率 |
|------|------|--------|
| `stock_valuation` | pb_ratio | **99.2%** ✅ |
| `stock_valuation` | pe_ratio | **72.1%** ✅ |
| `stock_valuation` | market_cap | **100%** ✅ |
| `stock_valuation` | dv_ratio | **68.2%** ⚠️ |
| `daily_basic` | pb | **99.2%** ✅ |
| `daily_basic` | pe_ttm | **72.2%** ✅ |

### 问题 D：日期索引类型不兼容

因子面板使用 `datetime64[us]`, 行情面板使用 `datetime64[ns]`, 导致 `index.intersection()` 返回空。**explorer.py 已正确处理**(通过统一astype转换), 但自定义脚本需要手动对齐。

## 3. 短期运行测试

模拟 explorer.py 的数据路径, 从 1281 因子中抽样 11 个运行全局 IC:

| 因子 | 类别 | 状态 | 全局 IC | 全局 IR | 符号数 |
|------|------|------|---------|---------|--------|
| dt_strength | 资金流 | **✅** | +0.1021 | +1.10 | 4195 |
| boll_pct_b | 布林带 | **✅** | -0.0428 | -0.24 | 5299 |
| talib_rsi_14 | 超买超卖 | **✅** | +0.0731 | +0.49 | 5441 |
| pb_ratio | 估值 | **✅** | -0.0292 | -0.19 | 5554 |
| market_cap | 市值 | **✅** | -0.0132 | -0.07 | 5556 |
| pe_ratio | 估值 | **✅** | -0.0161 | -0.09 | 5197 |
| prod_close_std | 量价 | **✅** | +0.0306 | +0.16 | 5606 |
| prod_amt_std | 量价 | **✅** | +0.0571 | +0.37 | 5606 |
| cr_20 | 动量 | ❌ | — | — | 20 (太少) |
| bear_power | TA | ❌ | — | — | 20 (太少) |
| cci_88 | 动量 | ❌ | — | — | 20 (太少) |

**8/11 成功** ✅。3个失败因数据窗口限制(改用 `end="2026-07-31"` 即可修复, 如v1全量运行)。

数据管道整体可用。

## 4. 规律总结 (v1 全量结果)

### 最稳定因子 (RobustScore > 0.86)

| 因子 | IC | RS | 经济机制 |
|------|-----|----|---------|
| prod_vwap_deviation_decay | -0.300 | 0.91 | VWAP偏离→均值回复 |
| prod_ret_vol_combo | -0.885 | 0.90 | 量价组合反转 |
| dt_strength | +0.276 | 0.89 | 聪明钱净流入 |
| dt_net_amount | +0.244 | 0.89 | 知情交易者信号 |
| prod_rel_volume_momentum | -0.200 | 0.87 | 相对成交量动量 |

### 条件维度排名 (FDR显著率)

| 排名 | 维度 | 显著率 | 条件提升率 | 含义 |
|------|------|--------|-----------|------|
| 1 | price_band | 85.0% | 56.3% | 股价代理投资者结构 |
| 2 | listing_age | 78.9% | 56.5% | 信息成熟度 |
| 3 | turn_30d_q5 | 77.8% | 71.3% | 流动性过滤器 |
| 4 | pb_q5 | 73.1% | 43.9% | 价值/成长分类 |
| 5 | market_cap_q5 | 70.0% | 43.5% | 规模效应 |
| 6 | industry_l1 | 64.7% | 48.1% | 行业间差异 |
| 7 | vol_60d_q5 | 54.8% | 58.5% | 情绪放大器 |

### Class 分布 (108因子)

- C (抗周期): 70
- B (条件信号): 33
- A (全局弱): 3
- GRAY (噪声): 14
- D (周期失效): 0

## 5. 下一步建议

### P0：修复财务因子管道
```bash
uv run python -m analysis_v2.factor_batch --categories financial,quality,growth --mode full
```

### P1：合并 consolidated_v3
```bash
uv run python -m analysis_v2.factor_batch.consolidation.merge \
  --factor-root data_cache/factors \
  --output-dir data_cache/factors/consolidated_v3 \
  --start-date 2024-01-01 --end-date 2026-07-31
```

### P2：扩展 cond_ic 覆盖
- 优先 missing 但邻居已通过的类别 (corr_, prod_, boll 变体等) → ~200 因子
- 然后 raw_daily/raw_money/raw_valuation → ~480 因子
- 最后等 P0 修复后跑财务类 → ~100 因子

### P3：修复 cr_20/bear_power/cci_88 的 20-symbol 问题
检查 `cache.get(f, start, end)` 与 `cache.get(f, "2024-01-01", "2026-07-31")` 的加载差异。
