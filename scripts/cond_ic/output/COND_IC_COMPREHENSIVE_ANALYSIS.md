# cond_ic 全量分析报告（更新版）

> **⚠️ DEPRECATED（2026-07-26）—— 文中绝大多数数字来自同期 IC 伪影，请勿引用**
>
> 本文 §"最稳定条件信号" 表与 §"维度效能排名" 全部基于 `cond_ic_v1_full.csv`，
> 而 v1 用的是**同期 IC**（factor(t) vs 当日收益），对 prod_* / dt_* / boll_pct_b 等
> 含当日价的因子会大幅虚高（v1 max |IC|=0.881，v2 修正后 max |IC|=0.137）。
>
> 已验证错误示例：
> - §"最稳定条件信号" 表 `prod_vwap_deviation_decay IC=-0.27` → 文档值既不对 v1 (-0.299) 也不对 v2 (+0.033)
> - §"维度效能排名" 7 个 slicer (price_band/listing_age/industry_l1/cap_q4/_GLOBAL_) 全部不在 v2 中
>   （v2 只保留 market_cap_q5 / pb_q5 / turn_30d_q5 / vol_60d_q5）
> - `dt_strength × market_cap_q5/Q1 IC=+0.35 IR=4.34 n_dates=5` 在 v2 中无对应行（n=5 是同期 IC
>   在 mc_q5 早期覆盖仅 5 天时的小样本尖刺）
>
> 权威结果请用 `COND_IC_V2_4DIM_FINDINGS.md` + `cond_ic_v2_4dim.csv`（前瞻 1 日 IC 口径，已修正）。
>
> 历史价值：Fix 1 / Fix 2 / Fix 3 章节记录了 FactorCache 的三处真实修复（daily_returns 列、列索引、
> 财务因子 pub_date fallback），与 IC 口径无关，仍可参考。

## 已定位并修复的问题

### Fix 1: daily_returns() 只有 9 天数据 ✅ (P0)

| | 修复前 | 修复后 |
|---|---|---|
| 覆盖天数 | **9 天** | **135 天+** |
| NaN 比例 | ~100% | **2%** |
| 根因 | `stock_daily` 多数据源(akshare/tushare) schema 不一致；`change_pct` 列只存在于 12/3290 个分区 |
| 修复 | 缺少 `change_pct` 时用 `close` + `pre_close` 计算：`(close-pre_close)/pre_close*100` |
| 文件 | `analysis_v2/core/factor_cache.py` |

### Fix 2: FactorCache.get() 极慢 ✅ (P1)

| | 修复前 | 修复后 |
|---|---|---|
| get() 单因子 | **5-15s** | **2.5-5s** (2-3x) |
| with_returns(2因子) | **~28s** | **~4.4s** (6x) |
| 根因 | `_load_date_parquet` 每 get() 扫描 242 天 × 12 parquet = 2904 次 schema 读取 |
| 修复 | 列名→文件类型索引 `_column_file_index`，首次构建后复用，schema 扫描从 12→1-2 文件/天 |
| 文件 | `analysis_v2/core/factor_cache.py` |

### Fix 3: 财务因子 API 修复 ✅ (P1, by previous handoff)

| | 修复内容 |
|---|---|
| `_data_loaders.py` | `pub_date` 全 NaT 时 fallback 到 `reset_index` + 从索引提取日期 |
| `_panel_ctx.py` | 别名映射：`balance_`/`income_`/`cf_` 前缀 → 裸名 |
| `pipeline.py` | `symbols=None`→从 `all_symbols.txt` 自动加载 |
| **状态** | 43 个文件已修改但 **未提交** |

## 定位但待处理的问题

### Issue A: 财务因子缓存质量 (P1)

- 2179 个 `factors_financial.parquet` 文件
- 2017-2021: ~33% 列有数据（88/255列）
- 2024: ~11% 列有数据（20/182列）
- 根因：Pipeline 与 API 计算路径不统一
- 解决方案：需重跑 Pipeline 生成全量财务因子

### Issue B: 21 个 v1 因子曾在 v2 缺失 → ✅ 已恢复

- `aroon_down/up_25`, `bbic`, `bear_power`, `cci_*`, `cr_20`, `factor_momentum` 等
- 全都在 FactorCache 中可用 ✅
- cond_ic 复跑将自动包含

### Issue C: 计算型因子不在列索引中 (Minor)

- `dt_net_amount`, `dt_strength` 等 defense_event 因子是计算型（FactorRegistry 注册），不在 parquet 缓存中
- `factors_defense_event.parquet` 仅 2026 年有数据
- 列索引找不到它们会 fallback 到全扫描，不影响功能

### Issue D: _ohlcv_fallback 未实现

```python
def _ohlcv_fallback(self, name, start, end):
    return None  # ← 暂未实现
```

某些未缓存的因子（如 `dt_net_amount`）通过此方法计算，但目前是 no-op。

## cond_ic v2 扫描核心规律

### 最稳定条件信号 (FDR 显著 + IR 高)

| 因子 | 最优切片 | IC | IR | 年年有效 |
|------|---------|-----|------|---------|
| emac_26 | 最低换手率 Q1 | -0.137 | -0.95 | ✅ |
| mac20 | 最低换手率 Q1 | -0.137 | -0.92 | ✅ |
| prod_vwap_deviation_decay | 全局 | -0.27 | -2.19 | ✅ |
| dt_net_amount | 高 PB | +0.05 | +0.82 | ✅ |
| mom20 | 低 PB | +0.095 | +0.64 | ✅ |

### 维度效能排名 (FDR 显著率)

1. **股价带** 85.0% — 投资者结构代理
2. **上市年限** 78.9% — 信息成熟度
3. **换手率** 77.8% — 条件提升率最高(71.3%)
4. **PB** 73.1%
5. **市值** 70.0%
6. **行业** 64.7%
7. **波动率** 54.8%

## 当前代码修改状态

```bash
git diff --stat  # 41 files changed, +1976/-706
```

| 类别 | 文件 | 说明 | 应提交? |
|------|------|------|---------|
| FactorCache | `factor_cache.py` | **daily_returns + 列索引** | ✅ |
| 财务因子 | `_data_loaders.py` | pub_date fallback | ✅ |
| 别名映射 | `_panel_ctx.py` | fin() 裸名映射 | ✅ |
| Pipeline | `pipeline.py` | symbols=None | ✅ |
| Pipeline helpers | `_pipeline_helpers.py` | auto-load symbols | ✅ |
| 测试 | 多个 test_*.py | handoff 的测试用例 | ✅ |
| 脚本 | 多个 scripts/ 文件 | 调试/工具脚本 | 视情况 |

## 下一步

1. **提交当前修改** — 41 个文件，包括我的修复 + handoff 的财务因子 fix
2. **重跑 cond_ic v3** — 用 `2024-01-01 ~ 2026-07-23` 全日期，覆盖所有 1223 因子
3. **财务因子 Pipeline 重算** — 统一计算路径，解决缓存质量问题
4. **`_ohlcv_fallback` 实现** — 让计算型因子从行情数据实时计算

---

*报告更新: 2026-07-25 14:50*
*修复文件: analysis_v2/core/factor_cache.py*
*未提交: 41 文件，含财务因子 API 修复*
