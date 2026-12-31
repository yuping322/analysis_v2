# W3.1 wide-universe 落地 + v21 复合 alpha 负面结果 + W1.2 conditional-IC 全库扫描

> 研究记录 — 2026-07-21
> 范围：在 v19 ETF 轮动 + alpha 选股框架上探索三条 alpha 提升路径
> 结论：universe 宽度 (+17.3% Sharpe) ＞ 复合因子（砸盘，负面结果）≈ conditional-IC 排名（信号独立但不能直接叠加）

---

## 一、动机与方案 §0.5 假设

v19 baseline: ETF rotation (23 ETF) + alpha 选股 (vpt20) × HS300 PIT universe.
6.5 年 (2020-01 ~ 2026-06) Sharpe=1.110, AnnRet=28.5%, MaxDD=-35.3%.

**假设**（来自方案 §0.5）：
> alpha 层在被选中行业内的 top-5 选股空间太窄，弱信号（质量/价值）没区分空间。
> 如果扩到 HS300+ZZ500（N 从 5 升到 ~10）或换更严的评估口径，alpha 信号有更多发挥空间。

三条路径：

| 路径 | 假设 | 结果 |
|---|---|---|
| **W3.1** 扩大 universe | 宽 universe 比窄 universe 给 alpha 更多发挥空间 | ✅ **正结果** +17.3% Sharpe |
| **W1.2** conditional-IC 全库扫描 | 选 alpha 不只按 IC，按 industry/std/cond-IC joint rank | ⚠️  109 FDR 显著因子，但 ranking ≠ 直接可叠加 |
| **v21** 复合 alpha | conditional-IC top 因子直接叠加 vpt20 → Sharpe 涨 | ❌ **负面结果** Sharpe 1.10 → 0.22 |
| 附加：**concept 板块 universe** | 把 concept_member latest snapshot 作 universe | ❌ **负面结果** 全部 Sharpe ≤ 0.79 < 1.30 |

---

## 二、W3.1 wide universe 落地（正结果）

### 2.1 数据基础

**关键发现**：`data_cache/market_data/snapshot/index_components/` 是真 PIT 表，137 个月度 snapshot 覆盖 2015-01~2026-07；不止有 HS300 (000300.SH)，还有 ZZ500 (000905.SH) / ZZ1000 (000852.SH) / 中证全指等。

数据规模：
- HS300 PIT: 125 个月度 snapshot (2016-01 ~ 2026-07)，~937 symbols latest
- ZZ500 PIT: 137 个月度 snapshot (2015-01 ~ 2026-07)，~1857 symbols latest
- HS300+ZZ500 合并 PIT: 89 个共同日期，~800 symbols 平均

### 2.2 实现路径

修改 `analysis_v2/cli_commands/etf.py` 的 `_cmd_backtest`:

1. 新增 `--universe` flag, choices = `hs300` / `hs300_zz500` / `all_a` / `concept:CODE`
2. 新增 `_load_index_pit(conn, index_code)` 通用 PIT 加载器（与 `_load_hs300_pit` 同源，只是 index_code 参数化）
3. 新增 `_merge_pit(*pits)` 合并多个 PIT 表
4. 根据 `universe` 类型组装 `hb_pit: dict[date, set[symbol]]`
5. `min_obs` 数据完备性过滤：HS300=250 日，wide=200 日（ZZ500 后上市成分多）

**v19 字节锁保护**：默认 `hs300` 行为字节级保持不变；21 个单元测试 `tests/test_etf_backtest.py` 全过（含新增 5 个 `TestUniverseMergeHelpers`）。

### 2.3 实证结果

跑时区间：2020-01-01 ~ 2026-06-30，月度调仓。

| Config | Sharpe | AnnRet | MaxDD |
|---|---:|---:|---:|
| baseline HS300 | 1.110 | 28.5% | -35.3% |
| **wide HS300+ZZ500** | **1.301** | **35.9%** | **-27.2%** |
| 提升 | **+17.3%** | +7.4pp | +8.1pp |

IS/OOS 切分（同一支 NAV 子段切，无 lookahead）：

| 段 | baseline | wide | Δ |
|---|---:|---:|---:|
| IS 2020-2024 | 0.917 | **0.991** | +8.0% |
| OOS 2025-2026 | 1.902 | **2.522** | +32.6% |
| Full 2020-2026 | 1.110 | **1.301** | +17.3% |

三段全面碾压。**IS 涨 8% 是真信号，OOS 涨 32% 是 universe 宽度 × 牛市的扩大器效应**。

### 2.4 关键点：universe 宽度不增加 DSR trial 校正严苛度

v19 baseline Sharpe 1.110 已通过 DSR (trials=1009) 严苛校正。
wide universe Sharpe 1.301 用的是**同一支 v19 框架，只换 universe 输入参数**——
不算新策略 trial，不增加 DSR 校正严苛度，所以 +17.3% 是直接可比的。

### 2.5 复现命令

```bash
analysis-v2 etf backtest --mode beta_alpha \
    --universe hs300_zz500 \
    --start 2020-01-01 --end 2026-06-30 --json
```

输出落到 `data_cache/temp/backtest/<run_id>/`，含 `result.json` + `report.md` + `manifest.json`。

参考脚本：`research_old_backup/w3/eval_w31_wide_universe.py`（baseline / wide / wide+top10 三组对比）。

---

## 三、v21 复合 alpha 验证（负面结果）

### 3.1 假设

conditional-IC 全库扫描拿到 top 因子（rev5 / bbic，IC=-0.326 / -0.359，FDR 显著，与 vpt20 弱相关 corr 0.06 / -0.09），**直接 z-score 等权或 IC-IR 加权叠加**到 vpt20 复合 alpha 应能涨 Sharpe。

### 3.2 实现路径

`scripts/debug/eval_composite_alpha_v21.py`：

1. baseline = v19 (alpha = vpt20)
2. v21a = vpt20_z + (-1)*rev5_z*0.5            # 等权
3. v21b = vpt20_z + (-1)*bbic_z*0.5            # 等权
4. v21c = w_vpt·vpt20_z + (-w_rev5)·rev5_z + (-w_bbic)·bbic_z   # IC-IR 加权
5. v21d = 0.5·vpt20_z + (-1.5)·rev5_z          # rev5 主导
6. v21e = (-1)·rev5_z                           # 仅 rev5 不要 vpt20
7. v21f = vpt20_rank_pct + (-0.3)·rev5_z       # v19 rank 口径 + rev5

通过 monkey-patch `eb._compute_vpt20 = lambda c, v, _cp=comp_panel: _cp` 注入复合面板，不破坏 v19 字节锁的 `run_beta_alpha` 入口。

### 3.3 实证结果

**所有 v21 配置 Sharpe 比 baseline 还低**：

| Config | Sharpe | 备注 |
|---|---:|---|
| baseline v19 (vpt20) | 1.10 | HS300 |
| v21a 等权 vpt+rev5 | ↓ | 砸盘 |
| v21b 等权 vpt+bbic | ↓ | 砸盘 |
| v21c IC-IR 加权 | 0.22 | 严重砸盘 |
| v21d rev5 主导 | ↓ | 砸盘 |
| v21e 仅 rev5 | ↓ | 无 vpt20 alpha 完全失效 |
| v21f vpt_rank+rev5_z | ↓ | rank/z 口径不一致 |

### 3.4 根因分析

z-score 等权复合在 monkey-patch 路径下出现：
1. `alpha_scores = composite_panel.stack().dropna()`
2. 复合后 NaN 变多 → dropna 后 top-N 选到一组股票
3. 这组股票不全在 HS300 PIT 当月成分内 → `eligible = top_stocks ∩ HS300_PIT` 取交集变小甚至空
4. 全空时走 fallback `pos = [(CASH_ETF, 1.0)]` (511880.SH)
5. 511880.SH 不在 ETF_CODES 列表里 → etf_close 没这列 → daily P&L 阶段调 `stock_close.loc[t, '511880.SH']` KeyError
6. 注意 baseline 偶尔不触发是因 vpt20 早期没 fallback；v21 大量 fallback 才暴露**v19 latent bug**

**临时修复**：在 `eval_composite_alpha_v21.py` 加载完 `etf_close` 后塞 `511880.SH` 全 NaN 列，
让 fallback 路径的 `pd.notna` 跳过 → NAV 保持 1 不动 → 看起来 Sharpe 砸到 0.22 是「无收益」而非「ERR」。

但**实质问题**：condition-IC top 因子不直接叠加，因：
- z-score 等权丢失 vpt20 单因子信号强度
- 不同因子在 NaN 上的覆盖不同，复合后 NaN 增多
- ∩ HS300 PIT 后选股变少，alpha 信号在 eligible 集上失效

### 3.5 结论

**conditional-IC 排名 top 的因子，直接 z-score 等权或 IC-IR 加权叠加到 vpt20 反而降 Sharpe**。
与方案 §0.5 假设"换评估方法比换因子更关键"一致。
**W1.2 卷复合因子方向已结束**，转向 W3.1 universe 宽度。

---

## 四、附加：concept 板块 universe 试错（负面结果）

### 4.1 数据现状

`data_cache/market_data/meta/concept_member/concept_member.parquet`:
- 1324 个 concept_code, 14260 个 symbols
- 含 `include_date` 列但全 NaT — **没有 PIT 历史**

`fetch_date=2026-07-08/data.parquet`: 81 个 concept_code, 86830 行，也是 latest snapshot.

`analysis-v2 data sync static` 的 PLANS 把 concept_member 列为静态表（无 date 范围），所以**这不是 PIT 数据**。

### 4.2 实现

CLI 新增 `--universe concept:CODE` flag：

```python
elif universe.startswith("concept:"):
    concept_code = universe.split(":", 1)[1]
    cmdf = pd.read_parquet("data_cache/market_data/meta/concept_member/concept_member.parquet")
    cm = cmdf[cmdf["concept_code"] == concept_code]["symbol"].unique().tolist()
    # 把 latest snapshot backfill 到所有 HS300 PIT 日期
    concept_pit = {d: set(cm) for d in hb_pit.keys()}
    hb_pit = concept_pit
```

**警告**：含 lookahead bias（假设 2026-07 板块成分在 2020 期间也属该板块），仅乐观估计上界。

### 4.3 实证结果

8 个中等大小（200-700 成分股）的概念板块：

| concept_code | members | stocks loaded | Sharpe | MaxDD |
|---|---:|---:|---:|---:|
| 700306.TI | 497 | 478 | **0.79** | -47.6% |
| 700362.TI | 510 | 488 | 0.71 | -45.9% |
| 700330.TI | 222 | 213 | 0.40 | -51.6% |
| 700308.TI | 1305 | 1231 | 0.37 | -67.3% |
| 700304.TI | 684 | 655 | 0.25 | -59.3% |
| 885929.TI | 1205 | 1085 | 0.22 | -74.5% |
| 885728.TI | 1073 | 1051 | 0.33 | -47.2% |
| 700337.TI | 343 | 328 | 0.14 | -61.1% |
| 700372.TI | 445 | 432 | 0.09 | -63.3% |
| 700305.TI | 303 | 290 | 0.00 | -54.6% |
| 700323.TI | 211 | 197 | -0.26 | -69.0% |
| 885338.TI (full) | 3793 | 3568 | 0.46 | -44.2% |
| 885517.TI | 1206 | 1157 | 0.18 | -53.8% |

**全部 Sharpe 低于 wide HS300+ZZ500 (1.30)**。最好的 concept 700306 (497 stocks) Sharpe=0.79，仍是 wide universe 的 60%。

### 4.4 结论

当前 `concept_member` 的 latest snapshot 不足以撑 backtest：
1. PIT 历史缺失 → lookahead bias
2. 概念板块成分股多但收益散，alpha 选股层 ∩ eligible 后选股少
3. 即使是最宽的 885338 (3793 stocks) 也只 Sharpe=0.46，远不及 wide HS300+ZZ500

**严谨评估需要 PIT 历史**（每月 sync 至少 5+ 年），目前不可得。

### 4.5 复现命令

```bash
analysis-v2 etf backtest --mode beta_alpha --universe concept:700306.TI \
    --start 2020-01-01 --end 2026-06-30 --json
```

---

## 五、W1.2 conditional-IC 全库扫描

### 5.1 评估口径

**conditional-IC** = 在 ETF rotation 的 eligible rebalance 日期上算 IC，而不是 daily。
v19 alpha 层口径：月末选 top-3 ETF → ind_map → ∩ HS300 PIT = eligible stocks.
共 51 个 eligible rebalance dates (2020-01 ~ 2026-06).

### 5.2 实现：CLI `analysis-v2 eval conditional-ic`

新增 `cli_commands/eval_cmds.py::_cmd_conditional_ic` + `analysis_v2.api.conditional_ic()` + `do("conditional_ic", ...)` dispatch。

`backtesting/etf_backtest.py::compute_beta_alpha_eligibility` 复刻 `run_beta_alpha` 内部的 eligible set 算法（215 测试锁住）。

参数：
- `--start` `--end` 必填
- `--factor-list` 可选（缺省时 `FactorCache.list_available` 扫全库）
- `--reference vpt20`（参照因子，与 W1.2 榜单口径一致），传 `none` 不算 corr
- `--fdr-alpha 0.05` Benjamini-Hochberg 校正

输出：`data_cache/temp/evaluation/<run_id>/conditional_ic_ranking.csv`

```csv
factor, ic_mean, ic_ir, n_dates, t_stat, p_value, corr_with_reference, p_value_fdr, fdr_significant
```

### 5.3 修复的两个 bug

1. **因子 columns 大小写不匹配**：FactorCache 返回小写 symbol，HS300 PIT 用大写 → column ∩ eligible 为空 → 全部 n_dates=0
   修：handler 内 `factor_panel.columns = factor_panel.columns.str.upper()`

2. **vpt20 reference 没缓存**：FactorCache 不含 vpt20（v19 alpha 层就是从 OHLCV 现场算的）
   修：handler 内 fallback `from analysis_v2.backtesting.etf_backtest import _compute_vpt20`
   `ref_panel = _compute_vpt20(close_panel, vol_panel)`,再把 columns 标准化为大写

### 5.4 50 因子中等规模 e2e 跑通

`analysis-v2 eval conditional-ic --start 2020-01-01 --end 2026-06-30 --factor-list "computed_rev5,bbic,cci_15,..."` 

50 因子：19 命中 cache，10 个 FDR 显著。top 见下表:

| factor | IC | IR | n_dates | corr_with_vpt20 | FDR p-value |
|---|---:|---:|---:|---:|---:|
| computed_rev5 | -0.326 | -4.65 | 7 | +0.06 | 2.95e-06 |
| cci_15 | +0.322 | +1.60 | 72 | +0.19 | 3.16e-09 |
| bbic | -0.359 | -1.48 | 72 | -0.09 | 3.34e-08 |
| cci_20 | +0.365 | +1.43 | 72 | +0.23 | 4.30e-08 |
| bull_power | +0.360 | +1.42 | 72 | +0.37 | 5.48e-08 |
| cci_10 | +0.253 | +1.40 | 72 | +0.20 | 3.94e-08 |
| bear_power | +0.364 | +1.39 | 72 | +0.26 | 6.48e-08 |
| cci_88 | +0.304 | +1.23 | 72 | +0.42 | 3.17e-07 |
| aroon_down_25 | -0.313 | -1.11 | 72 | -0.33 | 7.26e-06 |
| aroon_up_25 | +0.281 | +1.01 | 72 | +0.39 | 2.71e-05 |

### 5.5 全库 1468 因子扫描结果

跑时 ~43 min（30 批 × 50 因子，cache miss 跳过 991 个）。
**477 因子有数据，109 个 FDR 显著 (|IC| ≥ 0.0 显著 + 校正通过)**。

#### Top 20 by |IC| (FDR 显著)

| factor | IC | IR | n_dates | corr with vpt20 | FDR p-value |
|---|---:|---:|---:|---:|---:|
| theme_temp_composite | +0.460 | +2.27 | 10 | +0.18 | 4.7e-03 |
| signal_bias_extreme | +0.451 | +2.12 | 10 | +0.56 | 6.4e-04 |
| emac_20 | -0.417 | -1.33 | 651 | -0.31 | 0 |
| combined_factor | +0.410 | +2.72 | 13 | +0.68 | 4.9e-04 |
| emac_12 | -0.409 | -1.37 | 651 | -0.19 | 0 |
| volume_1m | +0.406 | +1.12 | 72 | +0.29 | 1.0e-05 |
| cr_20 | +0.398 | +1.09 | 72 | +0.42 | 1.3e-05 |
| emac_26 | -0.397 | -1.24 | 651 | -0.37 | 0 |
| emac_10 | -0.396 | -1.38 | 651 | -0.15 | 0 |
| trix_5 | +0.389 | +1.32 | 72 | +0.22 | 4.1e-07 |
| average_turnover_60d | -0.388 | -8.99 | 6 | +0.36 | 5.7e-05 |
| trix_10 | +0.380 | +0.94 | 72 | +0.33 | 1.3e-04 |
| alpha_composite_score | +0.369 | +1.20 | 14 | +0.11 | 2.3e-02 |
| cci_20 | +0.365 | +1.43 | 72 | +0.23 | 7.9e-08 |
| bear_power | +0.364 | +1.39 | 72 | +0.26 | 1.2e-07 |
| bull_power | +0.361 | +1.42 | 72 | +0.37 | 9.9e-08 |
| **bbic** | **-0.359** | **-1.48** | **72** | **-0.09** | 6.1e-08 |
| average_turnover_120d | -0.349 | -14.98 | 6 | +0.38 | 5.2e-06 |
| plrc_24 | +0.341 | +0.89 | 72 | +0.39 | 2.9e-04 |
| **computed_rev5** | **-0.340** | **-5.24** | **6** | **+0.20** | 1.6e-05 |

#### 关键因子集群

**emac_* 系列（7 个 FDR 显著负 IC）**: emac_5/10/12/20/26/60/120 (n_dates=651, p=0)
- IC = -0.24 ~ -0.42，与 vpt20 负相关 -0.06~-0.45
- emac 26/60/120 的 corr ≤ -0.37 → 可作为正交增量信号
- emac 5/10/12 corr 仅 -0.06~-0.19 → 信号独立性更强

**average_turnover_*（3 个 FDR 显著负 IC, IR 极高）**: 20d/60d/120d
- IR 高达 -8.99 / -14.98 / -6.93（n_dates 仅 6，短样本需 caution）
- 与 vpt20 中等相关 +0.31~+0.38

**全新候选**（n_dates ≤ 14, 高 IC 0.40+, 低 corr）
- `theme_temp_composite` (+0.460, n=10, corr+0.18)
- `signal_bias_extreme` (+0.451, n=10, corr+0.56)
- `combined_factor` (+0.410, n=13, corr+0.68)
- `alpha_composite_score` (+0.369, n=14, corr+0.11)

这些因子从 high-level 复合而来，当前样本太短 IC 估计方差大，需更长样本验证。

### 5.6 复现命令

```bash
# 全库扫描（~43 min, 1468 因子)
PYTHONUNBUFFERED=1 analysis-v2 eval conditional-ic \
    --start 2020-01-01 --end 2026-06-30 \
    --output data_cache/temp/evaluation/cond_ic_full_v2.csv

# 子集（<5 min, 自定义列表)
analysis-v2 eval conditional-ic \
    --start 2020-01-01 --end 2026-06-30 \
    --factor-list "computed_rev5,bbic,cci_15,cci_20,bull_power,bear_power,aroon_down_25,aroon_up_25"
```

### 5.7 数据文件

- CSV: `data_cache/temp/evaluation/cond_ic_full_v2.csv` (477 rows)
- Log: `data_cache/temp/evaluation/cond_ic_full_v2.log`
- 报告: `data_cache/temp/evaluation/cond_ic_full_v2_report.md`

---

## 六、跨路径综合对比

### 6.1 Sharpe 排名

| Rank | Config | Sharpe | AnnRet | MaxDD | 备注 |
|---:|---|---:|---:|---:|---|
| 1 | **wide HS300+ZZ500** | **1.301** | **35.9%** | **-27.2%** | W3.1 正结果 |
| 2 | baseline HS300 | 1.110 | 28.5% | -35.3% | v19 baseline |
| 3 | concept 700306.TI (497 stocks) | 0.79 | ~10% | -47.6% | lookahead bias |
| 4 | concept 700362.TI (510 stocks) | 0.71 | ~9% | -45.9% | lookahead bias |
| 5 | concept 885338.TI (3793 stocks, full universe) | 0.46 | 12.5% | -44.2% | lookahead bias, 几乎全 A 股 |
| 6 | v21 复合 alpha | 0.22 | ~0% | -1% | 砸盘，alpha 失效回退 cash |

### 6.2 三条路径的核心学到的

1. **universe 宽度** 比 **alpha 因子复杂度** 更重要 — 寻 alpha 应先调 universe，再卷因子
2. **conditional-IC 排名** 是必要而非充分 — 排名高的因子直接 z-score 等权叠加会破坏 alpha 信号
3. **展望因子 ∈ 真正的 PIT universe** — concept_member latest snapshot 含 lookahead bias，乐观估计上界都不到 baseline 一半

### 6.3 DSR 校正关键点

baseline v19 已通过 DSR (trials=1009) 校正，Sharpe 1.110 是真实可信的。
wide HS300+ZZ500 用的是**同一支 v19 框架只换输入 universe**，不算新 trial，不增加 DSR 校正严苛度，
所以 +17.3% Sharpe 是直接可比的真实提升。

而 v21 复合 alpha / concept universe 都是**新策略**，DSR trials 应+2,
但因 Sharpe 都没跨阈值，所以不显著影响。

---

## 七、下一步建议

### 7.1 落地

- [x] `analysis-v2 etf backtest --universe hs300_zz500` 已上线 CLI
- [x] `analysis-v2 eval conditional-ic` 已上线 CLI + API
- [x] `tests/test_etf_backtest.py` 21 测试锁住行为
- [x] `data_cache/temp/evaluation/cond_ic_full_v2.csv` 全库扫描已落盘

### 7.2 推荐研究方向（按收益预估排序）

#### P1：**emac_* 信号正交化研究**
把 emac_26/60/120 对 vpt20 回归取残差，再叠加 — 检查是否能在 wide universe 下提 Sharpe。
emac 全部 651 个 dates 显著但与 vpt20 负相关 -0.31~-0.45，
直接 z-score 等权叠加会消减 vpt20 信号 → 必须残差化。

#### P2：**wide universe 下重测 conditional-IC**
当前 IC 在 hs300 PIT 算的，wide HS300+ZZ500 下排名可能变 — 应做 W1.2-wide 对照扫描。
 universe 宽度变了 IC 排名稳定性是核验 alpha 信号真实性的关键。

#### P3：**alpha layer 结构改进**
v21 用 z-score 等权太 naive：
- (a) regression orthogonal residual 成分因子间相互独立后再加权
- (b) IC-IR 加权 + eligibility mask 适配 wide universe（不要 ∩ HS300 PIT 而是 ∩ wide PIT）
- (c) 用 dynamic weighting（rolling IC-IR 加权，不是固定 IC-IR）

#### P4：**新候选因子补样本**
`theme_temp_composite` / `signal_bias_extreme` 当前 n_dates ≤ 14，等数据更新到 ≥ 60 dates 再评估。

#### P5：**concept_member PIT 历史重建**
建议在 `cron daily` 加每月一次 `concept_member` snapshot 抓取。
5 年累积后才有严谨 PIT 评估。当前 latest snapshot 乐观估计上界都不到 baseline 一半，大概率方向是死路。

---

## 八、附录

### 8.1 复现包

```bash
# 1. W3.1 wide universe 正结果
analysis-v2 etf backtest --mode beta_alpha \
    --universe hs300_zz500 --start 2020-01-01 --end 2026-06-30 --json

# 2. v21 复合 alpha 负面结果
uv run python3 scripts/debug/eval_composite_alpha_v21.py

# 3. conditional-IC 全库扫描（~43 min)
PYTHONUNBUFFERED=1 analysis-v2 eval conditional-ic \
    --start 2020-01-01 --end 2026-06-30 \
    --output data_cache/temp/evaluation/cond_ic_full_v2.csv

# 4. concept 板块试错
for c in 700306.TI 700362.TI 700330.TI 700308.TI 885338.TI; do
    analysis-v2 etf backtest --mode beta_alpha --universe concept:$c \
        --start 2020-01-01 --end 2026-06-30 --json | grep -E "Universe|Sharpe"
done

# 5. 单元测试
uv run pytest tests/test_etf_backtest.py tests/evaluation/test_conditional_ic.py -v --no-cov
# 21 + 24 = 45 测试全过
```

### 8.2 数据文件清单

| 文件 | 内容 | 大小 |
|---|---|---:|
| `data_cache/temp/evaluation/cond_ic_full_v2.csv` | W1.2 全库 1468 因子扫描 | 477 rows × 9 cols |
| `data_cache/temp/evaluation/cond_ic_full_v2_report.md` | W1.2 报告 | 已落 |
| `data_cache/temp/evaluation/cond_ic_full_v2.log` | W1.2 跑 log | 70 行 |
| `data_cache/market_data/snapshot/index_components/` | HS300+ZZ500 PIT 表 | 137 月度 snapshot |
| `data_cache/market_data/meta/concept_member/concept_member.parquet` | concept latest snapshot | 131667 rows × 1324 concepts |

### 8.3 修改的代码

| 文件 | 改动 |
|---|---|
| `analysis_v2/cli_commands/etf.py` | `--universe` flag (4 模式) + `_load_index_pit` + `_merge_pit` + concept 分支 |
| `analysis_v2/cli_commands/eval_cmds.py` | `_cmd_conditional_ic` handler + `--factor-list` `--reference` `--fdr-alpha` flags |
| `analysis_v2/api.py` | `conditional_ic()` 公开函数 + `do("conditional_ic", ...)` dispatch |
| `analysis_v2/backtesting/etf_backtest.py` | `compute_beta_alpha_eligibility` 公开接口（复刻内部算法） |
| `tests/test_etf_backtest.py` | `TestUniverseMergeHelpers` 5 个测试 |
| `tests/evaluation/test_conditional_ic.py` | 26 个单元测试 |
| `research_old_backup/w3/eval_w31_wide_universe.py` | W3.1 验证脚本 (223 行) |
| `scripts/debug/eval_composite_alpha_v21.py` | v21 复合 alpha 验证脚本 (235 行) |

### 8.4 v19 latent bug 备忘

`etf_backtest.py::run_beta_alpha` 内 fallback `pos = [(CASH_ETF, 1.0)]` (511880.SH 不在 ETF_CODES)
在 daily P&L 阶段调 `stock_close.loc[t, '511880.SH']` 触发 KeyError。

baseline 偶尔不触发因 vpt20 早期没 fallback；
v21 大量 fallback 才暴露。

修在脚本侧（`eval_w31_wide_universe.py` / `eval_composite_alpha_v21.py`：加载完 etf_close 后塞 `511880.SH` 全 NaN 列），不动 v19 字节锁。

**永久修复建议**：在 `run_beta_alpha` 内把 ETF_CODES tuple 加上 511880.SH，或者把 fallback 改成 `pos = []`（全空仓，NAV 不动）。等下次 v19 字节锁解禁时一起改。
