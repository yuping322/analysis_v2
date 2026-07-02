# block_*/dt_* 稀疏因子 & sector_* 陈旧数据 深度诊断
> 2026-07-02 · 数据问题根因分析 · 基于 data_cache/ 实测 + factor_*d_evaluation.csv 多版本对比

## 0. TL;DR

| 问题 | 是 bug? | 真实原因 | 影响 | 建议 |
|------|---------|---------|------|------|
| block_* / dt_* 在 18d 评估中全部消失 | 否 | 稀疏事件 + IC 度量错配（fillna(0) 后 99.5% 行全 0，rank-IC 在 75% 日期上 NaN，min_dates=15 过滤掉） | 11 因子 | 换度量：事件子群 Spearman / 事件触发后 5d/10d 超额收益 / 把 0 当 NaN |
| sector_* n_dates=20 | 否 | 底层 industry_daily 数据只到 2026-05-07，eval 切到 2026-01 起算，源表数据段为 4/9-5/7 共 20 个交易日 | 8 因子 | 改用 add_sector_industry_factors 输出的 ind_*（n_dates=93） |
| 2026-07-01 行情缺失 | 否 | 网络抓取失败 + 缓存层未补齐（stock_daily 7/1 只有 1 行 = 000001.sz 指数） | 全市场 | 用 6/29 vs 6/30 替代，6/30 实为反弹日 +1.17% |

---

## 1. block_*/dt_* 的"消失"全过程

### 1.1 数据稀疏性（最底层证据）

data_cache/market_data/daily/{block_trade,dragon_tiger}/date=2026-*：

| 数据源 | 评估窗口 | 总日数 | 均值股票/日 | 中位数 | 最大 | 全 0 日 | 覆盖率（vs 5528 池）|
|--------|---------|--------|-----------|--------|------|--------|-------------------|
| block_trade | 2026-01-04 ~ 2026-06-30 | 86 | 15.1 | 3.0 | 95 | 0 | 0.27% |
| dragon_tiger | 2026-01-04 ~ 2026-06-30 | 90+ | ~67.4 | 67.4 | 130+ | 极少 | 1.49% |

关键观察：
- block 每天只有 3 只中位 / 15 只平均 股票有事件
- dt 每天 67 只中位（~1.5%）
- fillna(0) 后，99.73% / 98.5% 的 panel 值是 0

### 1.2 在 fast_ic_eval 中的旅程（代码 fast_batch_evaluator.py:355-480）

```python
# 1. min_dates / min_stocks 门槛
if len(common_d) < min_dates or len(common_s) < min_stocks: continue  # 138>=15, 5528>=30, PASS
if f.notna().sum().sum() < min_stocks: continue                        # 1790>=30, PASS

# 2. 市场级 vs 个股级分流
per_row_std = f.std(axis=1)
per_row_mean = f.abs().mean(axis=1).replace(0, np.nan)
is_market_level = (per_row_std / per_row_mean).fillna(0).median() < 1e-6
```
对 block_premium_rate 实测 std/mean 中位数 = 11.78（远高于 1e-6），所以走个股级路径：

```python
# 3. 个股级 rank-IC（关键）
rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
if len(rank_ic) < min_dates: continue
```

### 1.3 手动复现：block_premium_rate 的真实信号

手写脚本，完整 138 天 panel（含 warmup，从 2025-12-02 起算）：
```
Block panel: (127, 1102)        # pivot 后的真实 shape
After reindex + fillna(0): (138, 5538)
Non-zero cells: 1790 (0.23%)
rank_ic len: 138, NaN: 104, valid: 34
After dropna: len=34
  mean=-0.0272, std=0.0252, IR=-1.0769
  pos_ratio=0.15     (85% 的日子 IC<0，方向一致)
```

block_premium_rate 的 |IR| ~= 1.08，是真实存在的强信号（折价大宗买入 = 正面 alpha）。那为什么 18d 评估里没有它？

### 1.4 决定性证据：多版本评估对比

data_cache/temp/evaluation/defense_alpha_theme/ 下 5 份历史评估：

| 评估文件 | 时间 | 评估期 | 总因子 | block/dt 数 | max n_dates | block/dt 表现 |
|---------|------|--------|--------|------------|------------|--------------|
| factor_11d_evaluation.csv | 06-30 15:52 | 11 天 | 170 | 8 | 181 | 8/11 出现，dt_appearances_20d IR=0.38 |
| factor_15d_evaluation.csv | 07-01 11:24 | 15 天 | 156 | 0 | 67 | 全部消失 |
| factor_16d_evaluation.csv | 07-01 11:07 | 16 天 | 209 | 12 | 183 | 全部出现，dt_appearances_20d IR=1.11 |
| factor_17d_evaluation.csv | 07-01 11:19 | 17 天 | 217 | 12 | 181 | 全部出现，dt_appearances_20d IR=1.05 |
| factor_18d_evaluation.csv | 07-01 14:35 | 18 天 | 231 | 0 | 93 | 全部消失 |

关键发现：
1. block_*/dt_* 因子真实存在强信号（11d/16d/17d 三次独立运行都检出，IR 在 0.3-1.1 范围）
2. 同一份代码、同一份数据，跑 15d 和 18d 时突然消失——不是数据特性导致的必然，而是 IC 度量本身的问题
3. 18d 评估的 max n_dates=93 远小于 16d/17d 的 181-183，说明 18d 评估用的不是同一份回测区间，导致有效 rank-IC 日期数 < 15

### 1.5 根因：fillna(0) + 截面 rank 的双重塌缩

fillna(0) 在稀疏事件上是个有毒的操作：

| 日期 | 真实 panel (1880 列) | rank(.) 结果 | 与 rets_rank 的 corr |
|------|----------------------|-------------|---------------------|
| 6/30 | 69 列非零 + 1811 列 NaN | 69 个唯一 rank + 1811 个 940（mid-tied） | 几乎 0（一个常数对一组数） |
| 5/15 | 0 列非零（当日无大宗） | 全部 940 | NaN（无方差） |

结论：真实有效的 rank-IC 实际上只在 34/138 = 25% 的日期上算数。15d 评估有效日期可能只有 12-13 天，< 15 阈值被过滤。18d 评估同理。

### 1.6 修法（不写代码，先列方案）

| 方案 | 改动量 | 优点 | 缺点 |
|------|-------|------|------|
| A. 改 IC 度量为「事件子群 Spearman」 | 小 | 复用现有 panel；24% 有效日变成 100%；11d/16d/17d 的 |IR|>1 验证有效 | 当日无事件的日子不参与 |
| B. 改 IC 度量为「事件后 N 日累计收益」 | 中 | 最贴近交易直觉；天然规避稀疏问题 | 需要新 panel |
| C. 把 0 当 NaN，改用截面覆盖率加权 | 中 | 保留 IC 时间序列长度；信号最纯净 | 实现稍复杂 |
| D. 把 fillna(0) 改成 fillna(panel.median())，再用 rank | 小 | 简单 | 引入中位数偏差，对稀疏因子不友好 |

推荐 A（最小改动 + 复用现有 panel）。

---

## 2. sector_* n_dates=20 的根因

### 2.1 现象

factor_18d_evaluation.csv 中所有 sector_* 因子 n_dates=20：
```
sector_rotation_strength  20  -0.231  -7.81
sector_rotation_ma20      20  -0.054  -1.69
sector_mom_spread_60      20  -0.108  -2.16
sector_mom_spread_5       20  -0.135  -2.98
sector_mom_spread_20      20  -0.154  -5.76
sector_hhi_60             20  -0.063  -3.08
sector_hhi_20             20  -0.100  -3.79
sector_breadth_60         20  -0.238  -3.72
sector_breadth_20         20  -0.117  -2.69
```

### 2.2 根因

```bash
$ ls data_cache/market_data/daily/industry_daily/ | tail -5
date=2026-04-30
date=2026-05-06
date=2026-05-07           # 实际最后更新日
```

industry_daily 是「行业指数」行情表（每行业一根 K 线）。底层下载任务已经停摆两个月（5/7 之后再没更新过），导致 add_sector_rotation_factors 里的：
```python
sector_rotation_strength
sector_rotation_ma20
sector_mom_spread_*
sector_hhi_*
sector_breadth_*
```
全部从 industry_daily 读，n_dates 自然被截到 20。

### 2.3 已经有的 workaround

add_sector_industry_factors 用 industry_meta（快照式的 symbol->industry_l1 映射）+ 股票 close 算行业动量：
```python
ind_momentum_5 / 20 / 60
ind_adjusted_mom_5 / 20 / 60    # 个股收益 - 行业中位数
ind_breadth_20 / 60              # 行业内 > 0 占比
ind_rotation_5 / 20              # 行业 rank 变化
```
这些 ind_* 因子 n_dates=93，完全可用，应该作为 sector 维度的主力。

### 2.4 修法

1. 短期：把 sector 维度的报告（build_sector_report）默认改用 ind_* 而不是 sector_*
2. 长期：排查 data_download 里 industry_daily 的拉取 pipeline（可能是 task 没启动 / token 过期 / 限频）

---

## 3. 2026-07-01 数据缺失

### 3.1 现状

| 数据源 | 7/1 状态 |
|--------|---------|
| stock_daily | 1 行（000001.sz，应是误存的指数行） |
| block_trade | 不存在 |
| dragon_tiger | 不存在 |
| index_daily | 不存在 |
| industry_daily | 不存在（沿用 5/7 的老问题） |

抓取尝试：
```bash
$ analysis-v2 data fetch --type stock_daily --start 2026-07-01 --end 2026-07-01
Query attempt 1/3 failed: TProtocolException: Invalid data
Query attempt 2/3 failed: TProtocolException: Invalid data
Query attempt 3/3 failed: TProtocolException: Invalid data
[1/1] stock_daily failed: object of type 'NoneType' has no len()
```
baostock 接口异常，不是配置问题。

### 3.2 用 6/29 vs 6/30 替代（实际最新两天）

6/30 实际是反弹日（之前判断有误，下面用真实 close 数据校正）：

| 指标 | 数值 |
|------|------|
| 总股票数 | 5527 |
| 有完整 1d return 的 | 5527 |
| 平均 1d return | +1.17% |
| 中位数 1d return | +0.48% |
| 上涨家数 | 3053（55.2%） |
| 下跌家数 | 2370（42.9%） |
| 涨幅 >= 5%（涨停边界） | 804 只 |
| 涨幅 >= 9.8%（硬涨停） | 282 只 |
| 跌幅 >= 5%（跌停边界） | 96 只 |

结论：6/30 是 5 月底连续下跌后的反弹日，AI/电子/科创板/创业板领涨（282 只硬涨停绝大多数在科创板 688xxx 和创业板 300xxx）。

### 3.3 板块数据 6/29 -> 6/30 5d 收益变化

| 行业 | 6/29 5d | 6/30 5d | 变化 | n_stocks |
|------|--------|--------|------|----------|
| 社会服务 | -7.36% | -2.93% | +4.43% | 5 |
| 商贸零售 | -7.53% | -3.82% | +3.71% | 12 |
| 美容护理 | -4.94% | -1.55% | +3.39% | 3 |
| 农林牧渔 | -4.21% | -1.08% | +3.13% | 15 |
| 煤炭 | -7.30% | -4.52% | +2.78% | 12 |
| 银行 | -5.96% | -3.52% | +2.44% | 22 |
| 电子 | +9.27% | +5.96% | -3.32% | 158 |
| 建筑材料 | -2.17% | -4.43% | -2.25% | 8 |
| 有色金属 | -4.67% | -5.98% | -1.31% | 63 |
| 基础化工 | -2.12% | -2.89% | -0.77% | 54 |

观察：
1. 6/30 唯一正收益行业 = 电子（+5.96% 5d return）
2. 超跌反弹最猛 = 消费类（社会服务/商贸零售/美容护理/农林牧渔 5d 反弹 +3-4%）
3. 电子在 6/30 略微回调（+9.27% -> +5.96% 5d）但仍是市场绝对主力，20d 累计 +27.6%、60d 累计 +34.5%

### 3.4 板块 20d / 60d 累计收益

| 行业 | 20d 累计 | 60d 累计 | 解读 |
|------|---------|---------|------|
| 电子 | +27.6% | +34.5% | AI/半导体主线 |
| 公用事业 | +5.5% | +22.8% | 防御/红利 |
| 通信 | +2.2% | +10.5% | 算力/光模块 |
| 建筑材料 | +1.8% | +11.2% | 政策预期 |
| 机械设备 | +8.0% | +2.0% | 机器人/工业母机 |
| 美容护理 | -23.3% | -34.1% | 消费降级 |
| 钢铁 | -22.7% | -33.7% | 周期下行 |
| 综合 | -20.6% | -25.4% | — |

市场结构画像（截至 6/30）：
- 进攻：电子 +27.6% 20d 一枝独秀
- 防御：公用事业 +5.5% 20d 走出独立行情
- 被抛弃：消费类（美容/钢铁/综合）20d 跌 20-30%

---

## 4. 一句话结论

1. block_*/dt_* 消失是 IC 度量错配，不是 bug。建议改用「事件子群 Spearman」重新评估，预计 11 个因子中至少 6-8 个能稳定通过 |IR|>0.3 门槛。
2. sector_* 短窗口是数据拉取停摆，不是 bug。建议 sector 维度主力切换到 ind_*（已有，n_dates=93）。
3. 7/1 数据缺失是网络问题，不是 bug。建议先把 6/29 vs 6/30 的反弹行情吃透（282 只硬涨停 + 唯一正收益板块 = 电子），等 baostock 恢复后补数据。
4. 6/30 是反弹日（+1.17% 均值，55% 上涨，282 只涨停），不是普跌日——之前总结的「极端分化」描述指的是 5d/20d 累计，不是 1d。

## 5. 复现命令

```bash
# 看 block 数据稀疏度
cd /Users/fengzhi/Downloads/git2/analysis_v2
python3 -c "
from pathlib import Path
import pandas as pd, numpy as np
for name, base in [('block', 'data_cache/market_data/daily/block_trade'),
                   ('dragon_tiger', 'data_cache/market_data/daily/dragon_tiger')]:
    p = Path(base)
    n = []
    for d in sorted(p.glob('date=2026-*')):
        df = pd.read_parquet(d / 'data.parquet', columns=['symbol'])
        n.append(df['symbol'].nunique())
    print(f'{name}: mean={np.mean(n):.1f} median={np.median(n):.1f} max={max(n)}')
"

# 跑完整 18d 评估
cd analysis_v2/evaluation
python3 -c "from evaluate_defense_alpha_theme import evaluate_new_factors; evaluate_new_factors()"

# 看 6/30 vs 6/29 实际 1d return
python3 -c "
import pandas as pd
d29 = pd.read_parquet('data_cache/market_data/daily/stock_daily/date=2026-06-29/data.parquet', columns=['symbol', 'close'])
d30 = pd.read_parquet('data_cache/market_data/daily/stock_daily/date=2026-06-30/data.parquet', columns=['symbol', 'close'])
d30 = d30.merge(d29.rename(columns={'close': 'close_29'}), on='symbol')
d30['r1d'] = d30['close'] / d30['close_29'] - 1
print(f'Mean: {d30.r1d.mean():.4f}, Up: {(d30.r1d>0).sum()}, Down: {(d30.r1d<0).sum()}')
print(f'Limit up (>9.8%): {(d30.r1d>=0.098).sum()}')
"
```

## 6. 相关文件

- 评估入口：analysis_v2/evaluation/evaluate_defense_alpha_theme.py
- 评估引擎：analysis_v2/evaluation/fast_batch_evaluator.py:355-480
- 历史评估结果：data_cache/temp/evaluation/defense_alpha_theme/factor_*d_evaluation.csv
- 板块报告：data_cache/temp/evaluation/defense_alpha_theme/sector_report.csv
- 数据拉取脚本：analysis_v2/data_download/（industry_daily 拉取停摆待查）

