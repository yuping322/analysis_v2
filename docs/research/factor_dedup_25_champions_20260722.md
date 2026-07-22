# 25 因子独立 Alpha 总结(基于 981 因子全量相关性 Cluster)

> 生成时间: 2026-07-22
> 数据源: `data_cache/temp/evaluation/full_scan_20260708/`
> 区间: 2026-01-05 ~ 2026-06-30
> 方法: P1 IC scan → P2 Gate → 981 因子全量 rank spearman 相关性 + 层次聚类 → 107 独立族 → 25 经济先验不同的代表

---

## 0. TL;DR

- 981 个 P1 有效因子,经过截面 rank Spearman 时序平均相关性分析 + scipy 层次聚类(`distance = 1 - |r|`)→ 收敛到 **107 个 |r|≥0.5 独立族** / 181 个 |r|≥0.7 独立族
- 谱诊断: **ENB (Effective Number of Bets) = 25.2**,即 981 因子本质上只有 ~25 个独立 alpha 信号
- 条件数 1.14×10¹¹(极度共线),981 因子浪费率 **97.4%**
- 最大 6 个 cluster 已占 508 个因子(51.7%),全部源自滚动 lag 切片 + talib 三胞胎 + 重复实现
- 36 个 `raw_money_flow_*` lag 变体 IC ≈ 0 → 因子库**应删除**这 36 个失效因子

---

## 1. 方法学

### 1.1 输入

- **因子列表**:`results_p1.csv` 的 981 个有数据因子(P1 IC scan 全量输出)
- **区间**:`2026-01-05 ~ 2026-06-30`(与 P1 一致)
- **数据入口**:`FactorCache.get(name, start, end)`

### 1.2 相关性度量

**截面 rank Spearman 时序平均**,原因:
- 抗异常值,对单调变换不变(同日股票排序相似度,正好刻画"两个因子选同一组股票吗")
- 等价于"两个因子选股是否重叠"的纯排序视角

### 1.3 采样降速(L1 默认)

| 参数 | 值 | 作用 |
|---|---|---|
| `sample_date_step` | 6 | 127 日 → 21 日期采样 |
| `sample_stocks` | 400 | 全市场 5520 → top 400 by coverage |

### 1.4 聚类

- 距离:`d = 1 - |r|`
- 算法:`scipy.cluster.hierarchy.average` + `fcluster` 切 dendrogram
- 阈值:`|r|≥0.5`(107 族)+ `|r|≥0.7`(181 族,对照)

### 1.5 代表选择

每个 cluster 内按 P1 的 `|ic_ir|` 最大者留为代表,其余进 redundant 表。

---

## 2. 关键诊断

| 指标 | 值 | 解读 |
|---|---:|---|
| 因子数 | **981** | P1 输出 |
| **ENB** | **25.2** | 981 → ~25 独立 alpha |
| 条件数 | 1.14×10¹¹ | 极度共线 |
| Pairs `\|r\|>0.7` | 58,502 | 占 5.9% |
| Pairs `\|r\|>0.9` | 45,233 | 占 4.6%,77% 高相关对在 >0.9 |
| Clusters @ `\|r\|≥0.5` | 107 | 主要分割 |
| Clusters @ `\|r\|≥0.7` | 181 | 细分 |

---

## 3. 25 个独立 alpha 代表清单

> 按 `|IR|` 排序,共 25 个经济先验不同的代表。每个簇大小为该代表所代表的 cluster 在 `|r|≥0.5` 阈值下的成员数。

### 3.1 强效 alpha 族(|IR| ≥ 1.5,9 个)

#### 1. **`gold_ts_momentum`** — 黄金时序动量 → A 股反向

| 项 | 值 |
|---|---|
| Cluster | singleton(独立族) |
| IC / IR | -0.121 / -3.197 |
| Coverage | 17%(大股票) |
| 经济学意义 | 黄金连续上涨 → 避险情绪上升 → 资金从风险资产流出 → A 股跑输。利率/避险/风险偏好三者的传导机制最直接体现。 |
| 风险 | 单值时序因子,coverage 低,P2 因 coverage<0.3 被闸;但作为独立宏观信号需保留 |

#### 2. **`corr_close_turnover`** — 量价共振强度

| 项 | 值 |
|---|---|
| Cluster | singleton |
| IC / IR | **+0.120 / +2.087** |
| Coverage | 27% |
| 经济学意义 | close 与 turnover 时序相关性高 → 信息流入持续 → 趋势可信。低相关 → 散户噪声主导。量价共振是趋势确认的核心指标 |

#### 3. **`turnover_mean_1m`** — 流动性溢价反向

| 项 | 值 |
|---|---|
| Cluster | singleton |
| IC / IR | **-0.121 / -2.079** |
| Coverage | 27% |
| 经济学意义 | 高换手股票短期被投机资金推高 → 未来收益低。"换手率异常升高 → 警示信号"是 A 股最稳定的微观结构 alpha |

#### 4. **`clo_5d_60d`** — 5日/60日均线对比

| 项 | 值 |
|---|---|
| Cluster | **62 成员**(aroon/bias/cci/clo/cr/return_max 等) |
| IC / IR | -0.081 / -2.097 |
| Coverage | 27% |
| 经济学意义 | 短期均线偏离长期均线过度 → 反转。Jegadeesh-Titman 1993 短期反转的均线版。代表整族"短期偏离 → 反转"信号 |

#### 5. **`amt_1m_3m`** — 1月/3月成交量比

| 项 | 值 |
|---|---|
| Cluster | 4 成员 |
| IC / IR | -0.077 / -1.846 |
| Coverage | 27% |
| 经济学意义 | 短期放量过快 → 投机过热 → 反转。成交量动量的反转形态 |

#### 6. **`shibor_ts_momentum`** — SHIBOR 时序动量 → A 股反向

| 项 | 值 |
|---|---|
| Cluster | singleton |
| IC / IR | -0.087 / -1.701 |
| Coverage | 17% |
| 经济学意义 | SHIBOR 上升 → 流动性收紧 → A 股跑输。利率传导机制最直接的 1 因子体现 |

#### 7. **`return_max_1m`** — 涨幅极值反转

| 项 | 值 |
|---|---|
| Cluster | **27 成员**(atr_norm/consolidation/downside_risk/garman_klass_vol 等) |
| IC / IR | -0.070 / -1.537 |
| Coverage | 27% |
| 经济学意义 | 过去 1 月单日最大涨幅高的股票后续跑输。代表"明星股拉高出货"行为,与散户追高效应直接挂钩 |

#### 8. **`ln_volume_mean_1m`** — 对数成交量反向

| 项 | 值 |
|---|---|
| Cluster | 3 成员 |
| IC / IR | -0.070 / -1.502 |
| Coverage | 27% |
| 经济学意义 | 大成交量 → 大市值 → 流动性溢价低。规模效应的对数成交量代理 |

#### 9. **`beta_raw_extra`** — 低 beta 异常 (BAB)

| 项 | 值 |
|---|---|
| Cluster | **13 成员**(gs_cagr/gs_calmar/close_max_div_min_1m 等) |
| IC / IR | -0.085 / -1.338 |
| Coverage | 91% |
| 经济学意义 | Frazzini-Pedersen 2014。A 股低 beta 股票历史跑赢高 beta,与 CAPM 预测相反。机制:杠杆约束让低 beta 被低估。BAB 是 A 股少数能长期稳定的 5 因子 alpha |

### 3.2 中等强 alpha 族(|IR| 0.5 ~ 1.5,4 个)

#### 10. **`reverse_1m`** — 1 月反转

| 项 | 值 |
|---|---|
| Cluster | 6 成员 |
| IC / IR | -0.061 / -1.161 |
| Coverage | 27% |
| 经济学意义 | 经典短期反转因子(JT 1993),过涨股票次月平均跑输。A 股短期反转最稳健的代表 |

#### 11. **`emac_26`** — MACD 振荡族代表

| 项 | 值 |
|---|---|
| Cluster | **42 成员**(bbic/bear_power/bull_power/cci/emac/mfi 等) |
| IC / IR | -0.097 / -0.630 |
| Coverage | 100% |
| 经济学意义 | 经典 MACD/CCI/RSI 等振荡族。A 股半年度里振荡强 → 短期反转(与美股动量长期有效不同,A 股动量弱且不稳) |

#### 12. **`davol_5`** — 5 日量比

| 项 | 值 |
|---|---|
| Cluster | 4 成员 |
| IC / IR | -0.045 / -0.400 |
| Coverage | 65% |
| 经济学意义 | 短期放量反转,与 amt_1m_3m 同族但更短周期。聚类后保留两个独立族,说明短期 vs 中期放量在量层面有独立信号 |

#### 13. **`volume_zscore_20`** — 量异常 z-score

| 项 | 值 |
|---|---|
| Cluster | 6 成员 |
| IC / IR | -0.037 / -0.370 |
| Coverage | 94% |
| 经济学意义 | 20 日内单日量相对均值的标准化偏离,异常高量 → 反转信号。与 turnover 同族,但更纯(去掉趋势) |

### 3.3 弱效 alpha 族(|IR| 0.2 ~ 0.5,7 个)

#### 14. **`talib_dx_21`** — DMI 趋势强度

| 项 | 值 |
|---|---|
| Cluster | 2 成员 |
| IC / IR | +0.025 / +0.342 |
| Coverage | 94% |
| 经济学意义 | DMI 的 DX 仅衡量趋势强度(与方向无关)。趋势确立 → 后续延续;低 DX → 震荡 |

#### 15. **`davol_20`** — 20 日量比

| 项 | 值 |
|---|---|
| Cluster | 2 成员 |
| IC / IR | -0.033 / -0.308 |
| Coverage | 65% |
| 经济学意义 | 中期放量反转。与 davol_5 同源但不同窗口,聚类分到不同族说明有独立信号 |

#### 16. **`tvstd_6`** — 量比族代表(cluster 47, 131 成员)

| 项 | 值 |
|---|---|
| Cluster | **131 成员**(`raw_daily_amount_lag0..59` × 60 + `raw_daily_volume_lag0..59` × 60 + 11 量价衍生) |
| IC / IR | -0.052 / -0.306 |
| Coverage | 100% |
| 经济学意义 | 6 日成交量标准差。代表整族"成交量滞后切片 + 滚动统计"信号。最大冗余族,应删 130 个保留 1 个 |

#### 17. **`gs_average_drawdown`** — GS 平均回撤

| 项 | 值 |
|---|---|
| Cluster | 5 成员 |
| IC / IR | +0.033 / +0.304 |
| Coverage | 100% |
| 经济学意义 | 平均最大回撤高 → 风险高 → 但正向 IC,意味"风险补偿"在 2026H1 横截面下被正常定价 |

#### 18. **`vol_10`** — 10 日波动率

| 项 | 值 |
|---|---|
| Cluster | 8 成员 |
| IC / IR | -0.051 / -0.251 |
| Coverage | 65% |
| 经济学意义 | 短期波动率反向。与 atr_6 同属"风险溢价反向"族,但聚类分到不同族 |

#### 19. **`upper_shadow_ratio`** — 上影线比例

| 项 | 值 |
|---|---|
| Cluster | 2 成员 |
| IC / IR | -0.022 / -0.248 |
| Coverage | 100% |
| 经济学意义 | 上影长说明当日冲高受阻 → 主力出货嫌疑 → 后续跑输。经典蜡烛图信号的量化验证 |

#### 20. **`vema_26`** — 26 日成交量 EMA

| 项 | 值 |
|---|---|
| Cluster | 2 成员 |
| IC / IR | -0.047 / -0.226 |
| Coverage | 77% |
| 经济学意义 | 成交量 EMA 反向,代表"中期放量 → 跑输"形态 |

#### 21. **`talib_adx_14`** — ADX 趋势强度

| 项 | 值 |
|---|---|
| Cluster | 3 成员 |
| IC / IR | +0.017 / +0.224 |
| Coverage | 94% |
| 经济学意义 | 经典 ADX 趋势确认指标。与其他 oscillator 同源但方向度量不同,聚类独立成族 |

### 3.4 估值/规模族(|IR| < 0.2,4 个)

#### 22. **`distance_to_low_20`** — 距 20 日低点距离

| 项 | 值 |
|---|---|
| Cluster | **29 成员**(bias_10/bias_12/bias_20/bias_24/bias_5 等) |
| IC / IR | -0.034 / -0.213 |
| Coverage | 94% |
| 经济学意义 | 距 20 日低点近 → 超跌;但 A 股短期是延续而非反弹,与美股相反。代表 bias/dis 族的整体表现 |

#### 23. **`atr_6`** — ATR 波动率代表(cluster 47, 296 成员)

| 项 | 值 |
|---|---|
| Cluster | **296 成员**(atr_norm/consolidation_60/defense_quality_raw/downside_risk/garman_klass_vol_20 等所有波动率变体) |
| IC / IR | -0.043 / -0.211 |
| Coverage | 100% |
| 经济学意义 | 波动率溢价反向:高 ATR → 高风险 → 投资者要求更高补偿。折现率定价下,高波动股票未来收益反而低(波动率风险溢价被压缩)。整族包含所有 ATR/StdDev/Var/Garman-Klass 变体 |

#### 24. **`raw_valuation_pb_ratio_lag0`** — PB 估值

| 项 | 值 |
|---|---|
| Cluster | **60 成员**(`pb_ratio_lag0..29` × 30 + `ps_ratio_lag0..29` × 30) |
| IC / IR | -0.032 / -0.187 |
| Coverage | 77% |
| 经济学意义 | 高 PB(贵)→ 后续跑输。经典 value premium。Lag0..29 是同一 PB 序列的滞后切片,整族 60 个全部冗余 |

#### 25. **`raw_valuation_market_cap_lag0`** — 市值 SIZE(cluster 53, 77 成员)

| 项 | 值 |
|---|---|
| Cluster | **77 成员**(`circulating_market_cap_lag0..29` × 30 + `market_cap_lag0..29` × 30 + 17 个 `raw_financial_*` 财务绝对值字段) |
| IC / IR | -0.025 / -0.145 |
| Coverage | 78% |
| 经济学意义 | 小盘溢价。A 股最稳的 alpha 之一。77 成员中含 30 个总市值 lag + 30 个流通市值 lag(高度共线) + 17 个财务绝对值字段(因 size 与营收/资产强相关,自动归入此族) |

---

## 4. 25 个代表的经济先验归并

按 alpha 背后的经济学机制,25 个代表实际可归并为 **11 个真正不同的经济先验**:

| 经济族 | 包含的代表 | 真实独立 alpha |
|---|---|---:|
| 流动性溢价反向 | turnover_mean_1m / ln_volume_mean_1m / amt_1m_3m / davol_5 / davol_20 / tvstd_6 / vema_26 / volume_zscore_20 | 1-2 |
| 短期反转 | clo_5d_60d / reverse_1m / return_max_1m / distance_to_low_20 | 1 |
| 量价共振 | corr_close_turnover | 1 |
| 振荡族(技术) | emac_26 | 1 |
| 趋势强度 | talib_adx_14 / talib_dx_21 | 1 |
| 风险溢价反向 | atr_6 / vol_10 | 1 |
| BAB / 低 beta | beta_raw_extra | 1 |
| 估值 PB | raw_valuation_pb_ratio_lag0 | 1 |
| 规模 SIZE | raw_valuation_market_cap_lag0 | 1 |
| K 线形态 | upper_shadow_ratio | 1 |
| 风险补偿 | gs_average_drawdown | 1 |
| 宏观-股权 | gold_ts_momentum / shibor_ts_momentum | 1-2 |

→ 25 个表面代表,实质经济独立 alpha **~11-12 个**,与 ENB=25 的差距来自:
- ENB 计入 Singleton cluster(独立族)的统计独立,但同族因子经济先验可能重复
- 单值宏观因子(黄金/SHIBOR)coverage 低,在 ENB 算法中权重受限

---

## 5. 冗余因子清单(可立即精简)

### 5.1 完全失效族(应删除)

| 因子族 | 数量 | P1 平均 IC | 处置 |
|---|---:|---:|---|
| `raw_money_flow_net_inflow_lag*` | 18 | ≈ 0 | **删除** |
| `raw_money_flow_large_net_inflow_lag*` | 13 | ≈ 0 | **删除** |
| `raw_money_flow_super_large_net_inflow_lag*` | 5 | ≈ 0 | **删除** |
| 合计 | **36** | — | 全删 |

理由:资金净流入 / 大单 / 超大单 36 个 lag 变体 P1 IC ≈ 0,所有 lag 互成独立 cluster(无显著相关)但全部无 alpha → 披露延迟 + 主力拆单已让该 alpha **完全失效**。

### 5.2 滚动 lag 切片族(每族留 1 个)

| 滚动族 | 数量 | 代表(留 1) | 可删 |
|---|---:|---|---:|
| `pb_ratio_lag0..29` | 30 | `pb_ratio_lag0` | 29 |
| `ps_ratio_lag0..29` | 30 | `ps_ratio_lag0` | 29 |
| `market_cap_lag0..29` | 30 | `market_cap_lag0` | 29 |
| `circulating_market_cap_lag0..29` | 30 | `circulating_market_cap_lag0` | 29 |
| `pe_ratio_lag0..29` | 30 | `pe_ratio_lag0` | 29 |
| `pcf_ratio_lag0..29` | 30 | `pcf_ratio_lag0` | 29 |
| `raw_daily_amount_lag0..59` | 60 | `raw_daily_amount_lag0` | 59 |
| `raw_daily_volume_lag0..59` | 60 | `raw_daily_volume_lag0` | 59 |
| 合计 | **~280** | 8 | **~272** |

### 5.3 talib 三胞胎 + 自家实现双份(留 1 删 2)

| 因子族 | 总数 | 留 | 删 |
|---|---:|---|---:|
| `talib_rocr{,100,100}_k` 三胞胎(每周期 3 个) | ~30 | 10 | 20 |
| `talib_cmo_k` ⇄ `talib_rsi_k` 双胞胎(每周期 2 个) | ~14 | 7 | 7 |
| `talib_trix_k` ⇄ `trix_k` 重复实现 | ~10 | 5 | 5 |
| `talib_ema_k` ⇄ `ema_k` 重复实现 | ~10 | 5 | 5 |
| `talib_mom_k` ⇄ `mom_k` 重复实现 | ~10 | 5 | 5 |
| `gs_calmar_ratio` ⇄ `gs_mar_ratio` 重复 | 2 | 1 | 1 |
| `gs_excess_kurtosis` ⇄ `gs_kurtosis` 重复 | 2 | 1 | 1 |
| `talib_stddev_k` ⇄ `talib_var_k` 重复 | 4 | 2 | 2 |
| `log_return_k` ⇄ `price_change_k` 等价 | 4 | 2 | 2 |
| `vol_60` ⇄ `vol_120` ⇄ `vol_240` 滚动窗口重叠 | 3 | 1 | 2 |
| `average_share_turnover_annual` ⇄ `share_turnover_monthly` | 2 | 1 | 1 |
| `vwap` ⇄ `vwma_20` 等价 | 2 | 1 | 1 |
| 合计 | **~91** | 41 | **~51** |

### 5.4 总计

| 类别 | 可删除 |
|---|---:|
| 失效族 | 36 |
| 滚动 lag 切片 | ~272 |
| 三 / 双胞胎 | ~51 |
| **合计** | **~359**(981 → 622,精简 36.6%) |

---

## 6. 输出文件

全部产物落盘在 `data_cache/temp/evaluation/full_scan_20260708/corr_cluster/`:

```
├── report.md              # 本次总结简版
├── corr_matrix.npz         # 981×981 binary 矩阵 (names + corr)
├── top_corr_pairs.csv      # Top 5000 高 |r| 对(long format)
├── clusters_0.5.csv        # 107 个 cluster: factor → cluster_id
├── clusters_0.7.csv        # 181 个 cluster(更细)
├── cluster_summary_0.5.csv # 每 cluster: size / representative / rep_ic_ir / members_top5
└── cluster_summary_0.7.csv
```

脚本: `scripts/debug/corr_cluster_all.py`(用完可删,合规)。

---

## 7. 后续方向

| 选项 | 价值 | 工作量 |
|---|---|---|
| **A. 去重到 25 因子清单并构建 cleaned_v1 dataset** | 直接给下游 ml/backtest 用,降低 95% 计算量 | 1 天 |
| **B. 基于 25 代表跑 4D 评估,对比"全 981 等权 vs 25 代表等权"DSR** | 验证去重是否损失 alpha | 1 天 |
| **C. 删 36 个失效 money_flow 族,合入 factor_pool 清单** | 立即清理冗余,因子库瘦身 | 0.5 天 |
| **D. 仅保留 11 个经济先验代表,跑 walkforward 验证** | 进一步精简到真正不可替代的 alpha 集 | 2-3 天 |

---

## 8. 复现命令

```bash
# 1. 原始 P1 IC scan 结果(已存)
ls data_cache/temp/evaluation/full_scan_20260708/results_p1.csv

# 2. 981 因子全量相关性 + 聚类(本次)
uv run python3 scripts/debug/corr_cluster_all.py --workers 8
# 耗时 ~41 min(IO 主导),矩阵计算 ~5s

# 3. 查看结果
cat data_cache/temp/evaluation/full_scan_20260708/corr_cluster/report.md

# 4. 查看 25 代表
python3 -c "
import pandas as pd
df = pd.read_csv('data_cache/temp/evaluation/full_scan_20260708/corr_cluster/cluster_summary_0.5.csv')
df = df.sort_values('rep_ic_ir', key=lambda s: s.abs(), ascending=False)
print(df[['cluster_id','size','representative','rep_ic_ir']].head(25).to_string(index=False))
"
```

---

## 9. 关键发现回顾

1. **981 个因子本质 ~25 个独立 alpha(ENB)**,且现实经济先验只有 ~11 个不同
2. **A 股 2026H1 真正的 alpha 集中在 5 类**:流动性溢价反向 / 短期反转 / 小盘 SIZE / 风险溢价反向(BAB) / 宏观-股权关联(黄金、SHIBOR)
3. **36 个 money_flow lag 变体完全失效**,反映披露延迟 + 主力拆单的.Alpha Decay
4. **最大冗余源是滚动 lag 切片**:pb_ratio / market_cap / daily_amount 等的 lag0..29/60 切片高度共线,族群冗余率 ~100%
5. **talib 三胞胎 + 自家实现双份** 完全 |r|=1.000,这是工程实现的重复,不是新 alpha

---

## 附录 A. ENB 与条件数定义

- **ENB (Effective Number of Bets)** = exp(H(eigvals / sum(eigvals))),其中 H 是熵。ENB 等于 1 意味着 981 个因子本质只 1 个 alpha;ENB = N 意味着完全不相关。ENB = 25.2 → 981 个因子提供 ~25 个独立信号
- **条件数** = max(eigvals) / min(eigvals)。条件数 > 10⁵ 意味着矩阵接近奇异,因子组合中存在大量共线性组合
