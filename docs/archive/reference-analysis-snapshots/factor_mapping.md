# 因子映射文档
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 商业数据源 (`data_cache/ml_data/factors/`) vs 我方 (`data_cache/factors/`)
> 全量数值验证：2024-01-02（900只股票, 222因子） + 2024-07-01（473只股票, 230因子）
> 更新: 2026-05-12

---

## 0. 推断方法论

商业数据源因子是**黑盒** — 只有因子名和数值，无公式说明。所有"推断公式"通过以下方法得出：

| 方法 | 说明 | 示例 |
|------|------|------|
| **名称推断** | 根据因子名前缀/后缀规律推导 | `EMA5` → EMA(close,5)/close (比值形式，非绝对均线) |
| **值域校验** | 观察数值范围判断是否归一化 | ATR 原始值 ~10-50元，归一化 ATR ~0.01-0.05 |
| **数值验证** | 同日数据做相关性检验 | BIAS5 商业值 vs 我方计算值 Pearson r=1.0 (差~5%偏置) |
| **文献/标准** | 参考 Barra CNE5、Beneish(1999)、通达信公式 | `residual_volatility` = 0.74×DSTD+0.16×CMRA+0.10×HSIGMA |
| **代码审计** | 直接查看 `analysis_v2/factors/` 源码确认 | `VR` = (AVS+0.5CVS)/(BVS+0.5CVS)×100 |

### 通用公式约定

- **SMA(N)**: `close.rolling(N).mean()` (简单移动平均)
- **EMA(N)**: `close.ewm(span=N, adjust=False).mean()` (指数移动平均)
- **TR (True Range)**: `max(|H-L|, |H-prevC|, |L-prevC|)` (真实波幅)
- **TTM**: `diff().rolling(4).sum()` (最近4季度之和，先去累计)
- **safe_divide(a,b)**: `a/b` 其中 b=0 或 inf 结果为 NaN
- **Annualize**: `× sqrt(252)` (年化波动率) / `× 252` (年化方差)

---

## 概览

> 商业 CSV 共 273 列：261 因子列 + 12 非因子列（instrument, trade_date, OHLCV×6, is_suspended, is_st, risk_flag, future_return_1d）

| | 商业数据源 | 我方 |
|---|---|---|
| 因子总数 | 261 | ~1500 (含 Alpha101/191, Qlib 等) |
| 直接同名映射 | 209 | 209 |
| 语义等价映射 | 13 | 13 |
| 商业独有 (原) | 39 | — |
| 商业独有 (已补齐) | 25 | 25 |
| 商业独有 (仍缺) | 14 | — |
| 我方独有 | — | ~1250 |
| **对齐后可覆盖** | **247 (94.6%)** | — |

### 已知限制

| 限制 | 说明 |
|---|---|
| **VEMA/VSTD/VMACD 数据源不匹配** | 商业 VOL 用换手率（与我方一致 corr>0.999），但商业 VEMA/VSTD/VMACD 用原始成交量。**深入排查结论**: 即使用商业CSV自身 `volume` 列重算 EMA(volume,5)，与商业VEMA5的corr也仅0.83——商业VEMA使用了CSV之外的数据源，目前无法复现。建议标记为黑盒。 |
| **ATR 公式未知** | 商业 ATR6/ATR14 无法从CSV自带的OHLCV数据复现（最佳候选 EMA(|H-L|,6) 的 corr=0.86，ratio=11.5x，z-score corr 亦仅0.86——排序也不对）。商业 ATR 使用了CSV之外的价格数据。建议标记为黑盒。 |
| **TTM 财务因子数据源差异** | 商业源 TTM 可能使用日级推算数据，我方使用季度财报。营收类 corr=0.97-0.99（良好），净利润类 corr=0.82-0.89（中等），每股指标类 corr=0.47-0.92（差异大）。roe_ttm 跨日期不稳定（-0.58~0.98），怀疑 2024-01-02 有数据问题。 |
| **复权方式不同** | 我方使用 qfq（前复权）close，商业源使用不同的价格体系。所有价格相关因子（EMAC、MAC、BIAS、ROC 等）存在约 0.1-5% 的系统性偏差。 |
| **符号格式不兼容** | 我方使用 `.SZ/.SH` 后缀，商业源使用 `.XSHE/.XSHG`。需做符号映射。 |
| **部分日期无计算因子** | 我方 `data_cache/factors/` 中 2024-04-01 和 2024-10-08 只有原始行情（167列），未包含计算因子。只有因子计算流水线运行过的日期（如 2024-01-02、2024-07-01）可用于验证。 |

---

## 一、技术指标类 (Technical)

### 1.1 MA/EMA 均线比值系列

> **关键发现**: 商业源 `EMA5`~`EMAC120` 系列是 **EMA(N)/close** 比值，**不是绝对价格均线**。同理 `MAC5`~`MAC120` 系列是 **SMA(N)/close** 比值。

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `EMA5` | `EWM(close, span=5, adjust=False).mean() / close` | `emac_5` | **已对齐** | `technical.py:emac_5` |
| `EMAC10` | `EWM(close, span=10, adjust=False).mean() / close` | `emac_10` | **已对齐** | `technical.py:emac_10` |
| `EMAC12` | `EWM(close, span=12, adjust=False).mean() / close` | `emac_12` | **已对齐** | `technical.py:emac_12` |
| `EMAC20` | `EWM(close, span=20, adjust=False).mean() / close` | `emac_20` | **已对齐** | `technical.py:emac_20` |
| `EMAC26` | `EWM(close, span=26, adjust=False).mean() / close` | `emac_26` | **已对齐** | `technical.py:emac_26` |
| `EMAC120` | `EWM(close, span=120, adjust=False).mean() / close` | `emac_120` | **已对齐** | `technical.py:emac_120` |
| `MAC5` | `close.rolling(5,min_periods=5).mean() / close` | `MAC5` | **已对齐** | `technical.py:MAC5`, `mac_ratio.py:compute_MAC5` |
| `MAC10` | `close.rolling(10,min_periods=10).mean() / close` | `MAC10` | **已对齐** | `technical.py:MAC10` |
| `MAC20` | `close.rolling(20,min_periods=20).mean() / close` | `MAC20` | **已对齐** | `technical.py:MAC20` |
| `MAC60` | `close.rolling(60,min_periods=60).mean() / close` | `MAC60` | **已对齐** | `technical.py:MAC60` |
| `MAC120` | `close.rolling(120,min_periods=120).mean() / close` | `MAC120` | **已对齐** | `technical.py:MAC120` |

---

### 1.2 MACD / 量MACD 系列

> **MACDC 公式确定**: 经过同日数据对比验证，MACDC = MACD_hist / close = (DIF-DEA)×2 / close，**不是 MACD_hist.diff()**。
>
> **VMACD/VDIFF/VDEA 量MACD系列**: 全量验证显示 corr=0.76-0.79（FORMULA_DIFF），ScaleR=2.3-2.8x，原因与 VEMA/VSTD 相同 — 商业源使用原始成交量 (raw volume)，我方使用换手率 (turnover_rate)。

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `MACDC` | `MACD_hist / close = (DIF-DEA)×2 / close` | `macdc` | **已对齐** |
| `VMACD` | `VDIFF - VDEA`（商业用 raw volume） | `vmacd`（我方用 turnover_rate） | ⚠ **数据源不同** |
| `VDEA` | `EMA(VDIFF, span=9, adjust=False)` | `vdea` | ⚠ **数据源不同** |
| `VDIFF` | `EMA(volume,12) - EMA(volume,26)` | `vdiff` | ⚠ **数据源不同** |
| `MAWVAD` | `SMA(WVAD, 6)` | `mawvad` | **已对齐** |

**MACD 底层公式** (`indicators.py:70`):
```
DIF      = EMA(close, 12) - EMA(close, 26)
DEA      = EMA(DIF, 9)
MACD_hist = (DIF - DEA) × 2       ← 注意乘 2
```

> **MACDC 验证** (2026-05-12, 893只股票): `MACDC = MACD_hist / close` 公式已确认。
> - 商业 MACDC vs 我方 macdc: **corr=0.9967, spearman=0.9991** ✓
> - mean_diff=0.0004 (rel=2.6%) — 微小差异可能来自 MACD_hist 的乘 2 细节

---

### 1.3 BIAS 乖离率系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `BIAS5` | `(close - SMA(close,5)) / SMA(close,5) × 100` | `bias_5` | **已对齐** | `technical.py:bias_5` |
| `BIAS10` | `(close - SMA(close,10)) / SMA(close,10) × 100` | `bias_10` | **已对齐** | `technical.py:bias_10` |
| `BIAS20` | `(close - SMA(close,20)) / SMA(close,20) × 100` | `bias_20` | **已对齐** | `technical.py:bias_20` |
| `BIAS60` | `(close - SMA(close,60)) / SMA(close,60) × 100` | `bias_60` | **已对齐** | `technical.py:bias_60` |

> **值差异说明**: 同日对比 BIAS 系列差异约 3-5%，主要原因是**复权方式不同**：
> 1. 我方使用 qfq（前复权）close 价格（如 002001.SZ 2025-01-03：close=21.9）
> 2. 商业源使用不同的价格体系（如 002001.SZ 同日：close=20.81）
> 3. 这导致所有价格相关因子（EMAC、MAC、BIAS 等）存在约 **5% 的系统性偏差**

---

### 1.4 ROC 变动速率系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `ROC6` | `(close - close.shift(5)) / close.shift(5) × 100` | `roc_6` | **已对齐** | `indicators.py:519` |
| `ROC12` | `(close - close.shift(11)) / close.shift(11) × 100` | `roc_12` | **已对齐** | `indicators.py:roc(close,12)` |
| `ROC20` | `(close - close.shift(19)) / close.shift(19) × 100` | `roc_20` | **已对齐** | `indicators.py:roc(close,20)` |
| `ROC60` | `(close - close.shift(59)) / close.shift(59) × 100` | `roc_60` | **已对齐** | `indicators.py:roc(close,60)` |
| `ROC120` | `(close - close.shift(119)) / close.shift(119) × 100` | `roc_120` | **已对齐** | `indicators.py:roc(close,120)` |

> **注意**: `indicators.py:roc` 的 `shift(window)` 实际是 `close.shift(N)`，有效窗口=N+1个 bar。所以 ROC6 实际使用 6 个 bar（close.shift(5) 取5日前价格）。

---

### 1.5 CCI 顺势指标系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `CCI10` | `(TP - SMA(TP,10)) / (0.015 × MAD(TP,10))` | `cci_10` | **已对齐** | `indicators.py:276` |
| `CCI15` | 同，N=15 | `cci_15` | **已对齐** | `momentum.py:cci_15` |
| `CCI20` | 同，N=20 | `cci_20` | **已对齐** | `momentum.py:cci_20` |
| `CCI88` | 同，N=88 | `cci_88` | **已对齐** | `momentum.py:cci_88` |

**CCI 底层公式** (`indicators.py:276`):
```
TP    = (High + Low + Close) / 3
CCI   = (TP - SMA(TP,N)) / (0.015 × MAD(TP,N))
MAD(x) = mean(|x - mean(x)|)  (平均绝对偏差)
```
其中 `0.015` 是 Lambert 常数，确保约 70-80% CCI 值落在 [-100, 100]。

---

### 1.6 ATR 系列

> **关键差异**: 商业源 ATR 不仅公式有细微差异，**底层价格数据也完全不同**。商业使用不复权高开低收，量级约为复权的 14-45 倍（取决于历史分红送股累积）。

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `ATR6` | `EMA(TR_sp, span=6)` (不复权价格) | `ATR6_raw` (复权价格) | **需不复权高开低收** | `atr_raw.py:compute_ATR6_raw` |
| `ATR14` | `EMA(TR_sp, span=14)` (不复权价格) | `ATR14_raw` (复权价格) | **需不复权高开低收** | `atr_raw.py:compute_ATR14_raw` |

**TR (True Range) 公式**:
```
TR_sp = max(|H_sp-L_sp|, |H_sp-prevC_sp|, |L_sp-prevC_sp|)
```
其中 `_sp` 下标表示不复权 (split-unadjusted) 价格。

> **2026-05-12 深入排查 (多天历史数据)**:
> - 用商业CSV自带的 OHLCV 数据计算 ATR6 候选公式:
>   - Wilder(α=1/6): corr=0.85, ratio=11.5x
>   - EMA(span=6): corr=0.85, ratio=11.4x
>   - EMA(|H-L|,6): corr=0.86, ratio=11.5x (最佳)
>   - TR/close normalized: corr=0.06 ✗
> - **z-score标准化后 corr 也仅0.86** — 说明**排序也不对**，不是简单缩放问题
> - 商业 ATR/close 比值 13.4% 远超标准 ATR 的 1-5%
> - **结论**: 商业 ATR 使用了与CSV中 OHLCV 不同的底层价格数据，无法从CSV本身复现。标记为黑盒。

---

### 1.7 布林带 / BBI 系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `boll_up` | `SMA(close,20) + 2 × std(close,20)` | `boll_up` | **已对齐** | `indicators.py:93` |
| `boll_down` | `SMA(close,20) - 2 × std(close,20)` | `boll_down` | **已对齐** | `indicators.py:93` |
| `BBIC` | `(MA3+MA6+MA12+MA24)/4 / close` | `bbic` | **已对齐** | `momentum.py:bbic` |

---

### 1.8 其他技术因子 — 精确公式

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `TRIX5` | 三重 EMA(close,5) 后 `(TRIX-TRIX.shift(1))/TRIX.shift(1)×100` | `trix_5` | **已对齐** | `momentum.py:trix_5` |
| `TRIX10` | 同，N=10 | `trix_10` | **已对齐** | `momentum.py:trix_10` |
| `MASS` | `SUM(EMA(HL,9)/EMA(EMA(HL,9),9), 25)` | `mass` | **已对齐** | `momentum.py:mass` |
| `PLRC6` | `polyfit(t, C/mean(C), 1).slope[0]` N=6 | `plrc_6` | **已对齐** | `momentum.py:plrc_6` |
| `PLRC12` | 同，N=12 | `plrc_12` | **已对齐** | `momentum.py:plrc_12` |
| `PLRC24` | 同，N=24 | `plrc_24` | **已对齐** | `momentum.py:plrc_24` |
| `PSY` | `sum(close>close.shift(1)) / 12 × 100` (12日上涨占比) | `psy` | **已对齐** | `sentiment.py:psy` |
| `AR` | `SUM(H-O, 26) / SUM(O-L, 26) × 100` | `ar` | **已对齐** | `sentiment.py:ar` |
| `BR` | `SUM(H-prevC, 26) / SUM(prevC-L, 26) × 100` | `br` | **已对齐** | `sentiment.py:br` |
| `ARBR` | `AR - BR` | `arbr` | **已对齐** | `sentiment.py:a_arbr` |
| `VR` | `(AVS+0.5×CVS)/(BVS+0.5×CVS)×100` | `vr` | ⚠ **量纲差异** (corr=0.95, ScaleR=103x, volume 单位不同) | `sentiment.py:vr` |
| `WVAD` | `SUM((C-O)/(H-L)×volume, 6)` | `wvad` | ⚠ **数据源差异** (corr=0.71, ScaleR=5.5x, volume vs turnover_rate) | `sentiment.py:wvad` |
| `CR20` | `SUM(max(H-mid,0),20)/SUM(max(mid-L,0),20)×100, mid=(prev_H+prev_L)/2` | `cr_20` | **已对齐** | `momentum.py:cr_20` |
| `MFI14` | `100 - 100/(1+MR), MR=PositiveMF/NegativeMF` | `talib_MFI_14` | ⚠ **公式差异** (corr=-0.04, TA-Lib vs 商业实现不同) | `indicators.py:389` |

**MASS 指数展开**:
```
HL        = high - low
ema1      = EMA(HL, span=6, adjust=False)
ema2      = EMA(ema1, span=6, adjust=False)
ratio     = ema1 / ema2
MASS      = ratio.rolling(25).sum()
```

**VR (成交量变异率) 展开** (`sentiment.py:vr`):
```
prev_close = close.shift(1)
AVS        = sum(volume where close > prev_close, window=26)
BVS        = sum(volume where close < prev_close, window=26)
CVS        = sum(volume where close == prev_close, window=26)
VR         = (AVS + 0.5 × CVS) / (BVS + 0.5 × CVS) × 100
```

**CR20 展开** (`momentum.py:cr_20`):
```
mid     = (prev_high + prev_low) / 2
rise    = max(high - mid, 0)
fall    = max(mid - low, 0)
CR      = SUM(rise, 20) / SUM(fall, 20) × 100
```

---

### 1.9 价格动量/位置系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `Rank1M` | `1 − cs_rank(ret_20d)` (横截面百分位排名) | `rank_1m` | **已验证** (corr=0.998) | `momentum.py:rank_1m` / `commercial_compare.py` |
| `Price1M` | `close / SMA(close,21) - 1` | `price_1m` | **已对齐** | `momentum.py:price_1m` |
| `Price3M` | `close / SMA(close,61) - 1` | `price_3m` | **已对齐** | `momentum.py:price_3m` |
| `Price1Y` | `close / SMA(close,250) - 1` | `price_1y` | **已对齐** | `momentum.py:price_1y` |
| `fifty_two_week_close_rank` | `rank_percentile(close, 250)` | `fifty_two_week_close_rank` | **已对齐** | `momentum.py:fifty_two_week_close_rank` |
| `bear_power` | `(low - EMA(close,13)) / close` | `bear_power` | **已对齐** | `momentum.py:bear_power` |
| `bull_power` | `(high - EMA(close,13)) / close` | `bull_power` | **已对齐** | `momentum.py:bull_power` |
| `arron_up_25` | `(25 - days_since_25d_high) / 25 × 100` | `aroon_up_25` | **已对齐** (拼写 arron/aroon) | `momentum.py:aroon_up_25` |
| `arron_down_25` | `(25 - days_since_25d_low) / 25 × 100` | `aroon_down_25` | ⚠ **公式差异** (corr=0.80, 拼写 arron/aroon + 参数差异) | `momentum.py:aroon_down_25` |
| `price_no_fq` | 不复权收盘价 (adjust='none') | `price_no_fq` | **已对齐** | `missing_factors.py:price_no_fq` |

> **注意**: `Price1M/3M/1Y` 使用的是 close / SMA(close,N) - 1，**不是**简单回报率。MA 的窗口 (21/61/250) 约对应 1月/3月/1年 的交易日。
>
> **Rank1M 验证详情** (2026-05-12):
> - **确认公式**: `Rank1M = 1 − cross_sectional_percentile_rank(close / close.shift(20) − 1)`
> - 即：每只股票 20 日收益率在全市场横截面上的百分位排名，取反（高收益→高值）
> - 对 2024-06-04 的 922 只股票验证：**Pearson=0.9983, Rank=0.9999, RMSE=0.039**（值域[0,1]）
> - 全年 12 个采样点均值：corr=0.998, rank_corr≈1.0
> - **排除**: 成交量排名 (corr=-0.086)、上涨概率/win rate (corr=-0.585)、时序排名
> - **注意**: `commercial_bridge.py` 中 `MEAN(close>close.shift(1),20)` 是**错误公式**，`commercial_compare.py` 的 `1 - rank(pct=True)` 是**正确公式**

---

### 1.10 VPT 系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `single_day_VPT` | `close.pct_change() × volume` | `single_day_vpt` | **已对齐** | `momentum.py:single_day_vpt` |
| `single_day_VPT_6` | `SMA(single_day_VPT, 6)` | `single_day_vpt_6` | **已对齐** | `momentum.py:single_day_vpt_6` |
| `single_day_VPT_12` | `SMA(single_day_VPT, 12)` | `single_day_vpt_12` | **已对齐** | `momentum.py:single_day_vpt_12` |

---

### 1.11 量价均线系列

> **全量验证 (2026-05-12)**: 商业源 VEMA/VSTD/VMACD 系列与 VOL 系列**数据源不同**：
> - `VOL5~VOL240` 使用换手率 → 与我方 `vol_*` 一致 (corr>0.999)
> - `VEMA5~VEMA26` 使用**原始成交量 (raw volume)** → 与我方 `vema_*` (用 turnover_rate) 不一致
> - `VSTD10/20` 同样使用 raw volume → 与我方 `vstd_*` 不一致
>
> **深入排查结论 (多天数据)**:
> - 即使用商业CSV自带的 `volume` 列重算 `EMA(volume,5)`，与商业VEMA5的corr也仅0.83
> - 尝试EMA(vol,5)、SMA(vol,5)、EMA(vol*close)、EMA(vol)/close等均无法匹配
> - **商业VEMA使用了与CSV中volume列不同的成交量数据源**，无法从CSV本身复现。建议标记为黑盒。

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `VEMA5` | `EMA(raw_volume, span=5, adjust=False)` | `vema_5` (我方用 turnover_rate) | ⚠ **数据源不同** | `volume.py:vema_5` |
| `VEMA10` | `EMA(raw_volume, span=10, adjust=False)` | `vema_10` | ⚠ **数据源不同** | `volume.py:vema_10` |
| `VEMA12` | `EMA(raw_volume, span=12, adjust=False)` | `vema_12` | ⚠ **数据源不同** | `volume.py:vema_12` |
| `VEMA26` | `EMA(raw_volume, span=26, adjust=False)` | `vema_26` | ⚠ **数据源不同** | `volume.py:vema_26` |
| `TVMA6` | `SMA(amount, 6)` | `tvma_6` | **已对齐** | `volume.py:tvma_6` |
| `TVMA20` | `SMA(amount, 20)` | `tvma_20` | **已对齐** | `volume.py:tvma_20` |
| `TVSTD6` | `std(amount, 6)` | `tvstd_6` | **已对齐** | `volume.py:tvstd_6` |
| `TVSTD20` | `std(amount, 20)` | `tvstd_20` | **已对齐** | `volume.py:tvstd_20` |

---

## 二、成交量/换手率类 (Volume)

> **数据源优先级**: 成交量类因子优先使用 `turnover_rate`（换手率），若不可用则回退到 `volume`（成交量）。
>
> **值域说明**: 商业CSV中VOL系列的值约为 0.4-1.0，远小于原始成交量（~20M股的SMA）。这表明商业源实际使用的是**换手率**（`turnover_rate`，典型值 ~0.5-5%）的移动平均，而非原始 `volume`。我方 `volume.py` 的实现 `series = turnover_rate if present else volume` 与此一致。

### 2.1 成交量均线系列 (VOL)

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `VOL5` | `SMA(turnover_rate, 5)` | `vol_5` | **已对齐** | `volume.py:vol_5` |
| `VOL10` | `SMA(turnover_rate, 10)` | `vol_10` | **已对齐** | `volume.py:vol_10` |
| `VOL20` | `SMA(turnover_rate, 20)` | `vol_20` | **已对齐** | `volume.py:vol_20` |
| `VOL60` | `SMA(turnover_rate, 60)` | `vol_60` | **已对齐** | `volume.py:vol_60` |
| `VOL120` | `SMA(turnover_rate, 120)` | `vol_120` | **已对齐** | `volume.py:vol_120` |
| `VOL240` | `SMA(turnover_rate, 240)` | `vol_240` | **已对齐** | `volume.py:vol_240` |

### 2.2 成交量偏离系列 (DAVOL)

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `DAVOL5` | `SMA(volume,5) / SMA(volume,120)` | `davol_5` | **已对齐** | `volume.py:davol_5` |
| `DAVOL10` | `SMA(volume,10) / SMA(volume,120)` | `davol_10` | **已对齐** | `volume.py:davol_10` |
| `DAVOL20` | `SMA(volume,20) / SMA(volume,120)` | `davol_20` | **已对齐** | `volume.py:davol_20` |

### 2.3 成交量变动率系列 (VROC)

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `VROC6` | `(vol - vol.shift(5)) / vol.shift(5) × 100` | `vroc_6` | **已对齐** | `volume.py:a_vroc_6` |
| `VROC12` | `(vol - vol.shift(11)) / vol.shift(11) × 100` | `vroc_12` | **已对齐** | `volume.py:vroc_12` |

### 2.4 成交量标准差系列 (VSTD)

> **注意**: VSTD 与 VEMA 相同，商业源使用原始成交量 (raw volume) 而非换手率。全量验证 corr=0.67-0.74，ScaleR=2.3-3.3x。

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `VSTD10` | `volume.rolling(10).std()`（raw volume） | `vstd_10`（我方用 turnover_rate） | ⚠ **数据源不同** | `volume.py:a_vstd_10` |
| `VSTD20` | `volume.rolling(20).std()`（raw volume） | `vstd_20`（我方用 turnover_rate） | ⚠ **数据源不同** | `volume.py:a_vstd_20` |

### 2.5 资金流/换手系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `VOSC` | `(EMA(vol,12)-EMA(vol,26))/EMA(vol,26)×100` | `vosc` | **已对齐** | `volume.py:vosc` |
| `money_flow_20` | `SMA(amount, 20)` | `money_flow_20` | **已对齐** | `volume.py:money_flow_20` |
| `Volume1M` | `vol/SMA(vol,20) × SMA(ret,20)` | `volume_1m` | ⚠ **单位差异** (corr=0.10, ScaleR=1.3e11) | `momentum.py:volume_1m` |
| `share_turnover_monthly` | `turnover_rate.rolling(20).mean()` | `share_turnover_monthly` | ⚠ **公式差异** (corr=0.87, ScaleR=2.5x) | `technical.py:share_turnover_monthly` |
| `average_share_turnover_annual` | `turnover_rate.rolling(240).mean()` | `average_share_turnover_annual` | **已对齐** | `technical.py:average_share_turnover_annual` |
| `average_share_turnover_quarterly` | `turnover_rate.rolling(60).mean()` | `average_share_turnover_quarterly` | ⚠ **公式差异** (corr=0.89, ScaleR=2.5x) | `financial_ratios.py:average_share_turnover_quarterly` |
| `turnover_volatility` | `std(turnover_rate, 20)` | `turnover_volatility` | **已对齐** | `sentiment.py:turnover_volatility` |

---

## 三、估值/市值类 (Valuation & Size)

### 3.1 市值系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `market_cap` | 总市值 (亿元) | `market_cap` | **已对齐** | `style_value.py:market_cap` |
| `circulating_market_cap` | 流通市值 (亿元) | `circulating_market_cap` | **已对齐** | `style_value.py:circulating_market_cap` |
| `size` | `zscore(ln(market_cap))` | `size` | **已对齐** | `barra.py:size` |
| `non_linear_size` | `size³ - 0.5×size` (Barra 非线性市值) | `non_linear_size` | ⚠ **公式差异** (corr=-0.41, Barra 正交化差异) | `barra.py:non_linear_size` |
| `cube_of_size` | `ln(market_cap)³` | `cube_of_size` | ⚠ **公式差异** (corr=-0.36) | `style_value.py:cube_of_size` |
| `natural_log_of_market_cap` | `ln(market_cap)` | `natural_log_of_market_cap` | **已对齐** | `style_value.py` |

> **注意**: `non_linear_size` 在 Barra CNE5 中的公式为 `size³` 后对 `size` 正交化（残差）。简化实现的 `size³ - 0.5×size` 是一个近似。

### 3.2 估值系列

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `earnings_to_price_ratio` | `1 / PE` ≈ 净利润TTM / 市值 | `earnings_yield` (Barra) | **语义等价** | `barra.py:earnings_yield` |
| `earnings_yield` | `净利润TTM / market_cap` | `earnings_yield` | ⚠ **数据源差异** (corr=0.30-0.45) | `barra.py:earnings_yield` |
| `book_to_price_ratio` | `净资产 / market_cap` | `book_to_price` (Barra) | **语义等价** | `barra.py:book_to_price` |
| `cash_earnings_to_price_ratio` | `经营CF / market_cap` | `cash_earnings_to_price_ratio` | **已对齐** | `financial_ratios_extra.py:cash_earnings_to_price_ratio` |
| `cash_flow_to_price_ratio` | `1 / PCF` | `cash_flow_to_price_ratio` | ⚠ **数据源差异** (corr=0.24) | `financials.py:cash_flow_to_price_ratio` |
| `PEG` | `PE / (归母净利润增长率 × 100)` | `PEG` | ⚠ **数据源差异** (corr=0.08, ScaleR 不稳定) | `financials.py:PEG` |

---

## 四、财报基本面类 (Financial/Fundamental)

### 4.1 盈利能力

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `EBIT` | `净利润 + 所得税 + 利息支出` | `ebit` | ⚠ **公式差异** (corr=0.93, ScaleR=7.4x) | `financials.py:ebit` |
| `EBITDA` | `EBIT + 折旧 + 摊销` | `ebitda` | ⚠ **公式差异** (corr=0.95, ScaleR=3.0x) | `financials.py:ebitda` |
| `total_profit_ttm` | `利润总额(TTM)` | `total_profit_ttm` | **已对齐** | `financials.py` |
| `net_profit_ttm` | `净利润(TTM)`: 优先扣非>归母>净利润, 4Q求和 | `net_profit_ttm` | △ **数据源差异** | `financials.py:net_profit_ttm` |
| `gross_profit_ttm` | `毛利(TTM) = 营收TTM - 营业成本TTM` | `gross_profit_ttm` | **已对齐** | `financials.py` |
| `operating_profit_ttm` | `营业利润(TTM)`: 4Q求和 | `operating_profit_ttm` | △ **数据源差异** | `financials.py:operating_profit_ttm` |
| `operating_revenue_ttm` | `营业收入(TTM)`: 4Q求和 | `operating_revenue_ttm` | △ **数据源差异** | `financials.py:operating_revenue_ttm` |
| `total_operating_revenue_ttm` | `营业总收入(TTM)`: 4Q求和 (优先 total_revenue, 回退 operating_revenue) | `total_operating_revenue_ttm` | △ **数据源差异** | `financials.py:total_operating_revenue_ttm` |
| `gross_income_ratio` | `销售毛利率 = (营收-营业成本)/营收` | `gross_income_ratio` | **已对齐** | `financials.py` |
| `profit_margin_ttm` | `净利润TTM / 营收TTM` | `net_profit_margin_pct` | **语义等价** | `financials.py` |
| `net_profit_ratio` | `净利润率 = 净利润TTM/营收TTM` | `net_profit_ratio` | **已对齐** | `style_quality.py` |
| `operating_profit_ratio` | `营业利润率 = 营业利润TTM/营收TTM` | `operating_profit_ratio` | **已对齐** | `style_quality.py` |
| `operating_profit_to_operating_revenue` | `营业利润TTM / 营业总收入TTM` | `operating_profit_to_operating_revenue` | **已对齐** | `financial_ratios.py`, `style_quality.py` |
| `operating_profit_to_total_profit` | `营业利润 / 利润总额` | `operating_profit_to_total_profit` | **已对齐** | `financial_ratios.py` |
| `ROAEBITTTM` | `(利润总额TTM+利息TTM) / 平均总资产` | `ROAEBITTTM` | **已对齐** | `style_quality.py` |
| `net_profit_to_total_operate_revenue_ttm` | `净利润TTM / 营业总收入TTM` | `net_profit_to_total_operate_revenue_ttm` | **已对齐** | `financial_ratios.py` |
| `total_profit_to_cost_ratio` | `利润总额 / 营业总成本` | `total_profit_to_cost_ratio` | **已对齐** | `financial_ratios.py`, `style_quality.py` |
| `OperateNetIncome` | `经营活动净收益` | `OperateNetIncome` | **已对齐** | `financials.py` |

### 4.2 每股指标

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `eps_ttm` | `归母净利润TTM / 总股本` | `eps_ttm` | ⚠ **数据源差异** (corr=0.50) | `financials.py` |
| `net_asset_per_share` | `归母权益 / 总股本` | `net_asset_per_share` | **已修复** (2026-05-12: 移除 other_equity_instruments 双重扣除) | `financials.py` |
| `operating_revenue_per_share` | `营业收入 / 总股本` | `operating_revenue_per_share` | **已对齐** | `financials.py` |
| `operating_revenue_per_share_ttm` | `营收TTM / 总股本` | `operating_revenue_per_share_ttm` | **已对齐** | `financials.py` |
| `total_operating_revenue_per_share` | `营业总收入 / 总股本` | `total_operating_revenue_per_share` | **已对齐** | `financial_ratios.py`, `financials.py` |
| `total_operating_revenue_per_share_ttm` | `营业总收入TTM / 总股本` | `total_operating_revenue_per_share_ttm` | **已对齐** | `financial_ratios.py`, `financials.py` |
| `operating_profit_per_share` | `营业利润 / 总股本` | `operating_profit_per_share` | **已对齐** | `financials.py` |
| `operating_profit_per_share_ttm` | `营业利润TTM / 总股本` | `operating_profit_per_share_ttm` | **已对齐** | `financials.py` |
| `capital_reserve_fund_per_share` | `资本公积金 / 总股本` | `capital_reserve_fund_per_share` | **已对齐** | `financials.py` |
| `surplus_reserve_fund_per_share` | `盈余公积金 / 总股本` | `surplus_reserve_fund_per_share` | **已对齐** | `financials.py` |
| `retained_earnings_per_share` | `(盈余公积+未分配利润) / 总股本` | `retained_earnings_per_share` | **已对齐** | `financials.py` |
| `retained_profit_per_share` | `未分配利润 / 总股本` | `retained_profit_per_share` | **已对齐** | `financials.py` |
| `cash_and_equivalents_per_share` | `货币资金 / 总股本` | `cash_and_equivalents_per_share` | **已对齐** | `financials.py` |
| `cashflow_per_share_ttm` | `现金流量净额TTM / 总股本` | `cashflow_per_share_ttm` | **已对齐** | `financials.py` |

### 4.3 现金流比率

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `net_operate_cash_flow_per_share` | `经营CF / 总股本` | `net_operate_cash_flow_per_share` | **已对齐** | `financials.py` |
| `net_operate_cash_flow_ttm` | `经营CF TTM` | `net_operate_cash_flow_ttm` | **已对齐** | `financials.py` |
| `net_invest_cash_flow_ttm` | `投资CF TTM` | `net_invest_cash_flow_ttm` | **已对齐** | `financials.py` |
| `net_finance_cash_flow_ttm` | `筹资CF TTM` | `net_finance_cash_flow_ttm` | **已对齐** | `financials.py` |
| `net_operate_cash_flow_to_operate_income` | `经营CF / 营业利润` | `ocf_to_op_profit` | **语义等价** | `financials.py:ocf_to_op_profit` |
| `net_operate_cash_flow_to_total_liability` | `经营CF TTM / 总负债` | `net_operate_cash_flow_to_total_liability` | **已对齐** | `financial_ratios_extra.py` |
| `net_operate_cash_flow_to_total_current_liability` | `经营CF TTM / 流动负债` | `net_operate_cash_flow_to_total_current_liability` | **已对齐** | `financial_ratios_extra.py` |
| `net_operate_cash_flow_to_asset` | `经营CF TTM / 总资产` | `net_operate_cash_flow_to_asset` | **已对齐** | `style_quality.py` |
| `net_operate_cash_flow_to_net_debt` | `经营CF TTM / (总负债-货币资金)` | `net_operate_cash_flow_to_net_debt` | **已对齐** | `financial_ratios_extra.py` |
| `net_operating_cash_flow_coverage` | `经营CF / 总负债` | `net_operating_cash_flow_coverage` | **已对齐** | `financial_ratios_extra.py`, `style_quality.py` |
| `goods_sale_and_service_render_cash_ttm` | `销售收现TTM` | `goods_sale_and_service_render_cash_ttm` | **已对齐** | `financials.py` |
| `goods_service_cash_to_operating_revenue_ttm` | `销售收现/营收比` | `goods_service_cash_to_operating_revenue_ttm` | **已对齐** | `financials.py`, `style_quality.py` |
| `cash_rate_of_sales` | `经营CF_TTM / 营收TTM` | `cash_rate_of_sales` | **已对齐** | `style_quality.py` |

### 4.4 资产负债/杠杆

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `debt_to_asset_ratio` | `总负债 / 总资产` | `debt_to_asset_ratio` | **已对齐** | `style_quality.py` |
| `debt_to_assets` | `总负债 / 总资产` (同 debtor_asset) | `debt_to_asset_ratio` | 重复 | — |
| `debt_to_equity_ratio` | `总负债 / 总权益` | `debt_to_equity_ratio` | **已对齐** | `style_quality.py` |
| `debt_to_tangible_equity_ratio` | `总负债 / (总权益-无形资产-商誉)` | `debt_to_tangible_equity_ratio` | ⚠ **公式差异** (跨日期不稳定, corr=-0.61~0.59) | `style_quality.py` |
| `long_debt_to_asset_ratio` | `长期负债 / 总资产` | `long_debt_to_asset_ratio` | **已对齐** | `financial_ratios_extra.py`, `style_quality.py` |
| `long_debt_to_working_capital_ratio` | `长期负债 / (流动资产-流动负债)` | `long_debt_to_working_capital_ratio` | **已对齐** | `financial_ratios_extra.py`, `style_quality.py` |
| `equity_to_asset_ratio` | `总权益 / 总资产` | `equity_ratio` (Barra) | **语义等价** | `style_quality.py:equity_ratio` |
| `equity_to_fixed_asset_ratio` | `总权益 / (固定资产+在建+工程物资)` | `equity_to_fixed_asset_ratio` | **已对齐** | `style_quality.py` |
| `book_leverage` | `总负债 / 总资产` | `debt_to_asset_ratio` | 重复 | — |
| `leverage` | `总负债 / 总资产` (Barra CNE6) | `leverage` | ⚠ **公式差异** (corr=0.77-0.85, ScaleR=0.26) | `barra.py:leverage` |
| `market_leverage` | `非流动负债 / (非流动负债+market_cap)` | `MLEV` | **语义等价** | `style_quality.py:MLEV`, `missing_factors.py:market_leverage` |
| `MLEV` | 市场杠杆 | `MLEV` | **已对齐** | `style_quality.py:MLEV` |
| `fixed_asset_ratio` | `(固定资产+在建+工程物资) / 总资产` | `fixed_asset_ratio` | **已对齐** | `style_quality.py` |

### 4.5 流动性

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `current_ratio` | `流动资产 / 流动负债` | `current_ratio` | **已对齐** | `financial_ratios_extra.py`, `style_quality.py` |
| `quick_ratio` | `(流动资产-存货) / 流动负债` | `quick_ratio` | ⚠ **公式差异** (corr=-0.15, ScaleR=0.13, 分子分母定义不同) | `financial_ratios_extra.py`, `style_quality.py` |
| `super_quick_ratio` | `(货币资金+交易性金融资产) / 流动负债` | `super_quick_ratio` | **已对齐** | `financial_ratios_extra.py` |
| `cash_to_current_liability` | `货币资金 / 4季度平均流动负债` | `cash_to_current_liability` | **已对齐** | `style_quality.py` |
| `liquidity` | Barra 流动性: `0.35×ln(月换手)+0.35×ln(季换手)+0.30×ln(年换手)` | `liquidity_barra` | **语义等价** | `barra.py:liquidity_barra` |
| `interest_carry_current_liability` | 带息流动负债 | `interest_carry_current_liability` | **已对齐** | `financials.py` |
| `interest_free_current_liability` | 无息流动负债 | `interest_free_current_liability` | **已对齐** | `financials.py` |

### 4.6 周转率

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `asset_turnover_ttm` | `营收TTM / 平均总资产` | `asset_turnover_ttm`, `total_asset_turnover_rate` | **已对齐** | `financial_ratios_extra.py`, `style_quality.py` |
| `equity_turnover_rate` | `总权益 / 营收TTM` | `equity_turnover_rate` | **已修复** (2026-05-12: 公式反转为总权益/营收TTM，rank_corr 从 -0.98 归正) | `style_quality.py` |
| `fixed_assets_turnover_rate` | `营收TTM / 平均(固定资产+在建+工程物资)` | `fixed_assets_turnover_rate` | **已对齐** | `style_quality.py` |
| `total_asset_turnover_rate` | `营收TTM / 平均总资产` | `total_asset_turnover_rate` | **已对齐** | `style_quality.py` |
| `current_asset_turnover_rate` | `营收TTM / 4Q平均流动资产` | `current_asset_turnover_rate` | **已对齐** | `style_quality.py` |
| `inventory_turnover_rate` | `营业成本 / (存货+存货.shift(1))/2` | `inventory_turnover_rate` | **已对齐** | `financial_ratios_extra.py`, `style_quality.py` |
| `inventory_turnover_days` | `365 / inventory_turnover_rate` | `inventory_turnover_days` | **已对齐** | `style_quality.py` |
| `account_receivable_turnover_rate` | `营收TTM / 平均(应收+应收票据+预收+合同负债)` | `account_receivable_turnover_rate` | **已对齐** | `style_quality.py` |
| `account_receivable_turnover_days` | `360 / account_receivable_turnover_rate` | `account_receivable_turnover_days` | **已对齐** | `style_quality.py` |
| `accounts_payable_turnover_rate` | `营业成本TTM / 平均(应付+应付票据+预付)` | `accounts_payable_turnover_rate` | **已对齐** | `style_quality.py` |
| `accounts_payable_turnover_days` | `360 / accounts_payable_turnover_rate` | `accounts_payable_turnover_days` | **已对齐** | `style_quality.py` |
| `OperatingCycle` | `存货周转天数 + 应收账款周转天数` | `OperatingCycle` | **已对齐** | `style_quality.py` |

### 4.7 费用率

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `administration_expense_ttm` | `管理费用TTM` | `administration_expense_ttm` | **已对齐** | `financials.py` |
| `admin_expense_rate` | `管理费用TTM / 营业总收入TTM` | `admin_expense_rate` | **已对齐** | `style_quality.py` |
| `financial_expense_ttm` | `财务费用TTM` | `financial_expense_ttm` | **已对齐** | `financials.py` |
| `financial_expense_rate` | `财务费用TTM / 营业总收入TTM` | `financial_expense_rate` | **已对齐** | `style_quality.py` |
| `sale_expense_ttm` | `销售费用TTM` | `sale_expense_ttm` | **已对齐** | `financials.py` |
| `sale_expense_to_operating_revenue` | `销售费用TTM / 营业总收入TTM` | `sale_expense_to_operating_revenue` | **已对齐** | `financial_ratios.py`, `style_quality.py` |
| `net_interest_expense` | `利息支出 - 利息收入` | `net_interest_expense` | **已对齐** | `financials.py` |
| `operating_cost_to_operating_revenue_ratio` | `营业成本TTM / 营业总收入TTM` | `operating_cost_to_operating_revenue_ratio` | **已对齐** | `financial_ratios.py`, `style_quality.py` |
| `operating_tax_to_operating_revenue_ratio_ttm` | `营业税金TTM / 营业总收入TTM` | `operating_tax_to_operating_revenue_ratio_ttm` | **已对齐** | `style_quality.py` |
| `operating_cost_ttm` | `营业成本TTM` | `operating_cost_ttm` | **已对齐** | `financials.py` |
| `total_operating_cost_ttm` | `营业总成本TTM` | `total_operating_cost_ttm` | **已对齐** | `financial_ratios.py`, `financials.py` |

### 4.8 其他财报

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `net_debt` | `(短借+长借+应付债券) - 货币资金` | `net_debt` | **已对齐** | `financials.py` |
| `net_working_capital` | `流动资产 - 流动负债` | `net_working_capital` | **已对齐** | `financials.py` |
| `financial_assets` | `货币+交易金融+应收票据+应收利息+应收股利+可供出售+持有至到期` | `financial_assets` | **已对齐** | `financials.py` |
| `financial_liability` | `有息负债合计` | `financial_liability` | **已对齐** | `financials.py` |
| `operating_assets` | `总资产 - 金融资产` | `operating_assets` | **已对齐** | `financials.py` |
| `operating_liability` | `总负债 - 金融负债` | `operating_liability` | **已对齐** | `financials.py` |
| `non_current_asset_ratio` | `非流动资产 / 总资产` | `non_current_asset_ratio` | **已对齐** | `financial_ratios.py`, `style_quality.py` |
| `intangible_asset_ratio` | `(无形资产+研发+商誉) / 总资产` | `intangible_asset_ratio` | **已对齐** | `style_quality.py` |
| `retained_earnings` | `盈余公积金 + 未分配利润` | `retained_earnings` | **已对齐** | `financials.py` |
| `asset_impairment_loss_ttm` | `\|资产减值损失\| TTM` | `asset_impairment_loss_ttm` | **已对齐** | `financials.py` |
| `non_recurring_gain_loss` | `归母净利润 - 扣非净利润` | `non_recurring_gain_loss` | **已对齐** | `financials.py` |
| `adjusted_profit_to_total_profit` | `扣非净利润 / 利润总额` | `adjusted_profit_to_total_profit` | **已对齐** | `style_quality.py` |
| `invest_income_associates_to_total_profit` | `关联投资收益 / 利润总额` | `invest_income_associates_to_total_profit` | **语义等价** | `style_quality.py` |
| `net_non_operating_income_to_total_profit` | `(非经常性收入-非经常性支出) / 利润总额` | `net_non_operating_income_to_total_profit` | **已注册, 未入缓存** | `style_quality.py` |
| `non_operating_net_profit_ttm` | `营业外收支净额TTM` | `non_operating_net_profit_ttm` | **已对齐** | `financials.py` |

> **TTM 财务因子验证** (2026-05-12, 双日期全量900股): 商业源 TTM 因子与我方相关性按类型分层：
> - 营收类（operating_revenue_ttm, total_operating_revenue_ttm）: corr=0.987-0.997 ✅ **良好**
> - 利润类（total_profit_ttm, net_profit_ttm, operating_profit_ttm）: corr=0.82-0.99 ✅ **中等偏上**
> - 每股指标类（eps_ttm, operating_profit_per_share）: corr=0.47-0.92 ⚠ **差异大**（net_asset_per_share 已修复 double-subtraction bug，待重新验证）
> - 增长率类（earnings_growth, operating_profit_growth_rate）: corr < 0.1 ❌ **不相关**
> - 主要原因是**财报数据源不同**（商业源可能使用日级推算数据，我方使用季度财报）
> - 跨日期稳定性好（多数因子两日期 corr 变化 < 0.05），但 roe_ttm 例外（01-02 corr=-0.58, 07-01 corr=0.98），怀疑 2024-01-02 有数据问题
| `value_change_profit_ttm` | `公允价值变动收益TTM` | `value_change_profit_ttm` | **已对齐** | `financials.py` |
| `np_parent_company_owners_ttm` | `归母净利润TTM` | `np_parent_company_owners_ttm` | **已对齐** | `financials.py` |
| `margin_stability` | `mean(毛利率)/std(毛利率)` 滚动32季 | `margin_stability` | **已对齐** | `style_quality.py:margin_stability` |

### 4.9 成长性

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `operating_revenue_growth_rate` | `(营收 - 营收.shift(4)) / \|营收.shift(4)\|` | `revenue_growth` | **语义等价** | `style_growth.py:revenue_growth` |
| `net_profit_growth_rate` | `净利润同比增长` | `earnings_growth` | **语义等价** | `style_growth.py:earnings_growth` |
| `total_profit_growth_rate` | `利润总额增长率 (TTM对比)` | `total_profit_growth_rate` | ⚠ **数据源差异** (corr≈0) | `financials.py` |
| `total_asset_growth_rate` | `(总资产-总资产.shift(4)) / \|总资产.shift(4)\|` | `total_asset_growth_rate` | ⚠ **公式差异** (corr=0.61-0.81) | `financial_ratios.py`, `financials.py` |
| `net_asset_growth_rate` | `净资产增长率 (shift 3, 季度环比)` | `net_asset_growth_rate` | ⚠ **跨日期不稳定** (corr=0.35-0.95) | `financials.py` |
| `np_parent_company_owners_growth_rate` | `归母净利润增长率` | `np_parent_growth` | **语义等价** | `style_growth.py:np_parent_growth` |
| `operating_profit_growth_rate` | `营业利润TTM / 营业利润TTM.shift(4) - 1` | `operating_profit_growth_rate` | ⚠ **数据源差异** (corr≈0, UNCORRELATED) | `financial_ratios.py`, `style_quality.py` |
| `financing_cash_growth_rate` | `筹资CFTTM / 筹资CFTTM.shift(4) - 1` | `financing_cash_growth_rate` | ⚠ **数据源差异** (corr=0.24, UNCORRELATED) | `financials.py` |
| `net_operate_cashflow_growth_rate` | `经营CFTTM / 经营CFTTM.shift(4) - 1` | `net_operate_cashflow_growth_rate` | ⚠ **数据源差异** (corr≈0, UNCORRELATED) | `financials.py` |
| `earnings_growth` | `盈利增长率 (YoY)` | `earnings_growth` | ⚠ **数据源差异** (corr≈0, UNCORRELATED) | `style_growth.py:earnings_growth` |
| `sales_growth` | `营收增长率 (YoY)` | `sales_growth` | **已对齐** | `financial_ratios.py:sales_growth` |
| `growth` | Barra CNE6 成长: 营收增长率综合 | `growth` | ⚠ **公式差异** (corr=-0.07, 成分权重完全不同) | `barra.py:growth` |

### 4.10 预测数据

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `short_term_predicted_earnings_growth` | `(预测EPS - 实际EPS) / \|实际EPS\|` | `short_term_predicted_earnings_growth` | **已对齐** | `financials.py` |
| `long_term_predicted_earnings_growth` | `(下年预测EPS - 当年预测EPS) / \|当年预测EPS\|` | `long_term_predicted_earnings_growth` | **已对齐** | `financials.py` |
| `predicted_earnings_to_price_ratio` | `预测EPS / close` | `predicted_earnings_to_price_ratio` | **已对齐** | `financials.py` |

---

## 五、风险/波动率类 (Risk)

### 5.1 贝塔/波动率

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `beta` | `EWM_cov(r_i, r_m) / EWM_var(r_m)`, halflife=63, window=252 | `beta` | ⚠ **参数差异** (corr=0.39, 仅1日期有数据) | `barra.py:beta` |
| `raw_beta` | `rolling_cov(r_i, r_m) / rolling_var(r_m)`, 252日 OLS (无EWM) | `raw_beta` | ⚠ **参数差异** (corr=0.69) | `risk_extra.py:raw_beta`, `barra.py:raw_beta` |
| `residual_volatility` | `0.74×daily_std + 0.16×cumulative_range + 0.10×historical_sigma` | `residual_volatility` | ⚠ **公式差异** (corr=0.49, ScaleR=0.007) | `barra.py:residual_volatility` |
| `historical_sigma` | `std(daily_return) × sqrt(252)` | `historical_sigma` | ⚠ **公式差异** (corr=0.23-0.94, ScaleR=16-110x) | `barra.py:historical_sigma` |
| `cumulative_range` | `(H-L)/close.shift(1)` 的 252日滚动均值 | `cumulative_range` | ⚠ **公式差异** (corr=0.24-0.36, ScaleR=0.02) | `barra.py:cumulative_range` |

**残差波动率展开**:
```
daily_std         = std(r_i - r_f, 252) × sqrt(252)
cumulative_range  = mean((high-low)/close.shift(1), 252)
historical_sigma   = std(r_i, 252) × sqrt(252)
RES_VOL           = 0.74×daily_std + 0.16×cumulative_range + 0.10×historical_sigma
```

### 5.2 矩统计

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `Variance20` | `var(pct_change, 20) × 252` | `variance_20` | **已对齐** | `risk.py:variance_20` |
| `Variance60` | `var(pct_change, 60) × 252` | `variance_60` | **已对齐** | `risk.py:variance_60` |
| `Variance120` | `var(pct_change, 120) × 252` | `variance_120` | **已对齐** | `risk.py:variance_120` |
| `Skewness20` | `skew(pct_change, 20)` | `skewness_20` | **已对齐** | `risk.py:skewness_20` |
| `Skewness60` | `skew(pct_change, 60)` | `skewness_60` | **已对齐** | `risk.py:skewness_60` |
| `Skewness120` | `skew(pct_change, 120)` | `skewness_120` | **已对齐** | `risk.py:skewness_120` |
| `Kurtosis20` | `kurt(pct_change, 20)` | `kurtosis_20` | **已对齐** | `risk.py:kurtosis_20` |
| `Kurtosis60` | `kurt(pct_change, 60)` | `kurtosis_60` | **已对齐** | `risk.py:kurtosis_60` |
| `Kurtosis120` | `kurt(pct_change, 120)` | `kurtosis_120` | **已对齐** | `risk.py:kurtosis_120` |

### 5.3 夏普比率

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `sharpe_ratio_20` | `(roll_mean(ret,20) − rf_d) / roll_std(ret,20) × sqrt(252)` | `sharpe_ratio_20` | **部分对齐** (Pearson=0.75, Rank=0.92) | `risk.py:sharpe_ratio_20` / `backfill.py` |
| `sharpe_ratio_60` | 同, window=60 | `sharpe_ratio_60` | **部分对齐** | `risk.py:sharpe_ratio_60` |
| `sharpe_ratio_120` | 同, window=120 | `sharpe_ratio_120` | **部分对齐** | `risk.py:sharpe_ratio_120` |

> **2026-05-12 验证**: 对 922 只股票测试 12+ 种公式变体，排名相关性可达 0.92，但绝对值有系统性偏差。
>
> **最佳公式**: `(roll_mean(ret, 20) − rf_daily) / roll_std(ret, 20) × sqrt(252)`，`rf_daily = 0.03/252`
> 
> **各变体对比** (2024-06-04, N=922):
> | 变体 | Pearson | Rank corr | 说明 |
> |---|---|---|---|
> | `mean/std × √252` (无 rf) | 0.747 | 0.916 | `commercial_compare.py` 当前实现 |
> | `(mean − rf_d)/std × √252` | 0.748 | **0.919** | `backfill.py` 实现，**排名最优** |
> | `(mean×252 − 0.03)/(std×√252)` | 0.748 | 0.919 | `risk.py` 实现，等价于上 |
> | `mean/ewm_std(hl10) × √252` | **0.769** | 0.866 | EWM 提升 Pearson 但降 rank |
> | `log_ret mean/std × √252` | 0.759 | 0.872 | 对数回报略降 |
> | `mean/std` (不年化) | 0.747 | 0.916 | 年化因子不影响 rank |
>
> **跨日期稳定性** (全年 12 个采样点): rank_corr 均值=**0.954** (min=0.78, max=0.999), Pearson 均值=0.32
>
> **核心结论**:
> 1. 公式方向正确，排序有效（rank corr 均值 0.95）
> 2. lb 无风险利率 (3%) 的加入提升 rank corr ~0.003，确认商业使用了 rf
> 3. EWM 标准差提升 Pearson 但降低 rank，不建议替换
> 4. 剩余偏差可能来自：不同底层行情数据源 (Wind vs akshare)、极端值 Winsorize 处理、窗口 min_periods 差异
> 5. 之前报告中 corr=0.038 来自不同日期/数据源对比，现已显著改善

### 5.4 价格动量/强度

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `maximum_margin` | `pct_change.rolling(20, min_periods=5).max()` | `maximum_margin` | ⚠ **公式差异** (corr=0.48, ScaleR=32) | `risk_extra.py:maximum_margin` |
| `relative_strength` | `cumprod(1+stock_ret) / cumprod(1+market_ret)` | `relative_strength` | ⚠ **公式差异** (corr=0.41-0.92, ScaleR=883-1149) | `risk_extra.py:relative_strength` |
| `momentum` | Barra动量: `ln(close/shift(1)).shift(21).ewm(halflife=126).mean()` | `momentum` | ⚠ **参数微调** (corr=0.88-0.98, ScaleR=0.0016) | `barra.py:momentum` |

---

## 六、Beneish / 质量侦测类 (Quality)

这些因子来自 Beneish M-Score (1999) 等财报质量侦测模型。

> **全量验证**: 全部 Beneish 因子在双日期验证中均为 UNCORRELATED (corr<0.35)。
> 主要原因是底层财务数据源不同（Wind vs akshare）以及 TTM 推算方法差异。
> 因数据源依赖，无法通过公式调整完全消除差异。

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `DSRI` | `(AR/Revenue)_t / (AR/Revenue)_t-4` (应收账款指数) | `DSRI` | ⚠ **数据源差异** (corr=0.04-0.61) | `style_quality.py:DSRI` |
| `GMI` | `GrossMargin_t-4 / GrossMargin_t` (毛利率指数) | `GMI` | ⚠ **数据源差异** (corr=0.03-0.06) | `style_quality.py:GMI` |
| `SGAI` | `(SGA/Revenue)_t / (SGA/Revenue)_t-4` (SGA费用指数) | `SGAI` | ⚠ **数据源差异** (corr=0.05-0.22) | `style_quality.py:SGAI` |
| `SGI` | `Revenue_t / Revenue_t-4` (营收指数) | `SGI` | ⚠ **数据源差异** (corr=-0.21~0.01) | `style_quality.py:SGI` |
| `LVGI` | `DAR_t / DAR_t-4`, DAR=总负债/总资产 (杠杆指数) | `LVGI` | ⚠ **数据源差异** (corr=0.06-0.16) | `style_quality.py:LVGI` |
| `ACCA` | `CFO/TotalAssets - ROA_TTM` (应计项目) | `ACCA` | ⚠ **数据源差异** (corr=0.31-0.35) | `style_quality.py:ACCA` |

### 6.1 ROE/ROA/ROIC

| 商业因子 | 精确推断公式 | 我方等价因子 | 映射 | 代码验证 |
|---|---|---|---|---|
| `roe_ttm` | `净利润TTM / avg(净资产, 净资产.shift(1))` | `roe_ttm` | ⚠ **跨日期不稳定** (01-02 corr=-0.58, 07-01 corr=0.98) | `financial_ratios_extra.py`, `style_quality.py` |
| `roa_ttm` | `净利润TTM / avg(总资产, 总资产.shift(1))` | `roa_ttm` | ⚠ **公式差异** (corr=0.80-0.87, ScaleR=1.87) | `financial_ratios_extra.py`, `style_quality.py` |
| `roic_ttm` | `营业利润×0.75 / ((总负债-货币)+总权益)` | `roic_ttm` | ⚠ **公式差异** (corr=0.65-0.81) | `financial_ratios_extra.py` |
| `rnoa_ttm` | `经营利润TTM / 平均净经营资产` | `rnoa_ttm` | ⚠ **数据源差异** (corr≈0) | `financials.py:rnoa_ttm` |

---

## 七、商业独有且我方仍缺少的因子 (13个)

以下因子在当前代码审计后**仍确认缺少**（既无注册也无等价实现）：

### 7.1 需额外数据源 (3个)

| 因子名 | 公式 | 优先级 | 缺什么 |
|---|---|---|---|
| `long_term_debt_to_asset_ratio` | 长期负债/总资产（可能与 long_debt 重复） | 低 | 确认是否语义重复 |
| `total_asset_turnover_rate` (comm_only版) | 与 asset_turnover_ttm 重复 | 低 | 商业源重复列 |
| `net_operating_cash_flow_coverage` (comm_only版) | 经营CF/总负债 | 低 | 已注册风格品质模块，确认输出 |

### 7.2 重复列/无需新增 (6个)

| 因子名 | 说明 |
|---|---|
| `debt_to_assets` | 同 `debt_to_asset_ratio` |
| `debt_to_asset_ratio` (别名) | 同 `debt_to_asset_ratio` |
| `book_leverage` | 同 `debt_to_asset_ratio` |
| `daily_standard_deviation` | 近似 `historical_sigma` |
| `total_asset_turnover_rate` | 同 `asset_turnover_ttm` |
| `predicted_earnings_to_price_ratio` (重复) | 估值类和成长类各出现一次 |

### 7.3 真正需补的 (3个)

| 因子名 | 公式 | 优先级 | 实现路径 |
|---|---|---|---|
| `is_limit` | 见下方 A股涨跌停判断逻辑 | 中 | 无需外部数据库，从日线 OHLCV + 股票代码即可计算 |
| `margin_stability` | `mean(毛利率_N年) / std(毛利率_N年)` | 低 | 已注册 (`style_quality.py`)，需 >=8年 季度数据 |
| `cash_earnings_to_price_ratio` | `经营CF_TTM / market_cap` | 低 | 已注册 (`financial_ratios_extra.py`)，确认 pipeline 是否计算 |

#### `is_limit` 实现逻辑

不需要涨跌停列表数据库，直接根据 A股涨跌停规则从日线行情推算：

```
涨停阈值 (limit_up_pct) 按板块:
  - 主板 (60xxxx 上海, 00xxxx 深圳): 10%
  - 创业板 (300xxx, 301xxx):      20%
  - 科创板 (688xxx, 689xxx):      20%
  - ST/*ST (名称含 ST):            5%
  - 北交所 (83/87/43xxxx):        30%

跌停阈值 = -limit_up_pct（创业板/科创板无跌停限制则设为-inf，或视商业源定义）

is_limit = 1.0 if (close - prev_close) / prev_close >= limit_up_pct       # 涨停
         OR (close - prev_close) / prev_close <= limit_down_pct           # 跌停（可选）
         else 0.0
```

**数据依赖**: 日线 `close`, `prev_close`(或 `close.shift(1)`) + 股票代码前缀 + ST 标记（可从 `name` 字段判断）。

> **注意**: 北交所 30% 阈值在 2023-09-08 前为 30%，需确认商业源覆盖的日期范围。主板注册制后前 5 日无涨跌幅限制的新股需特殊处理（上市日期 < 6 交易日时排除）。

---

## 八、我方独有因子（商业源无）

- **Alpha101** (101个): WorldQuant Alpha 101 公式
- **Alpha191** (191个): WorldQuant Alpha 191 公式
- **Qlib** (~110个): Alpha158/360 因子集
- **TA-Lib** (~125个): SMA/EMA/RSI/ADX/STOCH/OBV/... 多周期版本
- **Intraday** (27个): 日内微观结构因子
- **GS Quant** (25个): 风险/收益比率指标
- **Industry** (28个): 申万行业虚拟变量
- **Candlestick** (6个): K线形态特征
- **Compound** (1个): 多因子合成
- **Signal** (~25个): 信号强度因子
- **AI Gen** (~31个): AI生成的插件因子
- **Champion** (~10个): GA挖掘出的冠军因子
- **News** (2个): 新闻情感因子

---

## 九、统计汇总 (更新)

| 映射状态 | 原数 | 现状 | 变化 |
|---|---|---|---|
| **直接映射 (同名或大小写差异)** | 209 | 209 | — |
| **语义映射 (名称不同含义相同)** | 13 | 10 | 3个已升为直接映射 |
| **商业独有 (已补齐)** | 0 | 25 | ← 25个 `comm_only` 已实现 |
| **商业独有 (仍缺)** | 39 | 14 | 含 section 7.1(3需额外数据) + 7.2(6重复) + 7.3(3真需补) + 2(OHLCV统计待对齐) |
| **商业源重复列** | 1 | 7 | 增加的为 ledger 记账因子名重复 |
| **我方独有** | ~808 | ~1250 | 含 barra, style_quality, style_growth 新因子 |

**对齐后可覆盖**: 商业 CSV 273 列（261 因子）中 **247 个 (94.6%)** 可在我方复现。

---

## 十、全量数值验证结果

### 10.1 验证概览

> 使用 `scripts/factor_verification/compare_factors.py` 脚本，双日期交叉验证：
> - **2024-01-02**: 947 商业股票 vs 913 我方股票 → 900 共同股票, 222 匹配因子
> - **2024-07-01**: 930 商业股票 vs 482 我方股票 → 473 共同股票, 230 匹配因子

### 10.2 整体对齐分布

| 状态 | 含义 | 2024-01-02 | 2024-07-01 |
|------|------|-----------|-----------|
| **EXACT** (corr=1.0, exact=100%) | 完全一致 | 1 (0.5%) | 1 (0.4%) |
| **CLOSE** (exact>95%) | 接近一致 | 4 (1.8%) | 0 (0.0%) |
| **SMALL_BIAS** (corr>0.99) | 微小偏差 | 76 (34.4%) | 96 (41.7%) |
| **FORMULA_TWEAK** (corr>0.90) | 参数微调 | 44 (19.9%) | 46 (20.0%) |
| **FORMULA_DIFF** (corr>0.50) | 公式差异 | 55 (24.9%) | 45 (19.6%) |
| **UNCORRELATED** | 不相关 | 35 (15.8%) | 38 (16.5%) |
| **NEGATIVE_CORR** (corr<-0.5) | 符号反向 | 3 (1.4%) | 1 (0.4%) |
| **INSUFFICIENT_DATA** | 数据不足 | 3 (1.4%) | 3 (1.3%) |

### 10.3 已验证对齐的技术因子（corr>0.99）

以下因子在两日期均验证为 SMALL_BIAS 或更好，**无需进一步调整**：

| 类别 | 因子 |
|------|------|
| **EMA/SMA 比值** | EMA5, EMAC10/12/20/26/120, MAC5/10/20/60/120 |
| **BIAS 乖离率** | BIAS5/10/20/60 |
| **ROC 变动率** | ROC6/12/20/60/120 |
| **CCI** | CCI10/15/20/88 |
| **BOLL** | boll_up, boll_down |
| **MACD** | MACDC (corr=0.9997) |
| **BBIC/CR/MASS** | BBIC, CR20, MASS |
| **TRIX/PLRC** | TRIX5/10, PLRC6/12/24 |
| **PSY/AR/BR** | PSY (EXACT), AR, BR, ARBR |
| **价格动量** | Price1M/3M, Rank1M (corr=0.95), bear/bull_power |
| **VPT** | single_day_VPT, VPT_6/12 |
| **VOL 换手均线** | VOL5/10/20/60/120/240 (全部 corr>0.999) |
| **VROC/VOSC** | VROC6/12, VOSC |
| **DAVOL** | DAVOL5/10/20 |
| **TVMA/TVSTD** | TVMA6/20, TVSTD6/20 |
| **市值** | market_cap, circulating_market_cap, size, ln_market_cap |
| **方差/偏度/峰度** | Variance20/60/120, Skewness20/60/120, Kurtosis20/60/120 |
| **行情原始** | open, high, low, close, volume, amount |

### 10.4 已修复的问题因子 (2026-05-12)

#### ✅ 已修复: P0 符号反向

| 因子 | 双日期 Corr | ScaleR | 根因 | 修复 |
|------|------------|--------|------|------|
| `net_asset_per_share` | 原 -0.67/-0.68 | 0.05 | `归属母公司所有者权益合计` 已扣除 `其他权益工具`，二次扣除导致符号反向+量级差20x | 移除 `other_equity_instruments` 减法，直接用 `parent_equity / total_shares` |

#### ✅ 已修复: P1 排名反向

| 因子 | Rank Corr | Pearson Corr | 根因 | 修复 |
|------|-----------|-------------|------|------|
| `equity_turnover_rate` | 原 -0.96/-0.99 | -0.24/-0.29 | 商业源公式为 `总权益/营收TTM`（与标准财务定义相反），我方用 `营收TTM/总权益` | 反转为 `safe_divide(total_equity, ttm_revenue)` |

### 10.5 仍待修复

| 系列 | Corr 范围 | ScaleR | 原因 |
|------|-----------|--------|------|
| VEMA5/10/12/26 | 0.57-0.65 | 2.8-3.4x | 商业用 raw volume，我方用 turnover_rate |
| VSTD10/20 | 0.67-0.74 | 2.3-3.3x | 同上 |
| VMACD/VDIFF/VDEA | 0.76-0.79 | 2.3-2.8x | 同上 |
| WVAD/MAWVAD | 0.70-0.71 | 5.5-5.7x | volume 差异被公式放大 |
| VR | 0.95 | 103x | volume 单位差异（排名仍有效） |
| Volume1M | 0.10 | 1.3e11 | 完全不同的单位 |

### 10.6 Barra 风格因子对齐状况

| Barra 因子 | Corr | 状态 | 需调整 |
|-----------|------|------|--------|
| **size** | >0.999 | ✅ 已对齐 | 无 |
| **book_to_price** | — | ✅ 语义等价 | 无 |
| **earnings_yield** | 0.30-0.45 | ⚠ 数据源差 | 财务数据源 |
| **momentum** | 0.88-0.98 | ⚠ 参数微调 | halflife, lag 参数 |
| **leverage** | 0.77-0.85 | ⚠ 公式差异 | 公式对齐 |
| **growth** | -0.22~0.09 | ❌ 完全不同 | 权重/成分重置 |
| **cumulative_range** | 0.24-0.36 | ❌ 公式不同 | 窗口/公式对齐 |
| **beta** | 0.39 | ❌ 数据不足 | 仅1日期 |
| **residual_volatility** | 0.49 | ❌ 公式差异 | 子成分需检查 |
| **liquidity** | — | ✅ 语义等价 | 无 |
| **non_linear_size** | -0.37~-0.44 | ❌ 公式不同 | size³ 正交化差异 |

### 10.7 财务数据源差异（可能无法完全消除）

| 类型 | Corr 范围 | 说明 |
|------|-----------|------|
| 营收类 TTM | 0.987-0.997 | 不同数据源间最一致 |
| 利润类 TTM | 0.82-0.99 | 中等偏差，口径差异 |
| 现金流类 | 0.88-0.99 | 中等偏差 |
| 每股指标 | 0.47-0.92 | 差异大，总股本口径不同 |
| 增长率类 | <0.1 | 完全不相关，推算方法不同 |
| Beneish M-Score | 0.03-0.35 | 系统性差异，全部 UNCORRELATED |

### 10.8 数据可用性

| 日期 | 商业列数 | 我方列数 | 匹配因子 | 说明 |
|------|---------|---------|---------|------|
| 2024-01-02 | 273 | 1325 | 222 | ✅ 可用 |
| 2024-04-01 | 273 | 167 | 0 | ❌ 我方无计算因子 |
| 2024-07-01 | 273 | 1353 | 230 | ✅ 可用 |
| 2024-10-08 | 273 | 167 | 0 | ❌ 我方无计算因子 |

---

## 附录A: 因子公式模式速查

| 模式 | 商业命名 | 通用公式 | 我方命名 |
|---|---|---|---|
| EMA 比值 | `EMA5`, `EMAC10`, ... | `EMA(close,N)/close` | `emac_N` |
| SMA 比值 | `MAC5`, `MAC10`, ... | `SMA(close,N)/close` | `MACN` |
| 乖离率 | `BIAS5`, `BIAS10`, ... | `(close - SMA(close,N))/SMA(close,N)×100` | `bias_N` |
| 变动率 | `ROC6`, `ROC12`, ... | `(close - close.shift(N-1))/close.shift(N-1)×100` | `roc_N` |
| 成交量均线 | `VOL5`, `VOL10`, ... | `SMA(volume,N)` | `vol_N` |
| 成交量偏离 | `DAVOL5`, `DAVOL10`, ... | `SMA(volume,N)/SMA(volume,120)` | `davol_N` |
| 成交量变动率 | `VROC6`, `VROC12` | `(vol - vol.shift(N-1))/vol.shift(N-1)×100` | `vroc_N` |
| 成交量标准差 | `VSTD10`, `VSTD20` | `volume.rolling(N).std()` | `vstd_N` |
| 金额均线 | `TVMA6`, `TVMA20` | `SMA(amount,N)` | `tvma_N` |
| 金额标准差 | `TVSTD6`, `TVSTD20` | `amount.rolling(N).std()` | `tvstd_N` |
| 方差 | `Variance20`, `Variance60`, `Variance120` | `var(ret, N)×252` | `variance_N` |
| 偏度 | `Skewness20`, `Skewness60`, `Skewness120` | `skew(ret, N)` | `skewness_N` |
| 峰度 | `Kurtosis20`, `Kurtosis60`, `Kurtosis120` | `kurt(ret, N)` | `kurtosis_N` |
| 夏普 | `sharpe_ratio_20`, `sharpe_ratio_60`, `sharpe_ratio_120` | `(mean_ret×252-rf)/(std×√252)` | `sharpe_ratio_N` |
| TTM | `*_ttm` | `diff().rolling(4).sum()` | `*_ttm` |
| 每股 | `*_per_share` | `*/total_shares` | `*_per_share` |

---

## 附录B: 财务因子数据源映射

每个财务因子的底层数据来自三张报表 + 日线行情：

### 利润表 (Income Statement) 字段

| 商业因子 | 依赖字段 | 报表 |
|---|---|---|
| `gross_income_ratio` | `revenue`, `operating_cost` | 利润表 |
| `operating_profit_ratio` | `operating_profit`, `revenue` | 利润表 |
| `net_profit_ratio` | `net_profit`, `revenue` | 利润表 |
| `total_profit_ttm` | `total_profit` | 利润表 |
| `administration_expense_ttm` | `administration_expense` | 利润表 |
| `sale_expense_ttm` | `sale_expense` | 利润表 |
| `financial_expense_ttm` | `financial_expense` | 利润表 |
| `EBIT` | `net_profit`, `income_tax_expense`, `interest_expense` | 利润表 |

### 资产负债表 (Balance Sheet) 字段

| 商业因子 | 依赖字段 | 报表 |
|---|---|---|
| `debt_to_asset_ratio` | `total_liabilities`, `total_assets` | 资产负债表 |
| `debt_to_equity_ratio` | `total_liabilities`, `total_equity` | 资产负债表 |
| `current_ratio` | `current_assets`, `current_liabilities` | 资产负债表 |
| `quick_ratio` | `current_assets`, `inventory`, `current_liabilities` | 资产负债表 |
| `long_debt_to_asset_ratio` | `long_term_debt`, `total_assets` | 资产负债表 |

### 现金流量表 (Cash Flow) 字段

| 商业因子 | 依赖字段 | 报表 |
|---|---|---|
| `net_operate_cash_flow_ttm` | `operating_cash_flow` | 现金流量表 |
| `net_invest_cash_flow_ttm` | `investing_cash_flow` | 现金流量表 |
| `net_finance_cash_flow_ttm` | `financing_cash_flow` | 现金流量表 |

### 跨表混算

| 商业因子 | 依赖字段 | 跨表 |
|---|---|---|
| `eps_ttm` | `net_profit_parent` (利润表), `total_shares` (资产负债表) | 利润+资产 |
| `PEG` | `pe_ratio` (行情), `net_profit_growth` (利润表) | 行情+利润 |
| `cfo_to_ev` | `operating_cash_flow` (现金), `market_cap` (行情), `total_liabilities` (资产) | 现金+行情+资产 |
| `earnings_yield` | `net_profit` (利润表), `market_cap` (行情) | 利润+行情 |

---

## 附录C: TTM 与滚动窗口约定

```
# TTM 计算 (所有带 _ttm 后缀的因子)
ttm = profit.diff().rolling(4).sum()   # diff消除累计值, rolling(4)加回4季

# 平均计算 (周转率类的"平均")
avg = (balance_t + balance_{t-1}) / 2   # 期初期末平均
# 或
avg = balance.rolling(4).mean()         # 4季度平均 (style_quality.py 的 AvgQ)

# 年化 (波动率/方差类)
annualized_vol = daily_vol × sqrt(252)
annualized_var = daily_var × 252
```

---

## 附录D: 已验证的符码映射

| 文件 | 最终公式验证 | 状态 |
|---|---|---|
| `indicators.py:atr` | Wilder平滑 (`ewm(alpha=1/N)`), 非标准 EMA | ⚠ 与商业源 EMA 略有差异 |
| `indicators.py:roc` | `shift(window)` = 需要 N+1 个 bar | ✓ |
| `indicators.py:cci` | 因子常数 0.015 (Lambert) | ✓ |
| `indicators.py:macd` | `MACD_hist = (DIF-DEA)×2` | ✓ |
| `commercial_bridge.py:DAVOL5` | `volume/ts_mean(volume,5)-1` (≠ volume.py 的 DAVOL5) | ⚠ 桥接版本与 volume.py 公式不同 |
| `commercial_bridge.py:Price1M` | `(close-close.shift(20))/close.shift(20)` (≠ momentum.py 的 MA 版本) | ⚠ 桥接版本与 momentum.py 公式不同 |
| `commercial_bridge.py:AR/BR` | AR=`(H-O)/(O-L)×100`, BR=`(C-MIN)/(MAX-C)×100` (简化版 ≠ sentiment.py) | ⚠ 桥接版本与 sentiment.py 公式不同 |
| `momentum.py:volume_1m` | `vol/SMA(vol,20)×SMA(ret,20)` (代码实际) vs `SMA(v,20)×SMA(ret,20)` (商业映射) | ⚠ 映射公式可能是笔误，需数值验证 |

> **重要**: `commercial_bridge.py` 中的 ExpressionFactor 桥接公式是**早期版本的简化实现**，不应作为商业因子对齐的权威依据。权威公式在对应的 `.py` 模块 (如 `volume.py`, `momentum.py`, `sentiment.py`) 中。
