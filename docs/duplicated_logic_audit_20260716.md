# 重复逻辑审计报告

> 扫描范围：`analysis_v2/` 全部 12 大模块（不含 `scripts/`）
> 扫描日期：2026-07-16
> 共发现 22 类重复出现 5+ 次的核心功能逻辑

**结论摘要**：项目内大量存在「已有规范版本但被绕过、各自重新实现」的孤岛式重复。最严重的不是「没人抽函数」，而是「抽了但没人调」——`core/utils.py:trim_result`、`core/metrics.py:sharpe_ratio`、`core/ic_core.py:cross_sectional_ic`、`backtesting/cost_model.py:TradingCosts`、`backtesting/weights.py:equal_weights`、`core/fin_normalize.py` 等公共实现都存在但被各模块移植重写。其中**案例 6 的 `stamp_tax` 默认值 0.001 vs 0.0005 不一致已构成 bug 源**，应优先修复。

---

## A. 全库级横切重复（最严重）

### 1. Sharpe / MaxDD / AnnualReturn 绩效公式散落各处（≥25 处）

**重复逻辑**：`mean/std*np.sqrt(252)`、`(nav - nav.cummax())/nav.cummax()`、`(1+ret.mean())**252-1`。

**已有规范版本但无人调用**：
- `analysis_v2/core/metrics.py:51 sharpe_ratio()`
- `analysis_v2/core/metrics.py:82 max_drawdown()`
- `analysis_v2/backtesting/risk_drawdown.py:43 compute_max_drawdown()`

**重复位置**：
- `analysis_v2/backtesting/etf_backtest.py:91-121` (`_compute_metrics`)
- `analysis_v2/backtesting/engine.py:660-688` (`_extract_metrics`)
- `analysis_v2/backtesting/risk_stress_test.py:192-207` (`_max_drawdown` + `_sharpe`)
- `analysis_v2/backtesting/regime_aware.py:163`
- `analysis_v2/backtesting/strategy_compose.py:657`
- `analysis_v2/backtesting/unified_bt.py:166`
- `analysis_v2/backtesting/sparse_signal.py:394, 793`
- `analysis_v2/strategies/etf_alpha_two_layer.py:217-234`
- `analysis_v2/strategies/curated_combo.py:208-210`
- `analysis_v2/evaluation/statistics/quarterly_reeval.py:180-185`
- `analysis_v2/evaluation/statistics/regime/market_state.py:298-304`
- `analysis_v2/evaluation/statistics/quality_gate.py:388-391`
- `analysis_v2/evaluation/statistics/facade.py:416`
- `analysis_v2/evaluation/statistics/cap_stratification.py:185-187`
- `analysis_v2/evaluation/statistics/monitoring.py:608`
- `analysis_v2/evaluation/statistics/ic/rolling_ic.py:141-142`
- `analysis_v2/evaluation/statistics/robustness/decay_detection.py:182`
- `analysis_v2/evaluation/reporting/strategy_comparator.py:49`
- `analysis_v2/ml/pipelines/evaluator.py:162-166`
- `analysis_v2/ml/rolling_walk_forward.py:247-249`
- `analysis_v2/ml/platform/evaluators/v2_metrics.py:456-457`
- `analysis_v2/scoring/crowding/smallcap.py:152-153`
- `analysis_v2/scoring/crowding/metrics.py:182`
- `analysis_v2/scoring/etf/dimensions.py:108-111`

**代表片段**（`evaluation/statistics/regime/market_state.py:298-304`）：
```python
def sharpe(s: pd.Series) -> float:
    return s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0.0
def max_dd(s: pd.Series) -> float:
    cum = s.cumsum()
    peak = cum.cummax()
    return (cum - peak).min()
```

各处零方差保护阈值不一（0.0、1e-10、1e-12、1e-15）。

---

### 2. 截面 IC 计算 `for date, group in df.groupby("date"): spearmanr(...)`（≥15 处）

**已有规范版本**：`analysis_v2/core/ic_core.py:32 cross_sectional_ic()` + `ic_significance()`

**重复位置**：
- `analysis_v2/ml/pipelines/evaluator.py:179-191` (`_compute_daily_ic`)
- `analysis_v2/ml/pipelines/walk_forward.py:154-168` (`_cross_sectional_ic`)
- `analysis_v2/ml/platform/evaluators/v2_metrics.py:33-66` (`compute_rank_ic`)
- `analysis_v2/ml/platform/ml/v3_ml/model_training.py:150-162` (`_compute_ic`)
- `analysis_v2/ml/monitoring/decay_tracker.py:23-26`
- `analysis_v2/evaluation/statistics/audit/pit_audit.py:115-122`
- `analysis_v2/evaluation/statistics/regime_conditional.py:102, 119, 145`（同文件 3 次）
- `analysis_v2/evaluation/statistics/robustness/adversarial.py:83`
- `analysis_v2/evaluation/statistics/robustness/anti_overfit.py:250`
- `analysis_v2/evaluation/statistics/factor_quality/comprehensive.py:124-125`
- `analysis_v2/ml/platform/components/fusion/ic_weighted_synthesis.py:73`
- `analysis_v2/ml/platform/components/fusion/weighted_combiners.py:71, 101`
- `analysis_v2/ml/platform/components/optimization/utils.py:129, 147`
- `analysis_v2/ml/platform/components/rules/rule_diagnostics.py:126, 133`
- `analysis_v2/cli_commands/research.py:1441, 2998`
- `analysis_v2/strategies/comparison.py:86-129`

**代表片段**（`ml/pipelines/evaluator.py:179-191`）：
```python
for _, group in df.groupby("date"):
    valid = group[["y_pred", "y_true"]].dropna()
    if len(valid) < 5:
        continue
    corr, _ = spearmanr(valid["y_pred"], valid["y_true"])
    if not np.isnan(corr):
        ic_values.append(float(corr))
```

**违反 AGENTS.md「禁止再实现 IC 计算」规则**。

---

### 3. `df.index = pd.DatetimeIndex(df.index)` 强制索引模板 — 100+ 处

**重复位置**（grep 全库 100+ 命中）：
- `analysis_v2/data/tushare_adapter.py` — **47 处**（行 181、299、399、426、547、582、634、663、706、838、966、1063、1099、1152、1323、1355、1514、1547、1572、1606、1632、1662、1690、1728、1825、1901、1927、1961、1995、2026、2223、2429、2462、2491、2524、2557、2638、2668、2698、2733、2758、2787、2820、2853、2913、2944、3059、3137）
- `analysis_v2/data/akshare_adapter.py` — **21 处**
- `analysis_v2/data/eastmoney_adapter.py` — 6 处
- `analysis_v2/data/baostock_adapter.py` — 8 处
- `analysis_v2/data/jk2bt_data_adapter.py` — 12 处
- `analysis_v2/data/mootdx_adapter.py` — 2 处
- `analysis_v2/data/joinquant_adapter.py` — 1 处
- `analysis_v2/data/abstract_data_source.py:2551`
- `analysis_v2/data/normalize.py:334`

**治理方案**：在 `data/normalize.py` 抽一个 `_to_dt_index(df)` helper，让各 adapter 调用。

---

## B. 因子层重复（`factors/`）

### 4. 财务三表字段标准化 `_normalize_income/balance/cashflow`（5+ 文件重抄）

**已有规范版**：`analysis_v2/core/fin_normalize.py`

**重复位置**：
- `analysis_v2/factors/style_quality.py:134-191` / `194-247` / `248-309` 三个完整函数
- `analysis_v2/factors/commercial/financial_ratios.py:34-68` / `71-118` / `121-143`
- `analysis_v2/factors/financials/_utils.py:25-`
- `analysis_v2/factors/financials.py:25-32`（re-export）
- `analysis_v2/factors/financials/{liquidity,expense,retained_earnings}.py` 多次 import

**代表片段**（`factors/style_quality.py:134-191`）：
```python
def _normalize_income(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    field_map = {
        "净利润": "net_profit",
        "归属于母公司股东的净利润": "net_profit_parent",
        "营业总收入": "total_revenue",
        ...
    }
    for old, new in field_map.items():
        if old in df.columns:
            mapped = pd.to_numeric(df[old], errors="coerce")
            if new in df.columns: df[new] = df[new].fillna(mapped)
            else: df[new] = mapped
    ...
    return df.sort_index()
```

`style_quality.py` 实际成为「第二个事实公共版」，与 `core.fin_normalize` 同时存在。

---

### 5. MAD-based robust z-score（5+ 文件各写一份）

**重复位置**：
- `analysis_v2/factors/defense_sentiment.py:63-71` `_robust_zscore(s, cap=5.0)`
- `analysis_v2/factors/portfolio_composite.py:24-32` `_robust_zscore(s)`
- `analysis_v2/factors/strategy_a.py:42-50` 和 `:53-68`（**同模块写两遍**：`_robust_zscore` + `_simple_robust_zscore`）
- `analysis_v2/factors/preprocess.py:34-45` `_mad_stats` + `:51-94` `winsorize_series`

**代表片段**（`factors/strategy_a.py:42-50`）：
```python
def _robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    s = s.astype(float).copy()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - cap * mad, med + cap * mad) if cap > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)
```

---

### 6. 末尾 `end_date ≤ … + tail(count)` 过滤样板 — **390 + 292 次**

**重复逻辑**：因子 `compute()` 末尾两步固定过滤。

**已有规范版**：`analysis_v2/core/utils.py:trim_result`，但 `factors/` 没用，甚至 `factors/style_quality.py:48-59` 又把这个抽成 `_apply_filter` 函数——但**没被其他文件调用**。

**部分位置**：
- `analysis_v2/factors/style_value.py`（同文件 13 处）
- `analysis_v2/factors/financials/liquidity.py` 17 处
- `analysis_v2/factors/financials/turnover.py` 6 处
- `analysis_v2/factors/financials/profitability.py`
- `analysis_v2/factors/financials/expense.py` 6 处
- `analysis_v2/factors/financials/{per_share,valuation,quality,leverage,growth}.py`
- `analysis_v2/factors/financials.py` 20+ 处
- `analysis_v2/factors/guosheng.py:78-80`
- `analysis_v2/factors/defense_fund_flow.py:203-205`

**代表片段**：
```python
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result
```

---

### 7. 截面 z-score 标准化（4 套独立实现 + 多处内联）

**重复位置**：
- `analysis_v2/factors/transforms.py:72-76` `zscore_cross_section`
- `analysis_v2/factors/expression/cross_sectional_ops.py:45-50` `cs_zscore`（签名不同）
- `analysis_v2/factors/cross_sectional_transforms.py:39-48` `_cs_zscore`（numpy 版）
- `analysis_v2/factors/expression/functions.py:601` `zscore`（Series 版）
- `analysis_v2/factors/preprocess.py:251` `standardize_cross_section`
- `analysis_v2/factors/defense_sentiment.py:426-427`（内联一行）
- `analysis_v2/factors/composite/fscore_quality.py:128`
- `analysis_v2/factors/api/query.py:133`、`api/cached.py:140`
- `cli_commands/research.py:731` `_zscore`

**代表片段**（`factors/transforms.py:72-76`）：
```python
def zscore_cross_section(panel: pd.DataFrame, eps: float = 1e-10) -> pd.DataFrame:
    mu = panel.mean(axis=1)
    sigma = panel.std(axis=1)
    return panel.sub(mu, axis=0).div(sigma.add(eps), axis=0)
```

---

### 8. 财务因子 `compute()` 9 步样板 — **30+ 个因子的 detect() 主体复制**

**9 步样板**：
1. `get_financial(symbol, table="income", period="quarterly")`
2. `_normalize_income/balance/cashflow(...)`
3. `if .empty: return pd.Series(dtype=float)`
4. `_get_revenue / _get_col` 取列
5. `common_idx = X.index.intersection(Y.index)`
6. `X.loc[common_idx]; Y.loc[common_idx]`
7. `avg = (Y + Y.shift(1)) / 2`
8. `result = safe_divide(X, avg)`
9. **末尾过滤样板**（见案例 6）

**实现位置**（30+ 处）：
- `analysis_v2/factors/financials/liquidity.py:58-95`、`149-188`、`265-281`、`346-360`、`492-512`、`651-680`、`740-771`、`852-870`、`931-946`、`1024-1041`、`1101-1130`、`1207-1240`、`1287-1310`、`1372-1390`、`1452-1475`、`1536-1558`、`1601-1640`、`1728-1750`
- `analysis_v2/factors/financials/turnover.py:38-72`、`140-170`、`230-260`、`320-360`、`410-442`、`510-560`
- `analysis_v2/factors/financials/profitability.py:200-230`、`700-720`、…
- `analysis_v2/factors/financials/expense.py:30-60`、`95-120`、`290-320`、`450-480`、`800-830`、`935-965`
- `analysis_v2/factors/financials/{per_share,valuation,quality,leverage,growth}.py`
- `analysis_v2/factors/financials.py:380-410`、`470-500`、`2700-2760`、`2800-2860`、`4780-4820` 等

**代表片段**（`factors/financials/liquidity.py:58-95`，应收账款周转率）：
```python
def compute(self, symbol, end_date=None, **kwargs):
    income_raw = self.data_source.get_financial(symbol, table="income", period="quarterly")
    balance_raw = self.data_source.get_financial(symbol, table="balance", period="quarterly")
    income = _normalize_income(income_raw)
    balance = _normalize_balance(balance_raw)
    if income.empty or balance.empty:
        return pd.Series(dtype=float)
    revenue = _get_revenue(income)
    if revenue is None or "accounts_receivable" not in balance.columns:
        return pd.Series(dtype=float)
    ar = balance["accounts_receivable"].astype(float)
    common_idx = revenue.index.intersection(ar.index)
    if len(common_idx) == 0:
        return pd.Series(dtype=float)
    revenue = revenue.loc[common_idx]
    ar = ar.loc[common_idx]
    avg_ar = (ar + ar.shift(1)) / 2
    result = safe_divide(revenue, avg_ar)
    if end_date: result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0: result = result.tail(count)
    return result
```

**附带**：`(x + x.shift(1)) / 2` 期末期初平均算子在 `factors/financials/` 系列出现 23+ 处。

---

### 9. 多列 rank concat → `.T.groupby(level=0).mean().T` 截面复合构造

**重复位置**：
- `analysis_v2/factors/defense_value.py:253-258`
- `analysis_v2/factors/defense_macro.py:98-102`
- `analysis_v2/factors/defense_composite.py:143-147`、`173-177`
- `analysis_v2/factors/defense_sentiment.py:429-432`（变体 `.groupby(level=1).mean()`）

**代表片段**（`defense_value.py:252-258`）：
```python
    val_cols = [k for k in
                ["value_pe_inv", "value_pb_inv", "value_ps_inv",
                 "value_earnings_yield", "value_pcf_inv"] if k in panels]
    if len(val_cols) >= 2:
        val_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in val_cols],
            axis=1, keys=val_cols
        )
        panels["value_composite"] = val_ranked.T.groupby(level=0).mean().T
```

---

### 10. 财务小工具函数 `_ttm / _get_col / _get_revenue / _get_total_shares / _calc_yoy_growth / _apply_filter`（6 个文件各自重定义）

**重复位置**：
- `analysis_v2/factors/financials.py:35-86`（`_ttm`、`_get_col`、`_get_revenue`、`_get_total_shares`、`_calc_yoy_growth`）
- `analysis_v2/factors/financials/_utils.py:30-77`（**同一份代码搬到子模块**，两份都在用）
- `analysis_v2/factors/style_quality.py:28-74`（`_calc_ttm`、`_get_col`、`_get_revenue`、`_apply_filter`）
- `analysis_v2/factors/guosheng.py:71-104`
- `analysis_v2/factors/commercial/financial_ratios.py:171-205`
- `analysis_v2/factors/commercial/_commercial_utils.py:19-23`
- `analysis_v2/factors/barra.py:30`
- `analysis_v2/factors/defense_rfscore7.py:41-44`（`_calc_ttm_simple = series.rolling(4).sum()`，近似版）

---

### 11. News 综合分 `np.clip(z,-3,3)*0.3 + …`（2 个 news 文件逐字复制）

**重复位置**：
- `analysis_v2/factors/news_alpha_factors.py:906-912`
- `analysis_v2/factors/news_v2_factors.py:1081-1087`

**代表片段**：
```python
score = (
    np.clip(z, -3, 3) * 0.3
    + np.clip(burst / 5.0, 0, 1) * 0.25
    + np.clip(fresh / 2.0, 0, 1) * 0.15
    + pr * 0.15
    + np.clip(np.log1p(sc) / 2.0, 0, 1) * 0.15
)
```

---

## C. 信号层重复（`signals/`）

### 12. `_find_local_extrema` 整函数级复制

**重复位置**：
- `analysis_v2/signals/divergence.py:15-50`
- `analysis_v2/signals/volume_signals.py:10-35`（仅 `shift(2)` 改成 `shift(-1)`，是潜在 bug 源）

**代表片段**（`signals/divergence.py:15-50`）：
```python
def _find_local_extrema(series, window=5):
    if series.nunique() <= 1:
        return pd.Series(False, ...), pd.Series(False, ...)
    rolling_max = series.rolling(window=window, min_periods=window).max()
    rolling_min = series.rolling(window=window, min_periods=window).min()
    local_high = (series == rolling_max) & (series > series.shift(1)) & (series > series.shift(2))
    local_low = (series == rolling_min) & (series < series.shift(1)) & (series < series.shift(2))
    local_high.iloc[:window] = False
    local_low.iloc[:window] = False
    return local_high, local_low
```

---

### 13. 顶背离 / 底背离 detect() class 模板（~60 行贯穿 5 个 class）

**已有通用版**：`analysis_v2/signals/divergence.py:284-333` `detect_divergence()`，但旁边的 class 没用它。

**重复位置**：
- `analysis_v2/signals/divergence.py:75-171`（RSIDivergenceSignal）
- `analysis_v2/signals/divergence.py:193-281`（MACDDivergenceSignal）
- `analysis_v2/signals/volume_signals.py:48-143`（OBVDivergenceSignal）
- `analysis_v2/signals/volume_signals.py:332-449`（VolumePriceTrendSignal）
- `analysis_v2/signals/volume_signals.py:461-562`（AccumDistSignal）

每段都重复 `min(abs(price_pct - obv_pct) * 5, 1.0)` strength 公式，差别只在指标名和 metadata 字段名。

---

### 14. 金叉死叉 detect() 整个 70 行模板（9 个 class）

**重复位置**：
- `analysis_v2/signals/cross.py:37-96`（EMACrossSignal）
- `analysis_v2/signals/cross.py:121-187`（VMACDCrossSignal）
- `analysis_v2/signals/cross.py:221-286`（MACrossSignal）
- `analysis_v2/signals/cross.py:317-373`（MACDSignal）
- `analysis_v2/signals/patterns.py:44-88`（GoldenCrossSignal）
- `analysis_v2/signals/patterns.py:115-159`（DeathCrossSignal）
- `analysis_v2/signals/trend_signals.py:139-198`（DMICrossSignal）
- `analysis_v2/signals/trend_signals.py:233-296`（SARReversalSignal）
- `analysis_v2/signals/trend_signals.py:340-…`（TRIXSignal）

`GoldenCrossSignal` / `DeathCrossSignal` 实际是 `MACrossSignal` + flag 的子集，又单独写一遍。

**代表片段**（`cross.py:221-286` MA 均线交叉）：
```python
def detect(self, symbol, end_date=None):
    df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=self.slow+10)
    if df.empty or len(df) < self.slow:
        return pd.DataFrame(columns=["date","type","direction","strength","metadata"])
    if "close" not in df.columns:
        return pd.DataFrame(columns=["date","type","direction","strength","metadata"])
    close = df["close"]
    fast_line = ema(close, self.fast) if self.ma_type == "ema" else ma(close, self.fast)
    slow_line = ema(close, self.slow) if self.ma_type == "ema" else ma(close, self.slow)
    buy_signals = cross_up(fast_line, slow_line)
    sell_signals = cross_down(fast_line, slow_line)
    signals = []
    for i in range(len(df)):
        date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
        if buy_signals.iloc[i]:
            signals.append({"date": date, "type": "ma_cross_up", ...})
        elif sell_signals.iloc[i]:
            signals.append({"date": date, "type": "ma_cross_down", ...})
    return pd.DataFrame(signals)
```

---

### 15. signals/ 的空 DataFrame 防御样板 — **100+ 次**

`pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])` 在 signals/ 出现 100+ 次。

**部分高频文件**：
- `analysis_v2/signals/fundamental.py`（39 次，平均每个 detect() 4 次）
- `analysis_v2/signals/intraday_signals.py`（17 次）
- `analysis_v2/signals/market_breadth.py`（14 次）
- `analysis_v2/signals/composite.py`（15 次）
- `analysis_v2/signals/rsrs.py`（4 次）
- `analysis_v2/signals/cross.py`（8 次）
- `analysis_v2/signals/volume_signals.py`（14 次）

**已有局部版**：`analysis_v2/signals/decision_rules.py:51`、`realtime_news_signals.py:31` 各自定义 `_EMPTY` 模块常量，但完全没有相互 import。

---

### 16. 极端信号 detect 模板 `min((value - threshold) / scale, 1.0)`（5 处）

**重复位置**：
- `analysis_v2/signals/cross.py:402-451`（RSISignal）
- `analysis_v2/signals/volume_signals.py:163-218`（MFIExtremeSignal）
- `analysis_v2/signals/volume_signals.py:661-722`（VolumeRatioSignal）
- `analysis_v2/signals/volume_signals.py:575-641`（VolumeClimaxSignal）
- `analysis_v2/signals/volume_signals.py:735-808`（TurnoverAnomalySignal）

---

### 17. 资金流 `hl = high - low; mfm = np.where(...)` 5 行计算（2 处 + indicators 旁路版）

**重复位置**：
- `analysis_v2/signals/volume_signals.py:253-260`（CMFSignal）
- `analysis_v2/signals/volume_signals.py:483-486`（AccumDistSignal）
- `analysis_v2/indicators/indicators.py:902`（函数版，旁路未被 signals 端调用）

**代表片段**：
```python
hl = high - low
mfm = np.where(hl != 0, ((close - low) - (high - close)) / hl, 0)
mfm = pd.Series(mfm, index=close.index)
mfv = mfm * volume
cmf = (mfv.rolling(window=self.window).sum() / volume.rolling(window=self.window).sum())
```

---

## D. 回测层重复（`backtesting/`）

### 18. 交易成本 `commission=0.0003, stamp_tax=0.001/0.0005` 默认值不统一（10+ 处）⚠ **bug 源**

**已有规范版**：`analysis_v2/backtesting/cost_model.py:22-58` `class TradingCosts` + `DEFAULT_COSTS` + `apply_cost()`

**重复位置**：
- `analysis_v2/backtesting/unified_bt.py:24-65, 147`
- `analysis_v2/backtesting/multi_asset.py:62` + 行 491/531/554/595/603 反复出现 `cost = proceeds * (cfg.transaction_cost + cfg.slippage)`
- `analysis_v2/backtesting/framework.py:52-102, 88`
- `analysis_v2/backtesting/rebalancing.py:14, 77`
- `analysis_v2/backtesting/regime_aware.py:40, 143-147`
- `analysis_v2/backtesting/strategy_compose.py:86, 112, 125, 558, 646`
- `analysis_v2/backtesting/attribution.py:355, 362-365, 414-422, 435`
- `analysis_v2/backtesting/engine.py:225, 238, 564-565, 624-645`
- `analysis_v2/backtesting/sparse_signal.py:443, 453, 540, 570`
- `analysis_v2/backtesting/market_impact.py:110-140`
- `analysis_v2/strategies/curated_combo.py:58, 99`

**🔴 严重问题**：`stamp_tax` 默认值在 `strategy_runner/rebalancing/attribution/sparse_signal` 是 `0.001`，但在 `cost_model/engine/types` 的 `DEFAULT_COSTS` 是 `0.0005` —— **同一项目内同字段不一致**，已构成 bug 源，应优先修复。

---

### 19. `_get_rebalance_dates(dates, rebalance)` 字符级 3 处复制

**重复位置**：
- `analysis_v2/backtesting/regime_aware.py:216-229`
- `analysis_v2/backtesting/risk_position.py:112-126`（注释明确写「兼容 `regime_aware._get_rebalance_dates`」）
- `analysis_v2/backtesting/strategy_compose.py:675-689`（docstring 明确写「mirrors `_get_rebalance_dates` from regime_aware」）

变体但语义相同：`analysis_v2/backtesting/factor_strategy.py:130-142` `_apply_rebalance`

**代表片段**（`regime_aware.py:216-229`）：
```python
def _get_rebalance_dates(dates: pd.Index, rebalance: str) -> set:
    dates_idx = pd.DatetimeIndex(dates)
    if rebalance == "daily":
        return set(dates_idx)
    if rebalance == "weekly":
        return {d for d in dates_idx if d.weekday() == 0}
    months = dates_idx.month
    month_starts: set[pd.Timestamp] = set()
    for i in range(1, len(dates_idx)):
        if months[i] != months[i - 1]:
            month_starts.add(dates_idx[i])
    if len(dates_idx) > 0:
        month_starts.add(dates_idx[0])
    return month_starts
```

`risk_position.py:112-126` 与上面**字符级一致**，`strategy_compose.py:675-689` 仅变量名改动。

---

### 20. `regime_aware.run()` 与 `strategy_compose._backtest_default()` 主循环整段复制

**重复位置**：
- `analysis_v2/backtesting/regime_aware.py:48-186`（含 `_get_rebalance_dates` + 主循环 + max_dd）
- `analysis_v2/backtesting/strategy_compose.py:605-672`（与上面几乎逐行对应）+ `:675-689`
- `analysis_v2/backtesting/rolling_alpha.py:146-162`（同 turnover 公式再写一次）

**重复模板**：`nav = [1.0]` 起步 + `prev_long/prev_short` 切换 + `turnover = len(new_set - old_set) / max(len(new_set | old_set), 1)` + `nav.append(nav[-1]*(1+net_ret))` + `nav_peak = np.maximum.accumulate(nav_arr); max_dd = abs(dd.min())`。

`strategy_compose.py:675` 的 `_rebalance_set` docstring 直接写「mirrors `_get_rebalance_dates` from regime_aware」自证复制。

---

### 21. `_empty_result()` 占位 BacktestResult 构造模板（4 处独立）

**重复位置**：
- `analysis_v2/backtesting/engine.py:810-818` (`_empty_result(reason)`)
- `analysis_v2/backtesting/strategy_runner.py:232-255` (`_empty_result(costs, initial_capital, reason)`)
- `analysis_v2/backtesting/factor_strategy.py:145-155` (`_empty_strategy_result(cfg, reason)`，几乎完全复制 strategy_runner 版)
- `analysis_v2/backtesting/regime_aware.py:232-243` (dict 版，相同字段集)

**代表片段**（`strategy_runner.py:232-255`）：
```python
def _empty_result(costs, initial_capital, reason) -> StrategyBacktest:
    result = BacktestResult(
        total_return=0.0, annual_return=0.0, sharpe_ratio=0.0,
        max_drawdown=0.0, win_rate=0.0, equity_curve=[],
        run_config={
            "commission": costs.commission,
            "slippage": costs.slippage,
            "stamp_tax": costs.stamp_tax,
            "initial_capital": initial_capital,
            "empty_reason": reason,
        },
    )
    return StrategyBacktest(result=result, weights=pd.DataFrame(),
        turnover=pd.Series(dtype=float),
        diagnostics={"empty_reason": reason})
```

---

## E. 策略层重复（`strategies/`）

### 22. `equal_weight = 1.0/len(selected)` 等权持仓模板（≥8 处，仅 templates.py 内 8 次）

**已有规范版**：`analysis_v2/backtesting/weights.py:9-15` `equal_weights(keys)`

**重复位置**：
- `analysis_v2/strategies/templates.py:22-30, 60-62, 79-81, 97-99, 188-194, 229-237, 256-258, 287-293`（**一文件内 8 次复制**）
- `analysis_v2/strategies/industry_rotation.py:221`
- `analysis_v2/strategies/etf_alpha_two_layer.py:193`
- `analysis_v2/backtesting/trace.py:107`
- `analysis_v2/cli_commands/beta.py:382`
- `analysis_v2/backtesting/unified_bt.py:120-122`

**代表片段**（`strategies/templates.py:22-30`）：
```python
def get_weights(self, signals, **kwargs):
    selected = signals[signals > 0]
    if selected.empty:
        return pd.Series(0.0, index=signals.index)
    w = 1.0 / len(selected)
    weights = pd.Series(0.0, index=signals.index)
    weights[selected.index] = w
    return weights
```

---

### 23. 动量评分 `annual_return × R²` (polyfit log-close) — 3 处复制

**重复位置**：
- `analysis_v2/strategies/legacy/strat_02_etf_momentum_epo.py:57-88` `momentum_score(close_panel, lookback=34)`
- `analysis_v2/strategies/legacy/strat_03_rsrs_timing.py:124-150` `momentum_rank(close_panel, lookback=29)`
- `analysis_v2/strategies/legacy/strat_04_fscore_rsrs.py:147-168`（仅 R² 部分，相同 ss_res/ss_tot）

**代表片段**（`strat_03_rsrs_timing.py:124-150`）：
```python
for sym in close_panel.columns:
    prices = close_panel[sym].dropna().tail(lookback)
    if len(prices) < 5: continue
    y = np.log(prices.values)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    annual_return = math.pow(math.exp(slope), 250) - 1
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float((n_obs - 1) * np.var(y, ddof=1))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    scores[sym] = annual_return * r2
```

---

## F. 评估 / ML 层重复（`evaluation/` `ml/`）

### 24. Benjamini-Hochberg FDR 校正 — 3 套独立实现 + 2 处内联

**重复位置**：
1. **statsmodels 版**：`analysis_v2/evaluation/statistics/significance/fdr.py:131-138`
2. **内联调用 statsmodels**：`evaluation/reporting/market_assessment/dim_report.py:89`、`blind_spot.py:50`
3. **手写 BH**：`analysis_v2/ml/platform/evaluators/bootstrap.py:99-154` `benjamini_hochberg_correction`
4. **再一份手写 BH（结构不同）**：`evaluation/statistics/audit/batch_audit.py:87-113` `_bh_correction`

---

### 25. LightGBM/XGBoost 构建模板 + ImportError fallback（4-5 份）

**重复逻辑**：同一组超参（`n_estimators=200, lr=0.05, max_depth=4-6, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1`）+ `try: import lightgbm except ImportError: fallback to GradientBoostingRegressor/Ridge`。

**重复位置**：
- `analysis_v2/ml/models/lightgbm.py:6-77` `build_lgbm_regressor/classifier`（**规范版**）
- `analysis_v2/ml/models/xgboost.py:19-55`
- `analysis_v2/ml/platform/ml/train_lightgbm.py:34-62` `_build_model`
- `analysis_v2/ml/platform/ml/v3_ml/model_training.py:72-147` `_build_lgbm_model`、`_build_xgb_model`、`_build_gbm_model`、`_build_linear_model`、`_build_model`
- `analysis_v2/ml/platform/components/synthesis/residual_overlay.py:78-101`（重复的 `LGBMRegressor` / `LGBMRanker` 构造）

---

### 26. 分组收益 `pd.qcut → mean → Q5-Q1 spread`（5 处）

**重复位置**：
- `analysis_v2/evaluation/statistics/facade.py:361-429` `FactorEval.group_returns`（最完整版）
- `analysis_v2/evaluation/statistics/quality_gate.py:347-428` `_analyze_group_returns`
- `analysis_v2/ml/platform/evaluators/full_evaluator.py:75-123` `_quantile_returns`
- `analysis_v2/ml/platform/evaluators/v2_metrics.py:135-180`
- `analysis_v2/cli_commands/research.py:3016`

---

### 27. Walk-forward / 滚动窗口 IC 训练-测试分割（4 处接近相同）

**重复位置**：
- `analysis_v2/ml/pipelines/walk_forward.py:1-186` `WalkForwardRunner`（含 `_cross_sectional_ic` + `_make_splits`）
- `analysis_v2/ml/platform/evaluators/walk_forward.py:1-176` `walk_forward_eval`（3 分割滑动窗口）
- `analysis_v2/evaluation/statistics/ic/rolling_ic.py:38-170` `RollingICTest.run`（train_window + test_window + step）
- `analysis_v2/evaluation/statistics/quarterly_reeval.py:1-404` `_eval_one_factor`
- `analysis_v2/ml/rolling_walk_forward.py`（同级文件）

---

### 28. Long-short 每日构建器（多空分位数 / Top-N / 排名加权）

**重复位置**：
- `analysis_v2/ml/pipelines/evaluator.py:67-141` `LongShortEvaluator._quantile_long_short / _topn_long_short / _rank_weighted_long_short`
- `analysis_v2/ml/platform/evaluators/v2_metrics.py:135-200`（重新实现）
- `analysis_v2/strategies/comparison.py:86-129`（用 `corrwith` 而非 `spearmanr`）

---

### 29. IC 单日均值 t-test `stats.ttest_1samp(ic_clean, 0)`（≥7 处内联）

**已有规范版**：`analysis_v2/core/ic_core.py:115 ic_significance()`

**重复位置**：
- `analysis_v2/evaluation/statistics/facade.py:90, 318`
- `analysis_v2/evaluation/statistics/quality_gate.py:388`
- `analysis_v2/evaluation/statistics/regime/market_state.py:180`
- `analysis_v2/evaluation/reporting/market_assessment/dim_significance.py:50, 62`
- `analysis_v2/evaluation/reporting/strategy_comparator.py:106`（用了 `ttest_ind`，同类型）
- `analysis_v2/evaluation/statistics/robustness/overfitting.py:159`

---

### 30. 数据对齐 8 行模板 `common_dates = ...intersection; common_symbols = ...; .loc[..., ...]`（≥15 处）

**重复模板**：
```python
common_dates = factor.index.intersection(returns.index)
common_symbols = factor.columns.intersection(returns.columns).unique()
factor = factor.loc[common_dates, common_symbols]
returns = returns.loc[common_dates, common_symbols]
```

**出现位置**：`core/ic_core.py`、`evaluation/statistics/{facade, ic/rolling_ic, regime_conditional, quality_gate}.py`、`ml/platform/evaluators/{walk_forward, full_evaluator}.py` 等 15+ 处。

---

## G. 择时引擎层重复（`timing_engine/`）

### 31. 涨停家数 + 连板 + 情绪状态采集（3 处独立实现）

**重复逻辑**：`event_live.fetch("limit_up_pool")` → `len(lup)` → `lup["连板数"].max()`，配合 `change_pct` 在 `[9.5, 11.0]` fallback 估算涨停数。

**重复位置**：
- `analysis_v2/timing_engine/sentiment_gate.py:124-179` (`get_sentiment_data` + `_read_limit_up_pool` + `_read_stock_daily`)
- `analysis_v2/timing_engine/market_drawback.py:119-176` (`_fetch_data` + `_calc_advance_rate` + `_check_leader_broken`)
- `analysis_v2/timing_engine/limit_regime.py:76-106` (`_is_limit_up` + `load_stock_daily`)

**代表片段**（`sentiment_gate.py:141-179`）：
```python
def _read_limit_up_pool(self, date_str: str) -> dict[str, int] | None:
    lup = _fetch_event("limit_up_pool", date=date_str)
    if lup.empty: return None
    ldn = _fetch_event("limit_down_pool", date=date_str)
    try:
        zt = len(lup); dt = len(ldn)
        max_lb = int(lup["连板数"].max()) if "连板数" in lup.columns else 0
    except Exception as e:
        logger.debug("read_limit_up_pool %s failed: %s", date_str, e)
        return None
    return {"zt_count": zt, "dt_count": dt, "max_lianban": max_lb}

def _read_stock_daily(self, date_str: str) -> dict[str, int] | None:
    panels = FactorCache().load_market_panel(date_str, date_str, columns=["change_pct", "pre_close"])
    zt = int(((df["change_pct"] >= 9.5) & (df["change_pct"] <= 11.0)).sum())
    dt = int(((df["change_pct"] <= -9.5) & (df["change_pct"] >= -11.0)).sum())
    return {"zt_count": zt, "dt_count": dt, "max_lianban": 0}
```

`market_drawback.py:119-143` 几乎一致。任何一处算法变动都要手工同步三次，是 bug 源。

---

### 32. 后向命中评估 `exit_idx = bar_idx + 1; is_hit = (direct == "bullish" and ret > 0)`（5 处）

**已有 helper 但被旁路**：`analysis_v2/timing_engine/signal_validator.py:281-310` `_is_hit()`

**重复位置**：
- `analysis_v2/timing_engine/signal_evaluator.py:130-156`（approach B voting）
- `analysis_v2/timing_engine/signal_evaluator.py:144-156`（同函数 sharpe 计算）
- `analysis_v2/timing_engine/out_of_sample.py:198-226`（OOS voting）
- `analysis_v2/timing_engine/signal_validator.py:321-348`（per-signal hit_rate_1/3/5）
- `analysis_v2/timing_engine/signal_validator.py:608-616`（per-signal calibrate）

**代表片段**：
```python
hits_1 = 0; total_1 = 0
for bar_idx, direction, confidence in decisions:
    exit_idx = bar_idx + 1
    if exit_idx < len(bars):
        ret = (bars[exit_idx]["close"] / bars[bar_idx]["close"] - 1) * 100
        is_hit = (direction == "bullish" and ret > 0) or (direction == "bearish" and ret < 0)
        if is_hit: hits_1 += 1
        total_1 += 1
hr = hits_1 / total_1 if total_1 else 0
```

---

## 总结表（按治理性价比排序）

| # | 重复逻辑 | 出现 | 已有规范版？ | 优先级 |
|---|---|---|---|---|
| 18 | `commission/stamp_tax` 默认值不一致 | 10+ | `backtesting/cost_model.TradingCosts` | 🔴 P0 — bug 源 |
| 6 | 末尾 `end_date ≤ … + tail(count)` 过滤样板 | ~390 | `core/utils.trim_result` | P0 |
| 3 | `df.index = pd.DatetimeIndex(...)` | 100+ | 无 | P0 |
| 2 | IC `groupby("date") + spearmanr` | 15+ | `core/ic_core.cross_sectional_ic` | P0 |
| 15 | signals 空结果 `columns=["date",...]` | 100+ | `decision_rules._EMPTY` 局部版 | P0 |
| 1 | Sharpe / MaxDD 公式 | 25+ | `core/metrics.sharpe_ratio / max_drawdown` | P1 |
| 4 | 财务三表标准化 | 5+ | `core/fin_normalize.py` | P1 |
| 22 | 等权 `1.0/len(selected)` | 8+ | `backtesting/weights.equal_weights` | P1 |
| 19 | `_get_rebalance_dates` 字符级复制 | 3 处 | 无 | P1 |
| 20 | regime_aware / strategy_compose 主循环 | 2×140 行 | 无 | P1 |
| 8 | 财务 compute() 9 步样板 | 30+ | 无 | P1 |
| 12 | `_find_local_extrema` 整函数 | 2 处 | 无 | P1 — bug 源 (shift(2)≠shift(-1)) |
| 13 | 顶/底背离 detect class 模板 | 5 class | `divergence.detect_divergence` 已存在 | P1 |
| 14 | 金叉死叉 detect 70 行模板 | 9 class | 无 | P1 |
| 24 | BH FDR 校正 | 3 套 | `evaluation/statistics/significance/fdr.py` | P2 |
| 25 | LightGBM 构建模板 | 4-5 | `ml/models/lightgbm.py` | P2 |
| 26 | 分组收益 quantile bucket | 5 处 | `FactorEval.group_returns` 在 facade | P2 |
| 27 | Walk-forward 训练-测试分割 | 4 处 | 无 | P2 |
| 21 | `_empty_result()` 占位构造 | 4 处 | 无 | P2 |
| 31 | 涨停家数采集 `limit_up_pool` fallback | 3 处 | 无 | P2 — 多 detector 一致性风险 |
| 5 | MAD robust z-score | 5+ | `factors/preprocess._mad_stats` | P2 |
| 7 | 截面 z-score 标准化 | 4 套 + 内联 | 部分（`transforms.zscore_cross_section`） | P2 |
| 10 | 财务小工具 `_ttm / _get_col / ...` | 6 文件 | `core/utils.calc_ttm` 部分有 | P2 |
| 32 | 后向命中评估 `exit_idx = i+1` | 5 处 | `signal_validator._is_hit` 旁路不用 | P3 |
| 16 | 极端信号 detect 模板 | 5 处 | 无 | P3 |
| 9 | 多列 rank concat → `.T.groupby(level=0).mean().T` | 4 处 | 无 | P3 |
| 11 | News 综合分公式 | 2 处 | 无 | P3 |
| 17 | 资金流 `hl = high - low; mfm = np.where(...)` | 2 处 + indicators 旁路 | `indicators.mfv()` | P3 |
| 23 | 动量 `annual_return × R²` polyfit | 3 处 | 无 | P3 |
| 28 | Long-short 每日构建器 | 3 处 | 无 | P3 |
| 29 | `ttest_1samp(ic_clean, 0)` | 7+ | `core/ic_core.ic_significance` | P3 |
| 30 | 数据对齐 intersection 模板 | 15+ | 无 | P3 |

---

## 治理路线建议

### P0 — 立即修复（已构成 bug 源或违反已明文规则）
1. **#18 stamp_tax 默认值统一**：全库统一为 `0.0005`（与 `cost_model.DEFAULT_COSTS` 一致），删除 10+ 处自定义 `TradingCosts`
2. **#6 末尾过滤样板 ~390 处**：删除所有内联复制，统一改为 `from core.utils import trim_result; return trim_result(result, end_date, count)`
3. **#3 `df.index = pd.DatetimeIndex(...)` 100+ 处**：在 `data/normalize.py` 加 `_to_dt_index(df)` helper
4. **#2 IC 计算 15+ 处**：删除所有 `_compute_daily_ic / _compute_ic / compute_rank_ic` 本地版，统一 `from core.ic_core import cross_sectional_ic`
5. **#15 signals 空 DataFrame 防御**：在 `signals/base.py` 定义 `EMPTY_RESULT` 全模块复用

### P1 — 高性价比整合
6. **#1 绩效公式 25+ 处** → 全部接入 `core.metrics.sharpe_ratio / max_drawdown`
7. **#4 财务三表标准化** → 删除 `style_quality.py` / `commercial/financial_ratios.py` 重复版，统一走 `core.fin_normalize`
8. **#22 等权 8+ 处** → 删除 `templates.py` 内 8 次复制，改为 `EqualWeightStrategy` 单点实现
9. **#19/20 regime_aware / strategy_compose 主循环** → 抽 `backtesting/_rebalance.py` + `_run_long_short_loop()`
10. **#8 财务 compute() 9 步样板** → 抽 `FinancialFactorBase.compute_template()`，30+ 因子收成 5-8 行
11. **#12 `_find_local_extrema`** → 移到 `indicators/`，消除 `shift(2)` vs `shift(-1)` 不一致
12. **#13/#14 信号 class 模板** → `divergence.detect_divergence` + `_CrossSignalBase` 基类

### P2 / P3 — 后续批量整合

按模块逐个 PR 推进即可，每个 PR 限定一个治理目标，避免大爆炸式重构。

---

## 治理 KPI

- 反模式检查：`analysis-v2 doctor <file>` 在 CI 拦截 6 类反模式（import tushare / pd.read_parquet 遍历 / spearmanr 计算 IC 等），可扩展到拦截本文档列举的 22 类重复
- 复用设施率：当前 `FactorCache` 复用率 2.7%、`FactorEval` 复用率 0.8%、`analysis_v2.api` 复用率 0.2%（详见 `AGENTS.md`）—— 治理后目标 >70%
- 治理后预估代码净减：保守 8,000-12,000 行（仅 #6 末尾过滤 ~390 处 × 4 行、#1 绩效公式 25 处 × 8 行、#8 财务模板 30 处 × 20 行 这三项就 ~1,500 行）
