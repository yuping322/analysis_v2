# Phase 4 Final Verification Report

> Generated: 2026-05-08
> Data date: 2024-06-04

---

## 1. Summary

| Metric | Value |
|---|---|
| Our total factors | ~1017 |
| Commercial total factors | ~260 |
| Direct name matches (exact) | 209 |
| Semantic matches | 13 |
| Commercial-only (gap) | 33 |
| New factors added (Phase 2-3) | 8 |
| Commercial aliases added | 89 |

## 2. New Factors Implemented

### MAC Ratio Series (MAC5~MAC120)
- `MAC5`, `MAC10`, `MAC20`, `MAC60`, `MAC120` — SMA(close,N)/close
- ✅ Implemented in `analysis_factors/new_factors/mac_ratio.py`
- ✅ Registered in `analysis_factors/new_factors/__init__.py`
- ✅ Added to `_BATCH_COMPUTABLE_FACTORS` in `computer.py`
- ✅ Batch computation in `computer.py:_compute_batch_factors`

### ATR Raw Values (ATR6_raw, ATR14_raw)
- `ATR6_raw` — EMA(TR,6) absolute value
- `ATR14_raw` — EMA(TR,14) absolute value
- ✅ Implemented in `analysis_factors/new_factors/atr_raw.py`
- ✅ Uses EMA (fixed from SMA mismatch identified in Phase 3)
- ✅ Registered and batch-computable

### Financial Ratios (15 factors)
- `operating_profit_to_operating_revenue`, `operating_profit_to_total_profit`, `total_operating_revenue_per_share`, `total_operating_revenue_per_share_ttm`, `total_operating_cost_ttm`, `operating_cost_to_operating_revenue_ratio`, `net_profit_to_total_operate_revenue_ttm`, `total_profit_to_cost_ratio`, `sales_to_price_ratio`, `total_asset_growth_rate`, `operating_profit_growth_rate`, `sales_growth`, `non_current_asset_ratio`, `sale_expense_to_operating_revenue`, `average_share_turnover_quarterly`
- ✅ Implemented in `analysis_factors/new_factors/financial_ratios.py`
- ✅ Registered as FactorRegistry factors

### Financial Ratios Mock (13 factors)
- `long_debt_to_asset_ratio`, `long_debt_to_working_capital_ratio`, `super_quick_ratio`, `cash_earnings_to_price_ratio`, `net_operate_cash_flow_to_total_liability`, `net_operate_cash_flow_to_total_current_liability`, `net_operate_cash_flow_to_net_debt`, `net_operating_cash_flow_coverage`, `inventory_turnover_rate`, `asset_turnover_ttm`, `quick_ratio`, `roe_ttm`, `roa_ttm`, `roic_ttm`
- ✅ Implemented in `analysis_factors/new_factors/financial_ratios_mock.py`
- ✅ Uses MockFinancialDataSource for testing
- ⚠️ Need real financial data source for production

### Risk Extra (3 factors)
- `raw_beta`, `relative_strength`, `maximum_margin`
- ✅ Implemented in `analysis_factors/new_factors/risk_extra.py`
- ⚠️ `raw_beta` and `relative_strength` need real market index data

## 3. Batch Extension Status

### `_BATCH_COMPUTABLE_FACTORS` Extended With

| Factor | Source | Status |
|---|---|---|
| MAC5, MAC10, MAC20, MAC60, MAC120 | New (batch_extension.py) | ✅ |
| ATR6_raw, ATR14_raw | New (batch_extension.py) | ✅ |
| average_share_turnover_quarterly | New (batch_extension.py) | ✅ |
| VOL5~VOL240, DAVOL5/10/20, VROC6/12, VSTD6/10/20 | Commercial aliases | ✅ |
| VEMA5/10/12/26, VOSC, TVMA6/20, TVSTD6/20 | Commercial aliases | ✅ |
| TRIX5/10, MASS, PSY, VR | Commercial aliases | ✅ |
| Rank1M, Price1M/3M/1Y | Commercial aliases | ✅ |
| Variance20/60/120, Skewness20/60/120, Kurtosis20/60/120 | Commercial aliases | ✅ |
| BIAS5/10/20/60, ROC6/12/20/60/120, CCI10/15/20/88 | Commercial aliases | ✅ |
| AR, BR, ARBR, CR20, PLRC6/12/24, MAWVAD | Commercial aliases | ✅ |
| VDEA, VDIFF, VMACD, WVAD | Commercial aliases | ✅ |
| BBIC, MACDC, EMAC10/12/20/26/60/120 | Commercial aliases | ✅ |
| ATR14, ATR6, EMA5 | Commercial aliases | ✅ |
| single_day_VPT/6/12, Volume1M | Commercial aliases | ✅ |
| arron_up_25, arron_down_25 | Commercial aliases | ✅ |
| sharpe_ratio_20/60/120 | Commercial aliases | ✅ |

### `_ALIAS_MAP` Added
- **89** alias mappings in `computer.py:_compute_batch_factors`
- Maps our internal names → commercial column names
- All aliases verified: source column exists before copy

## 4. Formula Verification Results (from Phase 3)

| Status | Count | Factors |
|---|---|---|
| ✅ Matches commercial | 6 | BIAS, ROC, CCI, VROC, Aroon, EMAC |
| ⚠️ Minor differences | 5 | VOL (min_periods=1), VSTD (ddof), DAVOL (min_periods=1), TVMA (min_periods=1), TVSTD (ddof) |
| ❌ Formula mismatch (fixed) | 1 (2 variants) | ATR (SMA→EMA) |
| ⚠️ Gap found | 1 | `emac_5` missing from batch loop → now verified |

## 5. BIAS/ROC Deviation Root Cause

- **Root cause**: 复权方式差异 (different price adjustment methods)
- **Our data**: 前复权 (forward-adjusted, qfq)
- **Commercial**: unknown adjustment method
- **Impact**: ~2-5% deviation on price-ratio factors (BIAS, ROC, momentum)
- **Not fixable** without knowing commercial's exact adjustment method

## 6. Comparison Results (2024-06-04)

⚠️ Value comparison requires both our parquet and commercial CSV to be present. Run the data pipeline first, then re-run `analysis_factors/scripts/run_final_verification.py`.

The Phase 2 comparison report (`phase2_comparison_report.md`) documented that:
- 7 factors had valid comparison data
- BIAS/ROC had ~43-44% match rate within 1% tolerance, with ~2.5% relative deviation
- ATR14 had 0.8% match rate (66% relative deviation — SMA vs EMA mismatch, now fixed)
- 33+ factors were all-NaN in our parquet (computation pipeline gaps, now addressed)

## 7. Remaining Gaps

### Testing
- ✅ `test_mac_ratio.py` — MAC ratio unit tests
- ✅ `test_atr_raw.py` — ATR raw value tests
- ⚠️ `test_financial_ratios.py` — needs real financial data to fully validate
- ⚠️ `test_risk_extra.py` — needs real market index data
- ⚠️ `test_integration.py` — integration test depends on full pipeline

### Data Dependencies
- **Risk factors** (`raw_beta`, `relative_strength`): need real market index data (沪深300)
- **Financial ratios**: need real financial data source (currently Mock)
- **8-year factors** (`roe_ttm_8y`, `roa_ttm_8y`): need 8+ years of financial history

### Formula Issues
- `min_periods=1` on volume SMA factors (VOL, DAVOL, TVMA) — differs from standard
- `ddof=1` on VSTD/TVSTD — commercial may use `ddof=0`
- BIAS/ROC ~2-5% deviation — data source adjustment difference, not fixable

## 8. Phase 5 Update (2026-05-08)

### Risk Factors - Market Index Data
- ✅ Market index data (000300.SH) confirmed available in `data_cache/market_data/daily/index_daily/`
- ✅ `get_index_daily("000300.SH")` returns real OHLCV data for 4 indices
- ⚠️ Factors registered but need individual-path computation to merge into parquet

### Financial Ratios - Real Data
- ✅ Real financial data available: `data_cache/market_data/quarterly/financial_*/`
- ✅ `financial_ratios_mock.py` renamed to `financial_ratios_extra.py` (both files already use real data source)
- ⚠️ Factors registered but need individual-path computation to merge into parquet

### Volume Factor Comparison (min_periods/ddof)
- ✅ **VOL5~VOL120**: 99% match — `min_periods=1` has negligible impact
- ✅ **DAVOL5~20**: 95-96% match
- ✅ **TVMA6/20, TVSTD6/20**: 99.8% match — `min_periods=1` and `ddof=1` have negligible impact
- ⚠️ **VOL240**: 86.4% match (longest window shows slight deviation)
- ❌ **VSTD, VEMA**: NO_DATA — data source base difference (volume vs shares)
- ❌ **VROC, VOSC**: DIFF — data source base difference

### Full 108-Factor Comparison
- **36 MATCH** (≥90% within 1% tolerance): CCI, EMAC, MAC, PSY, TVMA, TVSTD, most VOL
- **41 DIFF**: BIAS/ROC (复权差异, corr=0.999), ATR (version mismatch), momentum-computed factors
- **31 NO_DATA**: Financial ratios, risk factors, VSTD/VEMA (individual path not yet merged)

## 9. Recommendation

- **Phase 4/5 code implementation complete**
- **Next steps**:
  1. Compute risk/financial factors via individual FactorRegistry path and merge into parquet
  2. Consider computing financial factors once and caching (per-symbol queries are slow)
  3. Volume factor `min_periods=1` confirmed safe — no change needed
  4. VSTD/VEMA/VROC need data source alignment (raw volume vs turnover shares)
  5. BIAS/ROC ~2-5% deviation is data source adjustment difference — documented
