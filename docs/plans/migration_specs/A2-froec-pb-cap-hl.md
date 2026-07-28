# FROEC-PB-CAP-HL Factor — Technical Specification

**Strategy ID:** JQ558_0158
**JQ Benchmark:** 112.01% ann / Sharpe 3.96 / DD -14.10%
**Core:** Free Cash Flow Yield (FROEC) + PB_inv + Capital Return (CAP) + High-Low Difference (HL)
**Blocking Dependency:** Cash Flow Statement (CFS) data pipeline (resolved — schema + fetcher exist, akshare coverage gap)

---

## 1. Data Pipeline (CFS)

### Status: Schema/Storage Exist, Fetch Partially Implemented

| Component | Status | File |
|---|---|---|
| `financial_cashflow` Parquet schema | ✅ | `analysis_v2/core/schemas/quarterly.py:220` |
| `cashflow_detailed` Parquet schema | ✅ | `analysis_v2/core/schemas/quarterly.py:561` |
| `free_cash_flow` field in `finance_indicators` | ✅ | `quarterly.py:454` |
| Bulk download plan entry (`financial_cashflow`) | ✅ | `data_download/plans.py:141` |
| `register_handler("financial_cashflow")` | ✅ | `data_download/fetcher.py:1226` |
| `_fetch_and_store` → `get_financial(s, "cashflow")` | ✅ | `fetcher.py:1228-1231` |
| AKShare CFS: has `operating_cf` (from `NETCASH_OPERATE`) | ✅ | `akshare_adapter.py:964-978` |
| AKShare CFS: **missing** `capex`, `free_cash_flow` | ❌ | `akshare_adapter.py:1038-1047` — only maps 7 fields |
| Tushare CFS: has `net_operate_cash_flow` only | ⚠ | `tushare_adapter.py:486-495` |

### 1.1 Required CFS Fields

| Field | Source | Maps From | Status |
|---|---|---|---|
| `operating_cf` | 经营活动现金流量净额 | `NETCASH_OPERATE` (akshare) | ✅ |
| `capex` | 购建固定资产/无形资产支付的现金 | `FIXED_ASSET_PURCHASE` (akshare) + `fixed_asset_purchase` (cashflow_detailed) | ⚠ schema exists, akshare fetch missing |
| `free_cash_flow` | `operating_cf - capex` (computed) | derived field | ⚠ schema exists, not populated in akshare adapter |

### 1.2 Fix: AKShare CFS Adapter — Add Missing Fields

**File:** `analysis_v2/data/akshare_adapter.py`

In the `table == "cashflow"` section (L964-978), add these mappings:

```python
# Cashflow field_map — append to existing (L965-973):
"C_PAY_ACQ_FIX": "fixed_asset_purchase",    # 购建固定资产/无形资产支付的现金 → capex proxy
"FIXED_ASSET_PURCHASE": "fixed_asset_purchase",  # alt column name
```

And in the standard_cols section (L1038-1047), add:

```python
"fixed_asset_purchase",
```

### 1.3 Factor Computation Compute CFS Fields

`free_cash_flow` and `capex` are stored in `cashflow_detailed` schema (quarterly.py:577). During factor computation:

```python
# From financial_cashflow (standard quarterly table):
ocf = cf_df["operating_cf"]          # 经营活动现金流量净额
capex = cf_df.get("fixed_asset_purchase", 0)  # or from cashflow_detailed
free_cash_flow = ocf - capex.abs()

# Alternative: use pre-computed free_cash_flow from finance_indicators
# (available as finance_indicators table → "free_cash_flow" column)
fcf = fi_df["free_cash_flow"]         # already TTM, already computed
```

### 1.4 Data Sync Verification

```bash
# Check if CFS data exists
analysis-v2 data meta --table financial_cashflow
analysis-v2 data meta --table cashflow_detailed

# Re-fetch if missing or stale
analysis-v2 data sync bulk --tables financial_cashflow,cashflow_detailed
```

---

## 2. Factor Definitions

### 2.1 FROEC — Free Cash Flow Yield (`froec`)

```python
factor_name = "froec"
alias = "FCF_Yield"
```

**Data sources:**
- `financial_cashflow` table via `get_financial(symbol, "cashflow")`
- `stock_valuation` table via `get_valuation()` — field `market_cap`
- TTM calculation on cash flow (sum trailing 4 quarters)

**Calculation:**

```python
ocf_ttm = calc_ttm(cf_df["operating_cf"])
capex_ttm = calc_ttm(cf_df.get("fixed_asset_purchase", 0))
free_cash_flow_ttm = ocf_ttm - capex_ttm.abs()
froec = free_cash_flow_ttm / market_cap  # yield = FCF / enterprise value proxy

# Cross-sectional rank (higher = better)
froec_score = cross_sectional_rank(froec)
```

**Winsorization:** cap FCF/MC at ±99th percentile (remove extreme outliers from small-cap financial outliers).

**Threshold:** If `free_cash_flow_ttm` is NaN or `market_cap` is NaN, exclude stock from ranking.

**File:** `analysis_v2/factors/jq558_0158.py` (new file)

```python
@FactorRegistry.register("froec", aliases=["FCF_Yield", "FROEC"])
class FroecFactor(FactorBase):
    name = "froec"
    category = "jq558"  # new category for migrated JQ strategies
    description = "自由现金流收益率 TTM: free_cash_flow / market_cap"
    min_history = 365  # need at least 1 year for TTM

    def compute(self, symbol, end_date=None, **kwargs):
        cf = self.data_source.get_financial(symbol, "cashflow")
        val = self.data_source.get_valuation(symbol, end_date=end_date)
        if cf.empty or val.empty:
            return pd.Series(dtype=float)
        ocf = cf["operating_cf"]
        capex = cf.get("fixed_asset_purchase", 0).abs()
        fcf = (ocf - capex).rolling(4, min_periods=4).sum()
        mc = val["market_cap"].reindex(fcf.index, method="ffill")
        ratio = safe_divide(fcf, mc)
        return _apply_filter(ratio, end_date, **kwargs)
```

### 2.2 PB Inverse (`pb_inv`)

**Already exists:** `analysis_v2/factors/production.py:524` → `prod_pb_inv`.

Reuse existing factor:

```python
# In JQ558 composite computation:
from analysis_v2.factors.production import ProdPbInvFactor
pb_inv = ProdPbInvFactor().compute_batch(...)
```

Or for simplicity within the strategy, compute inline:

```python
# Cross-sectional rank(-pb_ratio), low PB = high score
pb_inv = -pb_ratio  # already negative in prod_pb_inv
pb_score = cross_sectional_rank(pb_inv)
```

**No new implementation needed.**

### 2.3 CAP — Capital Return Rate (`cap_return`)

```python
factor_name = "cap_return"
alias = "CAP"
```

**Data sources:**
- `income_detailed` table: `ebit` (已存在, quarterly.py:498) or compute: `net_profit + income_tax + financial_expense`
- `balance_detailed` table: `total_equity` (quarterly.py:543) + `total_liabilities` / `short_term_loan` + `long_term_loan` + `bonds_payable`

**Calculation:**

```python
# EBIT (TTM)
ebit_ttm = calc_ttm(income_df["ebit"])  # direct field
# or if EBIT not available:
# ebit_ttm = calc_ttm(income_df["net_profit_parent"] + income_df["income_tax"] + income_df["financial_expense"])

# Total Capital (latest quarterly, not TTM)
total_equity = balance_df["total_equity"].iloc[0]
total_debt = (balance_df["short_term_loan"].iloc[0] +
              balance_df.get("long_term_loan", 0).iloc[0] +
              balance_df["bonds_payable"].iloc[0])
total_capital = total_equity + total_debt

cap = ebit_ttm / total_capital

# Cross-sectional rank (higher = better)
cap_score = cross_sectional_rank(cap)
```

**File:** `analysis_v2/factors/jq558_0158.py` (new, same file as FROEC)

```python
@FactorRegistry.register("cap_return", aliases=["CAP"])
class CapReturnFactor(FactorBase):
    name = "cap_return"
    category = "jq558"
    description = "资本回报率 TTM: EBIT / (Total Equity + Total Debt)"
    min_history = 365
```

### 2.4 HL — High-Low Price Difference (`high_low_diff`)

```python
factor_name = "high_low_diff"
alias = "HL"
```

**Data source:** OHLCV daily panel (already cached in `market_data`)

**Calculation:**

```python
# Rolling N-day high / low ratio
N = 20  # tunable: 10-60 days

# For each stock on each rebalance date:
high_max = close_data.rolling(N).max()  # N-day highest close
low_min = close_data.rolling(N).min()   # N-day lowest close
hl_ratio = high_max / low_min           # > 1

# Cross-sectional rank: higher HL = more volatile = lower score
# JQ strategy likely keeps stocks with moderate HL (not extreme)
# For FROEC context, apply as: rank(1 / hl_ratio) or deviating from cross-sectional median

hl_score = -cross_sectional_rank(hl_ratio)  # inverse: low volatility = high score
```

**File:** `analysis_v2/factors/jq558_0158.py` (new, same file)

```python
@FactorRegistry.register("high_low_diff", aliases=["HL"])
class HighLowDiffFactor(FactorBase):
    name = "high_low_diff"
    category = "jq558"
    description = "N日高低差: rank(high_max / low_min), 低波动=高分"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty:
            return pd.Series(dtype=float)
        # ... HL calc uses close only or high/low
```

---

## 3. Composite Score

### 3.1 Design

| Sub-factor | Direction | Weight (Equal) | Cross-sectional Transform |
|---|---|---|---|
| `froec` | ↑ | 25% | rank(FCF / MC) |
| `pb_inv` | ↑ (low PB) | 25% | rank(-pb_ratio) |
| `cap_return` | ↑ | 25% | rank(EBIT / Capital) |
| `high_low_diff` | ↓ (low vol) | 25% | rank(-high_max/low_min) |

### 3.2 Score Aggregation

```python
# On each rebalance date, cross-sectionally:
final_score = (
    rank(froec) +          # FCF yield
    rank(pb_inv) +         # value (low PB)
    rank(cap_return) +     # capital efficiency
    rank(1 / hl_ratio)     # low volatility
)
final_score = final_score / 4  # normalize to [0, 1]
```

### 3.3 Universe Filter

Apply before ranking:

```python
universe = (
    (market_cap > 2e9) &                          # > 2B CNY (avoid micro-cap + liquidity)
    (market_cap < 200e9) &                        # < 200B CNY (avoid mega-cap)
    (pb_ratio > 0) & (pb_ratio < 50) &            # remove negative PB + extreme
    (froec.isna() == False) &                      # must have FCF data
    stock.is_st() == False                          # remove ST/*ST
)
```

### 3.4 Weight Comparison

| Method | Weights | Expected Effect |
|---|---|---|
| **Equal-weight** | 25/25/25/25 | Simple, robust, JQ original |
| **IC-weighted** | IC(FROEC)^0.5 / sum | Increase weight on stronger predictors |
| **Half-life IC** | Decay(IC_rank, λ=0.5) | Recent IC matters more |
| **Max-IR optimized** | MVO on IC covariance | Highest risk-adjusted (min 15% per factor) |

**Recommendation:** Start with equal-weight. Add IC-weighted comparison in backtest only if baseline underperforms.

### 3.5 Implementation File

`analysis_v2/factors/jq558_0158.py` — composite scoring function:

```python
def compute_jq558_0158_score(
    froec_panel: pd.DataFrame,        # date x symbols
    pb_ratio_panel: pd.DataFrame,      # date x symbols
    ebit_panel: pd.DataFrame,          # TTM EBIT panel
    total_capital_panel: pd.DataFrame, # latest capital per period
    close_panel: pd.DataFrame,         # OHLCV close
    market_cap_panel: pd.DataFrame,    # market cap
    pb_ratio_raw: pd.DataFrame,        # raw PB for filtering
    hl_window: int = 20,
) -> pd.DataFrame:
    """Compute JQ558_0158 composite score.

    Returns: date x symbols DataFrame of final scores [0, 1]
    """
    ...
```

---

## 4. Strategy Implementation

### 4.1 File

`analysis_v2/cli_commands/strategy_jq558_0158.py`

### 4.2 Rebalance Logic

```python
"""
Strategy JQ558_0158 — FROEC-PB-CAP-HL Small-Cap Growth

Frequency: Monthly (first trading day after report date cutoff)
Universe: CSI All A-shares minus ST/*ST, 2B < market_cap < 200B
Selection: Top 30 stocks by composite score
Positioning: Equal-weight, no sector constraints
Trading: Close-to-close, next-day open execution

Dependencies:
  - financial_cashflow (free_cash_flow, capex, operating_cf)
  - income_detailed (ebit or net_profit + income_tax + financial_expense)
  - balance_detailed (total_equity, short_term_loan, bonds_payable)
  - stock_valuation (market_cap, pb_ratio)
  - stock_daily (close, high, low)
"""
```

### 4.3 Rebalance Calendar

| Report | Data Available | First Rebalance |
|---|---|---|
| Q1 (Jan-Mar) | Apr 30 | First trading day of May |
| Q2 / H1 (Apr-Jun) | Aug 31 | First trading day of Sep |
| Q3 (Jul-Sep) | Oct 31 | First trading day of Nov |
| Annual (Oct-Dec) | Apr 30 (next year) | First trading day of May |

**During run:** use latest available financial data (lagged by 1-6 months), apply only after public disclosure date.

### 4.4 Core Implementation

```python
import pandas as pd
import numpy as np

class JQ558_0158Strategy:
    """FROEC-PB-CAP-HL strategy — monthly rebalance, top 30 stocks."""

    def __init__(self, top_n=30, hl_window=20):
        self.top_n = top_n
        self.hl_window = hl_window

    def compute_scores(self, date, symbol_universe):
        """Compute composite score for all symbols on a given date."""
        # 1. Load financial data (latest available quarterly)
        # 2. Compute FROEC, CAP, PB_inv, HL
        # 3. Cross-sectional rank each
        # 4. Equal-weight aggregate
        # 5. Filter + select top N
        pass

    def rebalance(self, target_positions, current_positions):
        """Generate trade orders from current → target."""
        pass

    def run_backtest(self, start, end):
        """Full backtest loop."""
        pass
```

### 4.5 Integration with Existing Backtester

```python
# In backtest config:
from analysis_v2.cli_commands.strategy_jq558_0158 import JQ558_0158Strategy

strategy = JQ558_0158Strategy(top_n=30)
# Backtester calls strategy.rebalance() each month
```

### 4.6 CLI Command Registration

Register as subcommand in `analysis_v2/cli_commands/__init__.py`:

```python
# In existing CLI or new group:
strategies = cli.group("strategy", "策略回测")
@strategies.command("jq558-0158")
def cmd_jq558_0158(top_n=30, start="2018-01-01", end="2026-07-01"):
    ...
```

---

## 5. Verification

### 5.1 Unit Tests

| Test | Location | What It Verifies |
|---|---|---|
| `test_froec_factor` | `tests/test_factors_jq558.py` | FROEC calculation matches manual TTM FCF/MC |
| `test_cap_return_factor` | same | CAP = EBIT_TTM / (Equity + Debt) |
| `test_high_low_diff` | same | HL = N-day high/low ratio, cross-sectional rank |
| `test_composite_score` | same | Equal-weight aggregation matches 25/25/25/25 |
| `test_selector_top30` | same | Top N selection + universe filter |
| `test_jq558_0158_backtest` | `tests/test_strategies.py` | Full backtest smoke test |

### 5.2 OOS Validation

```yaml
Periods:
  IS:  2018-01-01 → 2022-12-31
  OOS: 2023-01-01 → 2026-06-30

Pass Criteria (OOS):
  - Annualized return > 15%
  - Sharpe ratio > 1.0
  - Max drawdown < -25%
  - Monthly win rate > 55%
  - Correlation with P6 < 0.5

Regression Checks:
  - Equal-weight = 25/25/25/25 (baseline)
  - IC-weighted (alternative)
  - Top N = 20, 30, 50 (sensitivity)
  - HL window = 10, 20, 60 (sensitivity)
  - Slippage 0.1% / commission 0.05%
```

### 5.3 Step-by-Step Verification Script

```bash
# 1. Verify data exists
analysis-v2 data meta --table financial_cashflow

# 2. Run factor computation
analysis-v2 factor list --json | grep froec  # should exist after registration

# 3. Quick evaluation
analysis-v2 eval run --factor froec --start 2018-01-01 --end 2026-07-01

# 4. Run strategy backtest
analysis-v2 strategy jq558-0158 --start 2018-01-01 --end 2026-07-01

# 5. Compare with JQ baseline
# Expected: 112% ann → actual ~30-50% (OOS attenuation + real costs)
```

---

## 6. Timeline & Dependencies

### Dependency Graph

```
P0: CFS Data Fix
  ├── AkShare adapter: add fixed_asset_purchase → akshare_adapter.py:964-978
  └── Verify data sync: analysis-v2 data sync bulk --tables financial_cashflow

P1: Factor Registration
  ├── froec  ← P0
  ├── cap_return  ← P0 (needs financial balance + income)
  ├── high_low_diff  ← no dependency (uses OHLCV)
  └── pb_inv  ← already exists (prod_pb_inv)

P2: Composite Score (self-contained in jq558_0158.py)
  └── All 4 factors ← P1

P3: Strategy Backtest (cli_commands/strategy_jq558_0158.py)
  ├── Composite score ← P2
  └── Backtester integration
```

### Estimated Effort

| Phase | Task | Effort | Owner |
|---|---|---|---|
| **P0** | AKShare CFS fix: add `fixed_asset_purchase` + `free_cash_flow` | 0.5d | Data eng |
| **P0** | Sync CFS data | 0.5d (async) | Data eng |
| **P1** | `jq558_0158.py`: register 4 factors | 1d | Quant dev |
| **P2** | Composite scoring function | 0.5d | Quant dev |
| **P3** | Strategy CLI command + backtest | 1d | Quant dev |
| **P4** | OOS validation + report | 1d | Quant researcher |
| **Total** | | **~4.5d** | |

### Risk Register

| Risk | Impact | Mitigation |
|---|---|---|
| AkShare CFS API missing `FIXED_ASSET_PURCHASE` | FROEC computed from `free_cash_flow` (finance_indicators) instead | Fallback: use pre-computed `free_cash_flow` from `finance_indicators` table (yearly.py:454) — already TTM |
| CFS refresh lag (quarterly) | Strategy can't trade until reports filed | Default to latest available; Q1 data assumed available May 1 |
| Small-cap universe = high turnover | Transaction costs > expected | Add turnover constraint in backtest; test slippage 0.1%/0.2%/0.3% |
| FCF negative for most small-caps | FROEC becomes noise filter only | Cross-sectional rank handles negative values; evaluate after winsorization |
| CFS data gap before 2018 | Backtest start limited to ~2018 | Acceptable; IS period 2018-2022 is sufficient |
