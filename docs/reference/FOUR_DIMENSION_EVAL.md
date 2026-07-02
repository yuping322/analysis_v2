# 6-Dimension Market Assessment: 4D → 6D Expansion
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02
> 2026-07-01 Design Document

## 1. 4D System Gap Analysis

### Current 4 Dimensions (防御底仓 + 进攻Alpha + 小盘暴露 + 短线题材)

```
┌─────────────────────────────────────────────────────┐
│                 4D PORTFOLIO SYSTEM                 │
├──────────┬──────────┬──────────┬────────────────────┤
│ DEFENSE  │  ALPHA   │   SIZE   │      THEME         │
│ Quality  │ Momentum │ Ln(MCap) │ Sentiment          │
│ Value    │ VPIN     │          │ Capital Flow       │
│ LowVol   │ BlockTr  │          │ K-line Pattern     │
│ Dividend │ DragonT  │          │ LimitUp/Streak     │
│          │ Analyst  │          │ Sector Linkage     │
└──────────┴──────────┴──────────┴────────────────────┘
```

### Gap #1: Growth (成长) — Completely Absent from Portfolio System

**Impact**: Fama-French profitability + investment factors are foundational. The 8D system
(`eight_dimensions.py`) already defines Growth with `yoy_eps`, `yoy_roe`, `yoy_np`, `yoy_or`,
`yoy_ocfps`, `yoy_bps`, `yoy_np_q`, `yoy_or_q`. But the portfolio system (`portfolio/dimensions.py`)
does NOT include Growth.

**Market blind spot**: Growth outperforms in bull markets, tech rallies, and low-rate environments.
Example: 2026H1 tech rally — Growth factor worked, but the 4D system had no way to capture it
as a separate source of return. It was buried inside DEFENSE's Quality sub-score (diluting it).

### Gap #2: Macro (宏观) — Only Computed, Not a Portfolio Dimension

**Impact**: `add_macro_factors()` computes `macro_rate_beta_{60,120}`, `macro_spread_beta_{60,120}`,
`macro_shibor_beta_{60,120}`, `macro_defensive_composite`. But none of these are available
as a portfolio dimension — they live only in the evaluate_defense_alpha_theme.py evaluation.

**Market blind spot**: Macro regimes drive 30-50% of cross-sectional return variation.
Without a Macro dimension, the system cannot differentiate between:
- Rate-sensitive stocks (banks, insurance, utilities) vs rate-insensitive
- Inflation beneficiaries (commodity, consumer staples) vs inflation losers
- Credit spread sensitive (high-yield, distressed) vs credit-insensitive

### Gap #3: Sector/Flow (行业/资金) — Exists but Fragmented

**Impact**: `add_sector_rotation_factors()` computes `sector_rotation_strength`, `sector_breadth_*`,
`sector_hhi_*`. `add_fund_flow_factors()` computes `flow_net`, `flow_super_ratio`, `flow_composite`.
But these are not organized as coherent portfolio dimensions.

**Market blind spot**: In a regime-driven market (2026H1), sector rotation and fund flow signals
precede price moves by 3-20 days. Without them, the system reacts to returns rather than anticipating.

---

## 2. Proposed 6D Portfolio System

```
┌─────────────────────────────────────────────────────────────────────┐
│                       6D PORTFOLIO SYSTEM                           │
├──────────┬──────────┬──────────┬──────────┬──────────┬─────────────┤
│ DEFENSE  │  ALPHA   │   SMB    │  THEME   │  GROWTH  │    MACRO    │
├──────────┼──────────┼──────────┼──────────┼──────────┼─────────────┤
│ Quality  │ Momentum │ Ln(MCap) │ Sentimnt │ yoy_eps  │ Rate Beta   │
│ Value    │ VPIN     │          │ Capital  │ yoy_roe  │ Spread Beta │
│ LowVol   │ BlockTr  │          │ Pattern  │ yoy_np   │ Shibor Beta │
│ Dividend │ DragonT  │          │ LimitUp  │ yoy_or   │ Defensive   │
│          │ Analyst  │          │ Sector   │ yoy_ocfps│ Composite   │
├──────────┴──────────┴──────────┴──────────┴──────────┴─────────────┤
│ Covered scenarios: Defensive + Offensive + SmallCap + Sentiment +  │
│                    Fundamental Growth + Macro Regime Awareness     │
└─────────────────────────────────────────────────────────────────────┘
```

### Coverage Matrix (vs Fama-French 5 + Carhart + Pastor-Stambaugh)

| Factor | FF5 | Carhart | PS | 4D System | 6D System |
|--------|-----|---------|----|-----------|-----------|
| Market β | ❌ | ❌ | ❌ | ❌ | ❌ |
| Size (SMB) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Value (HML) | ✅ | ✅ | ✅ | ✅ DEFENSE | ✅ DEFENSE |
| Profitability (RMW) | ✅ | ❌ | ✅ | ⚠️ Quality | ✅ DEFENSE |
| Investment (CMA) | ✅ | ❌ | ✅ | ❌ | ✅ GROWTH |
| Momentum (WML) | ❌ | ✅ | ✅ | ✅ ALPHA | ✅ ALPHA |
| Short-term Reversal | ❌ | ❌ | ✅ | ❌ | ⚠️ THEME |
| Liquidity | ❌ | ❌ | ✅ | ❌ | ⚠️ Liquidity |
| Sentiment | ❌ | ❌ | ❌ | ✅ THEME | ✅ THEME |
| Macro Sensitivity | ❌ | ❌ | ❌ | ❌ | ✅ MACRO |

**6D covers 8/10 factors** (gaps: Market β by design, ST reversal partial via THEME).

### Data Flow

```
stock_daily ──┐
valuation  ──┤→ make_factors() → panels{150+} → fast_ic_eval() → IC/IR/Spread
factors.parquet┘                                    │
                                                     ↓
                                            categorize() → 18D categories
                                                     ↓
                                            add_eight_dim_composites()
                                                     ↓
                                            8D IC/IR + Orthogonality Report
                                                     ↓
                                            portfolio/builder.py → 6D panels
                                                     ↓
                                            portfolio/evaluate.py → 6D IC
```

---

## 3. Implementation Status

### GROWTH Dimension

| Component | Factor Name | Status | Data Source |
|-----------|------------|--------|-------------|
| EPS YoY | `yoy_eps` | ✅ Computed (cached) | `factors.parquet` |
| ROE YoY | `yoy_roe` | ✅ Computed (cached) | `factors.parquet` |
| Net Profit YoY | `yoy_np` | ✅ Computed (cached) | `factors.parquet` |
| Ops Revenue YoY | `yoy_or` | ✅ Computed (cached) | `factors.parquet` |
| OCFPS YoY | `yoy_ocfps` | ✅ Computed (cached) | `factors.parquet` |
| BPS YoY | `yoy_bps` | ✅ Computed (cached) | `factors.parquet` |
| QoQ NP | `yoy_np_q` | ✅ Computed (cached) | `factors.parquet` |
| QoQ OR | `yoy_or_q` | ✅ Computed (cached) | `factors.parquet` |

**Build**: `add_eight_dim_composites()` already builds `dim_growth` from all 8 yoy_* factors.
**Missing from portfolio**: `portfolio/dimensions.py` has no GROWTH dimension.
**Fix**: Add GROWTH dimension with equal-weighted yoy_* factors.

### MACRO Dimension

| Component | Factor Name | Status | Data Source |
|-----------|------------|--------|-------------|
| Rate Beta 60d | `macro_rate_beta_60` | ✅ Computed | `bond_yield` |
| Rate Beta 120d | `macro_rate_beta_120` | ✅ Computed | `bond_yield` |
| Spread Beta 60d | `macro_spread_beta_60` | ✅ Computed | `bond_yield` |
| Spread Beta 120d | `macro_spread_beta_120` | ✅ Computed | `bond_yield` |
| Shibor Beta 60d | `macro_shibor_beta_60` | ✅ Computed | `shibor_rate` |
| Shibor Beta 120d | `macro_shibor_beta_120` | ✅ Computed | `shibor_rate` |
| Defensive Composite | `macro_defensive_composite` | ✅ Computed | Rate betas |

**Build**: `add_macro_factors()` computes all 7 panels.
**Missing from portfolio**: `portfolio/dimensions.py` has no MACRO dimension.
**Fix**: Add MACRO dimension with inverted rate-spread betas + defensive composite.

### SECTOR + FLOW (7D-8D Candidates)

| Component | Factor Name | Status | Data Source |
|-----------|------------|--------|-------------|
| Rotation Strength | `sector_rotation_strength` | ✅ Computed | `industry_daily` |
| Momentum Spread | `sector_mom_spread_*` | ✅ Computed | `industry_daily` |
| Breadth | `sector_breadth_*` | ✅ Computed | `industry_daily` |
| HHI | `sector_hhi_*` | ✅ Computed | `industry_daily` |
| Fund Flow Net | `flow_net` | ✅ Computed | `money_flow` |
| Retail Dominance | `flow_retail_dominance` | ✅ Computed | `money_flow` |
| Flow Composite | `flow_composite` | ✅ Computed | `money_flow` |

**Recommendation**: Add as 7th/8th dimensions after 6D is validated.

---

## 4. Script Usage

```bash
# Run 6D market evaluation
uv run python -c "
from analysis_v2.evaluation.evaluate_defense_alpha_theme import evaluate_new_factors
r = evaluate_new_factors(start_date='2026-06-01', end_date='2026-06-30')
print(r.head(10))
"

# Run portfolio 6D evaluation
uv run python -c "
from analysis_v2.evaluation.portfolio.evaluate import evaluate_all
results = evaluate_all(start='2026-01-01', end='2026-06-30')
for r in results:
    print(f'{r.dimension}: IC={r.ic_mean:.4f} IR={r.ic_ir:.4f} score={r.score:.1f}')
"
```
