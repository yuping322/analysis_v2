# Three-Direction Incremental Factor Discovery

A self-contained research package for discovering factors with incremental
information beyond the existing MA/EMA/low-vol/prod_* baseline in A-shares.

## Directory layout

```
scripts/research/three_dir_incremental/
├── README.md                       # This file
├── __init__.py
├── eval_lib.py                     # FactorCache + FactorEval shared helpers
├── discover.py                     # Master runner — all 3 groups × full baselines
├── run_fast.py                     # Slim runner — top-500 liquid × fewer baselines
├── run_remaining.py                 # Continue-runner for G2/G3 re-evaluation
├── synthesize.py                   # Reads per-group result.json → report.md
├── short_alpha_bridge.py           # Produces output consumable by short-alpha-admission
├── FINAL_SYNTHESIS.md              # Annotated exec summary + 7-field disclosure
└── runs/
    ├── latest -> factor_discovery_20260728_174238_231758/
    └── factor_discovery_20260728_174238_231758/
        ├── manifest.json           # Run metadata
        ├── report.md               # Machine-rendered report (3 groups)
        ├── FINAL_SYNTHESIS.md      # Hand-curated final synthesis
        ├── cross/result.json       # Cross-group Spearman correlation matrix
        ├── group1_behavioral/result.json
        ├── group2_pv_micro/result.json
        └── group3_events/result.json
```

## What this does

Searches the cache-resident factor library for factors that have incremental
information beyond the existing baseline, across three thematic groups:

| Group | Theme | Key candidates | Status |
|-------|-------|----------------|--------|
| G1 | Behavioral & tail — extreme-up reversal, downside compensation, disposition | `limit_up_20d_count`, `downside_risk`, `max_drawdown_20` | **1 PASS** (`limit_up_20d_count`) |
| G2 | PV / microstructure — price-volume correlation, order flow, VPIN | `high_low_ratio`, `close_open_ratio`, `body_ratio`, `close_location_value` | **No PASS** — day-level proxies are vol proxies; minute-level factors need data |
| G3 | Events & info-diffusion — PEAD, repurchase, unlock, analyst consensus | `sue`, `performance_surprise`, `analyst_*`, `consensus_*` | **1 CONDITIONAL** (`sue`) — strongest orthogonality in study |

## Headline results (2024-01-01 → 2026-07-24)

### Direction #1 (PASS): `limit_up_20d_count` — lottery reverse signal
- **OOS IC = -0.0718** (cost-adj = -0.0760, still negative)
- **Sign split**: +0/-3/0z — all 3 folds agree
- **Max |ρ| vs reps**: 0.44 (vs `parkinson_vol_20`)
- **Best hold**: 5–20 days
- **Verdict**: **ADVANCE** to next-round portfolio backtest

### Direction #2 (CONDITIONAL): `sue` — PEAD earnings surprise
- **OOS IC = +0.0073** (just below 0.015 floor; cost-adj = +0.0031 still positive)
- **Sign split**: +2/-1/0z — 2 of 3 folds agree
- **Max |ρ| vs reps**: **0.05** — the **lowest** in the entire study (essentially orthogonal)
- **h20 IC = +0.0829** — the **strongest single-horizon signal** in the study
- **Verdict**: CONDITIONAL PASS — re-evaluate after one more quarter of OOS data

### Direction #3 (NEEDS-DATA): Microstructure / flow
- Candlestick/day-level proxies (`high_low_ratio`, `body_ratio`, etc.) fail the ρ gate or IC floor
- The truly incremental G2 factors (`pv_corr`, `price_impact`, `buy_pressure`, `VPIN`, `smart_money`) are **all registered in code but absent from the 2024-2026 cache** — need minute-bar data layer extension

## How to re-run

```bash
# Full run (all 3 groups, all baselines)
uv run python3 scripts/research/three_dir_incremental/discover.py

# Fast run (top-500 liquid × slim baselines)
uv run python3 scripts/research/three_dir_incremental/run_fast.py

# Continue / refresh G2+G3 only
uv run python3 scripts/research/three_dir_incremental/run_remaining.py <existing_run_dir>

# Synthesize per-group results into final report
uv run python3 scripts/research/three_dir_incremental/synthesize.py <run_dir>
```

## Bridge to short-alpha-admission

The `short_alpha_bridge.py` produces output that the
`short-alpha-admission` project can consume:

```bash
# Write all outputs to a directory
uv run python3 scripts/research/three_dir_incremental/short_alpha_bridge.py \\
    --output-dir /tmp/short_alpha_bridge_out

# Or preview to stdout
uv run python3 scripts/research/three_dir_incremental/short_alpha_bridge.py
```

Output files:
- `candidate_summary.csv` — all evaluated factors with OOS IC, ρ, coverage, verdict
- `candidate_summary.json` — same data as JSON
- `short_alpha_verdict.md` — markdown verdict table + strategy-card update recommendations
- `bridge_payload.json` — JSON payload designed for `analysis_v2_bridge.py` consumption

## Assessing compatibility with short-alpha-admission/src

**Short answer**: The research code stays here in `analysis_v2/scripts/research/`.
The *results* are consumable by short-alpha-admission, but the research scripts
(which depend on `analysis_v2.core.FactorCache`, `analysis_v2.evaluation.FactorEval`,
etc.) cannot be moved into `short-alpha-admission/src/` due to explicit project policy
(see `ANALYSIS_V2_REUSE_MAP.md`).

### What goes where

| Component | Location | Reason |
|-----------|----------|--------|
| Research scripts (discover, eval_lib, synthesize) | `analysis_v2/scripts/research/three_dir_incremental/` | Depends on analysis_v2 FactorCache + FactorEval |
| Run results (result.json, report.md) | `.../three_dir_incremental/runs/<run_id>/` | Self-contained for review |
| Bridge output (candidate_summary.csv, bridge_payload.json) | Configurable `--output-dir` | short-alpha-admission reads this as evidence |
| Strategy cards | `short-alpha-admission/strategy_cards/` | Formal strategy definitions that reference findings |
| Portfolio review boards | `short-alpha-admission/var/short_alpha_review/` | Admission decisions reference factor-discovery evidence |

### Consumption path

```
analysis_v2/scripts/research/
  └── three_dir_incremental/
      ├── discover.py  ──run──→  runs/<run_id>/groupN/result.json
      │
      └── short_alpha_bridge.py  ──read──→  ┌─ candidate_summary.csv
                                            ├─ bridge_payload.json
                                            └─ short_alpha_verdict.md
                                                    │
                                                    ▼
                              short-alpha-admission/
                                ├─ src/factor_discovery/   (references as evidence)
                                ├─ strategy_cards/         (updates max_lottery_demand_v1, sue_pead_v1)
                                └─ integrations/analysis_v2_bridge.py  (forwards JSON payloads)
```

### Strategies already covering overlapping signals

The following short-alpha-admission strategies overlap with proposed factors
and must be checked for conflict before advancing:

| short-alpha-admission strategy | Overlapping factor | Proposed in this study | Conflict? |
|---|---|---|---|
| `max_lottery_demand_v1` | `max_ret_20` / lottery | G1 | **Partial** — `limit_up_20d_count` is a distinct lottery signal (limit-up counts vs max daily return), provides orthogonal information |
| `cgo_disposition_v1` | `capital_gain_overhang` | G1 | **Not evaluated** — CGO not in cache; existing strategy already in research |
| `sue_pead_v1` | `sue` | G3 | **Reinforcing** — this study provides independent OOS verification for the same signal |
| `pv_short_cycle_v1` | `pv_corr`, volume factors | G2 | **Not evaluable** — minute-level factors not in cache; day proxies too correlated |
| `pead_profit_gap_v1` | PEAD-related | G3 | **Adjacent** — `sue` is a different channel (standardized unexpected earnings vs profit gap) |
| `industry_reversal_v1` | `industry_reversal` | G3 | **Not evaluated** — not in cache |

### Conclusion

- ✅ The research framework can produce results consumable by short-alpha-admission
- ❌ The research scripts cannot (and should not) be copied into `short-alpha-admission/src/`
- ✅ The bridge (`short_alpha_bridge.py`) produces outputs in the format the project's
  `analysis_v2_bridge.py` expects
- ✅ Strategy-card updates can reference this study as independent OOS evidence

## Known limitations

1. **Industry neutralization** — `neutralized_ic` returns all-NaN because the GICS
   panel is not aligned with the 2024-2026 factor panel
2. **Turnover** — not separately logged; cost adjustment uses assumed 40% avg turnover
3. **Cache coverage** — many user-named candidates are registered in code but absent from
   the 2024-2026 cache; they're tagged as "registered, not evaluated" (see §3 of FINAL_SYNTHESIS.md)
4. **Specific gaps**: `max_ret_20`, `salience_str_*`, `capital_gain_overhang`, `pv_corr`,
   `price_impact`, `buy_pressure`, `order_imbalance`, `smart_money`, `consensus_*`,
   `repurchase_intensity`, `shareholder_count_change` — all need compute_factors or data-sync
