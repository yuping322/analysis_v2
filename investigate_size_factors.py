#!/usr/bin/env python3
"""Deep dive: Determine exact formulas with more hypotheses.

Key insight: cube_of_size ≈ non_linear_size (corr=0.999) in commercial data.
This suggests both are computed from market_cap-based values.

Also: comm_size has corr=0.996 with zscore(ln(mc)) but mean_diff=1.76.
This suggests either:
1. Winsorization before z-scoring
2. Different universe for z-score
3. Some other transformation
"""
import numpy as np
import pandas as pd
from scipy import stats

# ── Load commercial data ───────────────────────────────────────────

comm = pd.read_csv("data_cache/ml_data/factors/2024/factors_20240604.csv")
comm["symbol"] = (
    comm["instrument"]
    .str.replace(".XSHE", ".SZ")
    .str.replace(".XSHG", ".SH")
)
comm = comm.set_index("symbol")

comm_mc = comm["market_cap"].astype(float)
comm_size = comm["size"].astype(float)
comm_natlog = comm["natural_log_of_market_cap"].astype(float)
comm_cube = comm["cube_of_size"].astype(float)
comm_nls = comm["non_linear_size"].astype(float)

ln_mc = np.log(comm_mc)
n_stocks = ln_mc.notna().sum()
print(f"Total stocks with valid market_cap: {n_stocks}")

# ── A. Try to reconstruct comm_size exactly ───────────────────────

print("\n" + "=" * 90)
print("A. REVERSE ENGINEERING comm_size")
print("=" * 90)

# A1: z-score of raw ln(mc)
z_raw = (ln_mc - ln_mc.mean()) / ln_mc.std()
print(f"\nA1: z-score(raw ln(mc))")
print(f"    corr with comm_size: {comm_size.corr(z_raw):.10f}")
print(f"    mean abs diff: {(comm_size - z_raw).abs().mean():.6f}")

# A2: z-score of winsorized ln(mc)
# Winsorize at various sigma levels
for sigma in [3.0, 4.0, 5.0]:
    ln_w = stats.mstats.winsorize(ln_mc.dropna().values, limits=(0.01, 0.01))
    z_w = (ln_w - ln_w.mean()) / ln_w.std()
    z_w_s = pd.Series(z_w, index=ln_mc.dropna().index)
    corr_w = comm_size.corr(z_w_s)
    diff_w = (comm_size - z_w_s).abs().mean()
    print(f"\nA2: z-score(winsorized ln(mc) at 1%)")
    print(f"    corr: {corr_w:.10f}, mean diff: {diff_w:.6f}")

# A3: Maybe it's using cross-sectional median and IQR
z_mad = (ln_mc - ln_mc.median()) / (stats.median_abs_deviation(ln_mc.dropna()))
print(f"\nA3: (ln(mc) - median) / MAD")
print(f"    corr: {comm_size.corr(z_mad):.10f}")
print(f"    mean diff: {(comm_size - z_mad).abs().mean():.6f}")

# A4: Maybe it's z-score per date group (cross-sectional within the commercial universe)
# The commercial CSV has 'trade_date' column - check if there are multiple dates
trade_dates = comm["trade_date"].unique()
print(f"\nA4: Unique trade_dates in CSV: {list(trade_dates)}")
print(f"    (Only 1 date, so this is single-day cross-section)")

# A5: Maybe the z-score uses the full historical distribution, not just today
# OR maybe it uses a specific index universe
# Let's compute z-score for the specific symbol set
# Check if certain stocks have is_suspended or is_st flags
print(f"\nA5: Checking for universe filters...")
for flag in ["is_suspended", "is_st", "risk_flag"]:
    if flag in comm.columns:
        vals = comm[flag].value_counts()
        print(f"    {flag}: {vals.to_dict()}")

# A6: Try median-based z-score: (x - median) / (p75 - p25) or similar
q25 = ln_mc.quantile(0.25)
q75 = ln_mc.quantile(0.75)
z_iqr = (ln_mc - ln_mc.median()) / (q75 - q25)
print(f"\nA6: (ln(mc) - median) / IQR")
print(f"    corr: {comm_size.corr(z_iqr):.10f}")

# A7: Maybe there's a time-series normalization
# If size is z-scored based on previous period's mean/std, that would explain the discrepancy
# Let's check if the "mean" used is from 1 month or 1 year ago
# Or if it uses an index-specific mean

# A8: Check if it's simply ln(mc) normalized with specific mean/std:
# size = (ln(mc) - 23.0) / 1.0  (some fixed param)
for mu in [22.0, 22.5, 23.0, comm_natlog.mean()]:
    for sig in [0.5, 0.8, 1.0, 1.2]:
        z_fix = (ln_mc - mu) / sig
        c = comm_size.corr(z_fix)
        if c > 0.997:
            print(f"A8: size = (ln(mc) - {mu:.1f}) / {sig:.1f} → corr={c:.8f}")

# ── B. Reverse engineer cube_of_size ──────────────────────────────

print("\n" + "=" * 90)
print("B. REVERSE ENGINEERING cube_of_size")
print("=" * 90)

# B0: Just confirming: cube ≈ non_linear_size
print(f"\nB0: corr(cube, nls) = {comm_cube.corr(comm_nls):.10f}")
print(f"    mean abs diff = {(comm_cube - comm_nls).abs().mean():.6f}")
print(f"    max abs diff  = {(comm_cube - comm_nls).abs().max():.6f}")
# If they're essentially the same, let's treat them as one factor

# B1: cube = comm_size ^ 3  (raw cube of the normalized size)
z3 = comm_size ** 3
print(f"\nB1: cube == comm_size^3?")
print(f"    corr: {comm_cube.corr(z3):.10f}")
print(f"    mean diff: {(comm_cube - z3).abs().mean():.6f}")

# B2: cube = residuals(comm_size^3 ~ comm_size) with different regression
# Using individual stock-level (not pooled)
X = np.column_stack([np.ones(len(comm_size)), comm_size.values])
coeff, _, _, _ = np.linalg.lstsq(X, z3.values, rcond=None)
resid = z3.values - X @ coeff
resid_s = pd.Series(resid, index=comm_size.index)
print(f"\nB2: cube == residuals(comm_size^3 ~ comm_size)?")
print(f"    coeff: intercept={coeff[0]:.6f}, slope={coeff[1]:.6f}")
print(f"    corr: {comm_cube.corr(resid_s):.10f}")
print(f"    mean diff: {(comm_cube - resid_s).abs().mean():.6f}")

# B3: cube = residuals using full data, then cross-sectional was applied
# Maybe: cube = zscore(residuals(z^3 ~ z))
# where z = zscore(ln(mc))
z_ln = (ln_mc - ln_mc.mean()) / ln_mc.std()
z3_ln = z_ln ** 3
X2 = np.column_stack([np.ones(len(z_ln)), z_ln.values])
coeff2, _, _, _ = np.linalg.lstsq(X2, z3_ln.values, rcond=None)
resid2 = z3_ln.values - X2 @ coeff2
resid2_s = pd.Series(resid2, index=z_ln.index)
print(f"\nB3: cube == residuals(zscore(ln(mc))^3 ~ zscore(ln(mc)))?")
print(f"    coeff: intercept={coeff2[0]:.6f}, slope={coeff2[1]:.6f}")
print(f"    corr: {comm_cube.corr(resid2_s):.10f}")
print(f"    mean diff: {(comm_cube - resid2_s).abs().mean():.6f}")

# B4: What if cube = (ln(mc)^3 - beta * ln(mc)) then z-scored?
# or some transformation of raw ln(mc)^3
ln3_raw = ln_mc ** 3
# Regress ln3 on z_ln
X3 = np.column_stack([np.ones(len(z_ln)), z_ln.values])
coeff3, _, _, _ = np.linalg.lstsq(X3, ln3_raw.values, rcond=None)
resid3_raw = ln3_raw.values - X3 @ coeff3
resid3_raw_s = pd.Series(resid3_raw, index=z_ln.index)
print(f"\nB4: Raw ln(mc)^3 orthogonalized on z_ln?")
print(f"    corr: {comm_cube.corr(resid3_raw_s):.10f}")

# B5: Let's try to find a transformation T such that corr(T(comm_size), comm_cube) is maximized
# This would tell us the functional form
# Try polynomials of comm_size
for deg in [1, 2, 3]:
    poly = comm_size ** deg
    print(f"\nB5: cube ~ comm_size^{deg}")
    print(f"    corr: {comm_cube.corr(poly):.10f}")

# B6: Perhaps cube is just zscore(z_ln^3)?
z_z3 = (z3_ln - z3_ln.mean()) / z3_ln.std()
print(f"\nB6: cube == zscore(z^3) where z=zscore(ln(mc))?")
print(f"    corr: {comm_cube.corr(z_z3):.10f}")

# B7: Maybe cube uses ln(market_cap) directly with orthogonalization
# cube = residuals(ln(mc)^3 ~ ln(mc)) then z-scored
X4 = np.column_stack([np.ones(len(ln_mc)), ln_mc.values])
coeff4, _, _, _ = np.linalg.lstsq(X4, ln3_raw.values, rcond=None)
resid4_raw = ln3_raw.values - X4 @ coeff4
z_resid4 = (resid4_raw - resid4_raw.mean()) / resid4_raw.std()
z_resid4_s = pd.Series(z_resid4, index=ln_mc.index)
print(f"\nB7: cube == zscore(residuals(ln(mc)^3 ~ ln(mc)))?")
print(f"    coeff: intercept={coeff4[0]:.6f}, slope={coeff4[1]:.6f}")
print(f"    corr: {comm_cube.corr(z_resid4_s):.10f}")

# B8: What if we try regressing cube on size and size^3?
# Check if cube is a polynomial of size
print(f"\nB8: Can cube be expressed as polynomial of size?")
# Fit: cube = a + b*size + c*size^2 + d*size^3
s = comm_size.values
X5 = np.column_stack([np.ones(len(s)), s, s**2, s**3])
coeff5, _, _, _ = np.linalg.lstsq(X5, comm_cube.values, rcond=None)
pred = X5 @ coeff5
r2 = 1 - np.sum((comm_cube.values - pred)**2) / np.sum((comm_cube.values - comm_cube.mean())**2)
print(f"    cube ~ a + b*size + c*size^2 + d*size^3")
print(f"    a={coeff5[0]:.6f}, b={coeff5[1]:.6f}, c={coeff5[2]:.6f}, d={coeff5[3]:.6f}")
print(f"    R² = {r2:.6f}")

# B9: Try with ln(mc) instead of size
print(f"\nB9: cube ~ a + b*ln_mc + c*ln_mc^2 + d*ln_mc^3")
s2 = ln_mc.values
X6 = np.column_stack([np.ones(len(s2)), s2, s2**2, s2**3])
coeff6, _, _, _ = np.linalg.lstsq(X6, comm_cube.values, rcond=None)
pred6 = X6 @ coeff6
r2_6 = 1 - np.sum((comm_cube.values - pred6)**2) / np.sum((comm_cube.values - comm_cube.mean())**2)
print(f"    a={coeff6[0]:.6f}, b={coeff6[1]:.6f}, c={coeff6[2]:.6f}, d={coeff6[3]:.6f}")
print(f"    R² = {r2_6:.6f}")

# ── C. Compute OUR formula values and compare ──────────────────────

print("\n" + "=" * 90)
print("C. OUR FORMULA vs COMMERCIAL — CORRELATION CHECK")
print("=" * 90)

# Our formula for cube_of_size:
our_cube_of_size = ln_mc ** 3

print(f"\nOur cube_of_size = ln(market_cap)^3")
print(f"  corr(our_cube, comm_cube)   = {our_cube_of_size.corr(comm_cube):.6f}")
print(f"  corr(our_cube, comm_size)    = {our_cube_of_size.corr(comm_size):.6f}")
print(f"  corr(our_cube, comm_natlog)  = {our_cube_of_size.corr(comm_natlog):.6f}")

# Our formula for size:
our_size = ln_mc
print(f"\nOur size = ln(market_cap)")
print(f"  corr(our_size, comm_size)    = {our_size.corr(comm_size):.6f}")

# Our formula for non_linear_size:
our_nls = ln_mc ** 3 - 0.5 * ln_mc
print(f"\nOur non_linear_size = ln(mc)^3 - 0.5*ln(mc)")
print(f"  corr(our_nls, comm_nls)      = {our_nls.corr(comm_nls):.6f}")
print(f"  corr(our_nls, comm_cube)     = {our_nls.corr(comm_cube):.6f}")

# What if we compare comm_cube with our raw cube using just the signs/ranks?
from scipy.stats import spearmanr
r_s, _ = spearmanr(our_cube_of_size.dropna(), comm_cube.loc[our_cube_of_size.dropna().index])
print(f"\n  Spearman r(our_cube, comm_cube) = {r_s:.6f}")
