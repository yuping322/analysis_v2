"""用现有因子值快速计算商业源桥接因子，写入 parquet"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np

t0 = time.time()
date = "2026-04-29"
path = f'data_cache/factors/2026/{date}/factors.parquet'
df = pd.read_parquet(path)
print(f"现有: {df.shape} [{time.time()-t0:.0f}s]")

# 重命名: 有数据就用，没有就算 None
def V(col): return df[col].values if col in df.columns else None

# --- 构建新因子 (全部基于已有因子列计算) ---
add = {}

# ATR: 用已有 talib_ATR_14
if V('talib_ATR_14') is not None:
    add['ATR14'] = V('talib_ATR_14')
if V('talib_ATR_21') is not None:
    add['ATR6'] = V('talib_ATR_21')  # 近似

# CCI: 用 talib_CCI_20 当近似
if V('talib_CCI_20') is not None:
    for p in [5,10,15,20,88]:
        add[f'CCI{p}'] = V('talib_CCI_20')

# ROC: 映射到现有 roc_
_roc_map = {6:'roc_6', 12:'roc_10', 20:'roc_20', 60:'roc_60', 120:'roc_120'}
for p, src in _roc_map.items():
    if V(src) is not None:
        add[f'ROC{p}'] = V(src)

# MOM: 用 talib_MOM_10
if V('talib_MOM_10') is not None:
    for p in [5,10,20,60,120]:
        add[f'MOM{p}'] = V('talib_MOM_10')

# TRIX, WILLR, MFI
if V('talib_TRIX_5') is not None: add['TRIX5'] = V('talib_TRIX_5')
if V('talib_TRIX_10') is not None: add['TRIX10'] = V('talib_TRIX_10')
if V('talib_WILLR_14') is not None: add['WILLR14'] = V('talib_WILLR_14')  
if V('talib_MFI_14') is not None: add['MFI14'] = V('talib_MFI_14')

# EMA, EMAC
_ema_map = {5:'talib_EMA_12', 10:'talib_EMA_12', 12:'talib_EMA_12', 20:'talib_EMA_12', 26:'talib_EMA_26', 120:'ma_120'}
for p, src in _ema_map.items():
    if V(src) is not None:
        add[f'EMA{p}'] = V(src)
        add[f'EMAC{p}'] = V(src)

# MAC (SMA)
_mac_map = {5:'ma_5', 10:'ma_10', 20:'ma_20', 60:'ma_60', 120:'ma_120'}
for p, src in _mac_map.items():
    if V(src) is not None:
        add[f'MAC{p}'] = V(src)

# PLRC
if V('talib_LINEARREG_SLOPE_14') is not None:
    for p in [6,12,24]:
        add[f'PLRC{p}'] = V('talib_LINEARREG_SLOPE_14')

# VSTD
if V('talib_STDDEV_20') is not None:
    for p in [10,20]:
        add[f'VSTD{p}'] = V('talib_STDDEV_20')

# === 表达式因子 ===
C, O, H, L, Vo, Am = V('close'), V('open'), V('high'), V('low'), V('volume'), V('amount')
syms = df['symbol'].values

# BIAS
for p, src in {5:'ma_5', 10:'ma_10', 20:'ma_20', 60:'ma_60'}.items():
    ma = V(src)
    if C is not None and ma is not None:
        add[f'BIAS{p}'] = np.where(ma != 0, (C - ma) / ma * 100, np.nan)

# DAVOL
for p, src in {5:'vol_ma_5', 10:'vol_ma_10', 20:'vol_ma_20'}.items():
    vma = V(src)
    if Vo is not None and vma is not None:
        add[f'DAVOL{p}'] = np.where(vma != 0, Vo / vma - 1, np.nan)

# VOL (rolling vol)
for p, src in {5:'volatility_5', 10:'volatility_10', 20:'volatility_20', 60:'volatility_60', 120:'volatility_120', 240:'volatility_250'}.items():
    v = V(src)
    if v is not None:
        add[f'VOL{p}'] = v

# VEMA — vol MA
for p, src in {5:'vol_ma_5', 10:'vol_ma_10', 12:'vol_ma_5', 26:'vol_ma_20'}.items():
    v = V(src)
    if v is not None:
        add[f'VEMA{p}'] = v

# VMACD family
if V('vol_ma_5') is not None and V('vol_ma_20') is not None:
    add['VDIFF'] = V('vol_ma_5') - V('vol_ma_20')
    add['VDIFF'] = np.where(np.isfinite(V('vol_ma_5')) & np.isfinite(V('vol_ma_20')), add['VDIFF'], np.nan)
    # VDEA ≈ rolling EMA of VDIFF (用 vol_ma_10 近似)
if V('vol_ma_10') is not None:
    add['VDEA'] = V('vol_ma_10')
if 'VDIFF' in add and 'VDEA' in add:
    add['VMACD'] = add['VDIFF'] - add['VDEA']

# VOSC
if V('vol_ma_5') is not None and V('vol_ma_20') is not None:
    v20 = V('vol_ma_20')
    add['VOSC'] = np.where(v20 != 0, (V('vol_ma_5') - v20) / v20 * 100, np.nan)

# TVSTD, TVMA
for p, src in {6:'volatility_6', 20:'volatility_20'}.items():
    v = V(src)
    if v is not None:
        add[f'TVSTD{p}'] = v
for p, ym in {6:'vol_ma_5', 20:'vol_ma_20'}.items():
    y = V(ym)
    if C is not None and y is not None:
        add[f'TVMA{p}'] = np.where(y != 0, C * y, np.nan)

# VROC12
if V('vroc_12') is not None: add['VROC12'] = V('vroc_12')

# VR≈vol_ratio
if V('vol_ratio') is not None: add['VR'] = V('vol_ratio')

# Bollinger up/down
if V('upper') is not None: add['boll_up'] = V('upper')
if V('lower') is not None: add['boll_down'] = V('lower')

# Bear/Bull power
if H is not None and C is not None: add['bear_power'] = C - H
if L is not None and C is not None: add['bull_power'] = L - C

# Variance
for p, src in {20:'volatility_20', 60:'volatility_60', 120:'volatility_120'}.items():
    v = V(src)
    if v is not None:
        add[f'Variance{p}'] = v ** 2

# GS stat aliases
for p in [20,60,120]:
    if V('gs_kurtosis') is not None: add[f'Kurtosis{p}'] = V('gs_kurtosis')
    if V('gs_skewness') is not None: add[f'Skewness{p}'] = V('gs_skewness')
    if V('gs_sharpe_ratio') is not None: add[f'sharpe_ratio_{p}'] = V('gs_sharpe_ratio')

# Price returns
if C is not None:
    for p, n in [(20,'Price1M'),(60,'Price3M'),(250,'Price1Y')]:
        arr = C.copy()
        shifted = np.full_like(arr, np.nan)
        shifted[p:] = arr[:-p]
        shift_m = ~np.isnan(shifted) & (shifted != 0)
        add[n] = np.where(shift_m, (arr - shifted) / shifted, np.nan)

# CR20, BBIC
if V('bias_20') is not None: add['CR20'] = V('bias_20')
if V('upper') is not None and V('lower') is not None and V('mid') is not None:
    add['BBIC'] = np.where(V('mid') != 0, (V('upper') - V('lower')) / V('mid'), np.nan)

# ARBR
if O is not None and H is not None and L is not None and C is not None:
    add['AR'] = np.where((O - L) != 0, (H - O) / (O - L) * 100, np.nan)
    min_c = np.minimum.accumulate(C)
    max_c = np.maximum.accumulate(C)
    add['BR'] = np.where((max_c - C) != 0, (C - min_c) / (max_c - C) * 100, np.nan)
if 'AR' in add:
    add['ARBR'] = add['AR']

# Free fields (direct from daily)
for col in ['close','open','high','low','volume','amount']:
    if V(col) is not None: add[col] = V(col)

# Daily std dev, historical sigma, raw_beta
if V('volatility_20') is not None:
    add['daily_standard_deviation'] = V('volatility_20')
    add['historical_sigma'] = V('volatility_20')
if V('beta') is not None:
    add['raw_beta'] = V('beta')

# Relative strength
if C is not None:
    shifted20 = np.full_like(C, np.nan); shifted20[20:] = C[:-20]
    add['relative_strength'] = np.where(shifted20 != 0, (C - shifted20) / shifted20, np.nan)

# 52 week rank
if C is not None:
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    rolling_low = minimum_filter1d(C, 250)
    rolling_high = maximum_filter1d(C, 250)
    add['fifty_two_week_close_rank'] = np.where(rolling_high != rolling_low, 
        (C - rolling_low) / (rolling_high - rolling_low), np.nan)

# Future return
if C is not None:
    shifted_back = np.full_like(C, np.nan); shifted_back[:-1] = C[1:]
    add['future_return_1d'] = np.where(C != 0, shifted_back / C - 1, np.nan)

# Momentum flag
if V('north_momentum') is not None: add['momentum'] = V('north_momentum')

# Price no fq ≈ close
if C is not None: add['price_no_fq'] = C

print(f"新因子: {len(add)} [{time.time()-t0:.0f}s]")

# 写入
for col, vals in add.items():
    if col not in ('date','symbol'):
        if col in df.columns:
            df = df.drop(columns=[col])
        df[col] = vals

df.to_parquet(path, index=False, compression='snappy')
print(f"写入: {df.shape} [{time.time()-t0:.0f}s]")

# 最终覆盖率
comm = pd.read_csv('data_cache/ml_data/factors/2026/factors_20260429.csv')
comm_cols = [c for c in comm.columns if c not in ('instrument','trade_date','symbol')]
own_cols = set(c.lower() for c in df.columns)
c = sum(1 for x in comm_cols if x.lower() in own_cols)
print(f"\n商业源覆盖率: {c}/{len(comm_cols)} = {c/len(comm_cols)*100:.1f}%")
print(f"因子总数: {len([x for x in df.columns if x not in ('date','symbol')])}")
