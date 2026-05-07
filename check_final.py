import numpy as np
import pandas as pd, glob, warnings
warnings.filterwarnings('ignore')

comm = pd.read_csv('data_cache/ml_data/factors/2026/factors_20260105.csv')
comm = comm[comm['instrument'] == '002001.XSHE'].iloc[0]

def load_raw(symbol):
    date_dirs = sorted(glob.glob('data_cache/market_data/daily/stock_daily/date=*'))
    date_dirs = [d for d in date_dirs if d.split('=')[1] <= '2026-01-05'][-756:]
    frames = []
    for ddir in date_dirs:
        for pf in sorted(glob.glob(f'{ddir}/*.parquet')):
            df = pd.read_parquet(pf)
            df_u = df[df['symbol'] == symbol]
            if not df_u.empty: frames.append(df_u)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=['symbol', 'date']).sort_values('date').reset_index(drop=True)
    df['date'] = pd.to_datetime(df['date'])
    return df.dropna(subset=['date'])

raw = load_raw('002001.SZ')
c = raw['close']
h = raw['high']
l = raw['low']
ret = c.pct_change()

print('=== cumulative_range fine-tune ===')
daily_range_pct = (h - l) / c
for N in range(5, 30):
    s = daily_range_pct.rolling(N).sum().iloc[-1]
    r = comm['cumulative_range'] / s
    if abs(r - 1.0) < 0.2:
        star = " ***" if 0.97 < r < 1.03 else ""
        print(f"  sum({N:2d}d range_pct): {s:.6f}  ratio={r:.4f}{star}")

print()
print('=== historical_sigma EWMA search ===')
for lam in [0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]:
    ewma_var = ret.pow(2).ewm(alpha=1-lam, adjust=False).mean()
    ewma_vol = np.sqrt(ewma_var)
    v = ewma_vol.iloc[-1]
    r = comm['historical_sigma'] / v
    print(f"  EWMA lam={lam:.2f}: {v:.6f}  ratio={r:.4f}")

print()
print('=== historical_sigma - std of returns, various windows ===')
for w in [10, 20, 30, 40, 50, 55, 58, 60, 62, 65, 70, 100]:
    s = ret.rolling(w, min_periods=2).std().iloc[-1]
    r = comm['historical_sigma'] / s
    star = " ***" if 0.97 < r < 1.03 else ""
    print(f"  std_ret_{w:3d} (daily): {s:.6f}  ratio={r:.4f}{star}")
