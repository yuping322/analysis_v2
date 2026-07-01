"""Multi-timeframe market analysis: 3mo, 1mo, 1wk, 3d, today"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

INDEX_DIR = Path('data_cache/market_data/daily/index_daily')
STOCK_VAL_DIR = Path('data_cache/market_data/daily/stock_valuation')
ETF_DIR = Path('data_cache/market_data/daily/etf_hist')

INDEX_NAMES = {
    '000001.SH': '上证指数', '000016.SH': '上证50', '000300.SH': '沪深300',
    '000905.SH': '中证500', '000906.SH': '中证800',
    '399005.SZ': '中小100', '399006.SZ': '创业板指',
    '399101.SZ': '中小板综', '399102.SZ': '创业板综',
    '399303.SZ': '国证2000',
}

def load_index_data():
    records = []
    for d_dir in sorted(INDEX_DIR.glob('date=*')):
        date_str = d_dir.name.replace('date=','')
        if date_str < '2026-01-01':
            continue
        df = pd.read_parquet(d_dir / 'data.parquet')
        df['date'] = pd.Timestamp(date_str)
        records.append(df)
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()

def load_valuation(idx_code):
    """Load valuation from stock_valuation using symbol format."""
    sym = idx_code.lower()
    records = []
    for d_dir in sorted(STOCK_VAL_DIR.glob('date=*')):
        date_str = d_dir.name.replace('date=','')
        if date_str < '2026-01-01':
            continue
        df = pd.read_parquet(d_dir / 'data.parquet')
        df['date'] = pd.Timestamp(date_str)
        records.append(df)
    if not records:
        return {}
    all_val = pd.concat(records, ignore_index=True)
    sub = all_val[all_val.get('symbol', '') == sym].sort_values('date')
    if sub.empty:
        return {}
    latest = sub.iloc[-1]
    return {
        'pe': float(latest.get('pe_ratio')) if pd.notna(latest.get('pe_ratio')) else None,
        'pb': float(latest.get('pb_ratio')) if pd.notna(latest.get('pb_ratio')) else None,
    }

def compute_rsi(closes, period=14):
    if len(closes) < period + 1:
        return None
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100.0
    return 100 - 100 / (1 + avg_gain / avg_loss)

def compute_macd(closes):
    if len(closes) < 26:
        return None, None
    ema12 = pd.Series(closes).ewm(span=12).mean().values
    ema26 = pd.Series(closes).ewm(span=26).mean().values
    dif = ema12 - ema26
    dea = pd.Series(dif).ewm(span=9).mean().values
    return dif[-1], dea[-1]

def compute_adx(closes, period=14):
    """Simplified ADX - just returns directional indicators"""
    if len(closes) < period * 2:
        return None
    # Use close-to-close as proxy for direction
    changes = np.diff(closes[-(period*2):])
    up = np.sum(changes > 0)
    down = np.sum(changes < 0)
    total = up + down
    if total == 0:
        return None
    di_plus = up / total * 100
    di_minus = down / total * 100
    dx = abs(di_plus - di_minus) / (di_plus + di_minus) * 100 if (di_plus + di_minus) > 0 else 0
    return di_plus, di_minus, dx

# ========== MAIN ==========
all_df = load_index_data()
today = pd.Timestamp('2026-07-01')
latest_date = all_df['date'].max()

timeframes = {
    '3mo': today - pd.Timedelta(days=90),
    '1mo': today - pd.Timedelta(days=30),
    '1wk': today - pd.Timedelta(days=7),
    '3d': today - pd.Timedelta(days=3),
}

print(f"{'='*80}")
print(f"  MARKET ANALYSIS REPORT — Multi-Timeframe")
print(f"  Today: {today.date()} | Latest Data: {latest_date.date()}")
print(f"{'='*80}\n")

results = {}
for idx_code, idx_name in INDEX_NAMES.items():
    sub = all_df[all_df['index_code']==idx_code].sort_values('date')
    if len(sub) < 20:
        continue
    closes = sub['close'].values
    dates = sub['date'].values
    highs = sub['high'].values
    lows = sub['low'].values
    latest_close = closes[-1]
    latest_date_actual = pd.Timestamp(dates[-1])

    # 52-week high
    lookback = min(252, len(closes))
    ytd_high = np.max(closes[-lookback:])
    ytd_low = np.min(closes[-lookback:])
    pct_from_high = (latest_close / ytd_high - 1) * 100
    pct_from_low = (latest_close / ytd_low - 1) * 100

    rets = {}
    for tf_label, anchor_dt in timeframes.items():
        mask = dates <= anchor_dt
        if mask.any():
            rets[tf_label] = (latest_close / closes[mask][-1] - 1) * 100
        else:
            rets[tf_label] = None

    # Sequential daily returns (last 5 trading days)
    daily_rets = {}
    for i in range(min(5, len(closes)-1)):
        day_ret = (closes[-(i+1)] / closes[-(i+2)] - 1) * 100
        daily_rets[f'd-{i+1}'] = day_ret

    rsi14 = compute_rsi(closes)
    macd_dif, macd_dea = compute_macd(closes)

    # MAs
    ma5 = np.mean(closes[-5:]) if len(closes) >= 5 else None
    ma10 = np.mean(closes[-10:]) if len(closes) >= 10 else None
    ma20 = np.mean(closes[-20:]) if len(closes) >= 20 else None
    ma50 = np.mean(closes[-50:]) if len(closes) >= 50 else None
    ma120 = np.mean(closes[-120:]) if len(closes) >= 120 else None

    # ADX-like direction
    adx_info = compute_adx(closes)

    # Vol
    log_rets = np.diff(np.log(closes[-21:]))
    ann_vol = np.std(log_rets) * np.sqrt(252) * 100

    # Valuation
    val = load_valuation(idx_code)

    info = {
        'name': idx_name,
        'latest_close': float(f'{latest_close:.2f}'),
        'latest_date': str(latest_date_actual.date()),
        'pct_from_52w_high': float(f'{pct_from_high:.1f}'),
        'pct_from_52w_low': float(f'{pct_from_low:.1f}'),
        'returns': {k: float(f'{v:.2f}') if v is not None else None for k, v in rets.items()},
        'daily_rets': {k: float(f'{v:.2f}') for k, v in daily_rets.items()},
        'rsi14': float(f'{rsi14:.1f}') if rsi14 is not None else None,
        'macd': {'dif': float(f'{macd_dif:.4f}'), 'dea': float(f'{macd_dea:.4f}')} if macd_dif is not None else None,
        'ma': {k: float(f'{v:.2f}') for k, v in {'ma5': ma5, 'ma10': ma10, 'ma20': ma20, 'ma50': ma50, 'ma120': ma120}.items() if v is not None},
        'adx': {'di+': float(f'{adx_info[0]:.1f}'), 'di-': float(f'{adx_info[1]:.1f}'), 'dx': float(f'{adx_info[2]:.1f}')} if adx_info else None,
        'ann_vol': float(f'{ann_vol:.1f}'),
        'valuation': val,
    }
    results[idx_code] = info

    # === PRINT ===
    print(f"▶ {idx_name} ({idx_code})")
    print(f"  Close: {info['latest_close']:>8.2f}  |  Date: {info['latest_date']}")
    print(f"  52w Range: {pct_from_low:+.1f}% ~ {pct_from_high:+.1f}%")
    print(f"  Returns: 3mo={rets.get('3mo', 'N/A')}% 1mo={rets.get('1mo', 'N/A')}% 1wk={rets.get('1wk', 'N/A')}% 3d={rets.get('3d', 'N/A')}%")
    print(f"  Last 5d: ", end="")
    for k, v in sorted(daily_rets.items()):
        print(f"{k}={v:+.2f}% ", end="")
    print()
    
    signals = []
    if rsi14 is not None:
        if rsi14 > 70:
            signals.append(f"⚠ RSI={rsi14:.0f} OVERBOUGHT")
        elif rsi14 < 30:
            signals.append(f"🔻 RSI={rsi14:.0f} OVERSOLD")
        else:
            signals.append(f"RSI={rsi14:.0f} neutral")
    
    if ma5 is not None and ma20 is not None:
        if ma5 > ma20:
            signals.append(f"MA5>{'MA10' if ma10 else ''}{'MA20' if ma20 else ''} BULL")
        else:
            signals.append(f"MA5<MA20 BEAR")
    
    if macd_dif is not None and macd_dea is not None:
        if macd_dif > macd_dea:
            signals.append("MACD>DEA")
        else:
            signals.append("MACD<DEA")
    
    if adx_info:
        if adx_info[2] > 25:
            signals.append(f"Trend DX={adx_info[2]:.0f} STRONG")
        elif adx_info[2] > 20:
            signals.append(f"Trend DX={adx_info[2]:.0f} moderate")
        else:
            signals.append(f"Trend DX={adx_info[2]:.0f} weak/ranging")
    
    print(f"  Signals: {' | '.join(signals)}")
    if val:
        print(f"  Val: PE={val.get('pe','?')} PB={val.get('pb','?')}")
    print(f"  Vol(20d): {ann_vol:.1f}%")
    
    # Stability judgment
    clues = []
    if rsi14 is not None:
        if 40 <= rsi14 <= 60:
            clues.append("RSI mid-range (stable)")
        elif rsi14 > 70:
            clues.append("RSI hot (risk of pullback)")
        elif rsi14 < 30:
            clues.append("RSI cold (potential bounce but trend down)")
    
    if pct_from_high > -5:
        clues.append(f"Near highs -{abs(pct_from_high):.0f}% (overbought risk)")
    elif pct_from_high < -20:
        clues.append(f"Deep from highs -{abs(pct_from_high):.0f}% (value zone)")
    else:
        clues.append(f"Mid-range -{abs(pct_from_high):.0f}% from high")
    
    print(f"  Assessment: {' | '.join(clues)}")
    print()

# === OVERALL MARKET SUMMARY ===
print(f"{'='*80}")
print(f"  MARKET STABILITY SUMMARY")
print(f"{'='*80}")

bullish = sum(1 for r in results.values() if r['rsi14'] is not None and 40 <= r['rsi14'] <= 65)
overbought = sum(1 for r in results.values() if r['rsi14'] is not None and r['rsi14'] > 70)
oversold = sum(1 for r in results.values() if r['rsi14'] is not None and r['rsi14'] < 30)
near_high = sum(1 for r in results.values() if r['pct_from_52w_high'] > -10)
near_low = sum(1 for r in results.values() if r['pct_from_52w_high'] < -20)

print(f"  Indices analyzed: {len(results)}")
print(f"  RSI: {bullish} neutral, {overbought} overbought, {oversold} oversold")
print(f"  Position: {near_high} near highs, {near_low} deep from highs")
print()

# Group indices by state
high_zone = {k: v for k, v in results.items() if v['pct_from_52w_high'] > -5}
mid_zone = {k: v for k, v in results.items() if -20 <= v['pct_from_52w_high'] <= -5}
low_zone = {k: v for k, v in results.items() if v['pct_from_52w_high'] < -20}

if high_zone:
    print(f"  🔴 HIGH ZONE (near peaks):")
    for k, v in high_zone.items():
        print(f"    {v['name']}: -{abs(v['pct_from_52w_high']):.0f}% from high, RSI={v['rsi14']:.0f}")
if mid_zone:
    print(f"  🟡 MID ZONE:")
    for k, v in mid_zone.items():
        print(f"    {v['name']}: -{abs(v['pct_from_52w_high']):.0f}% from high, RSI={v['rsi14']:.0f}")
if low_zone:
    print(f"  🟢 LOW ZONE (deep from highs):")
    for k, v in low_zone.items():
        print(f"    {v['name']}: -{abs(v['pct_from_52w_high']):.0f}% from high, RSI={v['rsi14']:.0f}")

print()
print(f"{'='*80}")
print(f"  STABILITY FORECAST")
print(f"{'='*80}")

# Determine overall market phase
avg_rsi = np.mean([r['rsi14'] for r in results.values() if r['rsi14'] is not None])
print(f"  Average RSI across indices: {avg_rsi:.0f}")

# Check if 中证500 and 国证2000 are at highs
if '000905.SH' in results:
    csi500 = results['000905.SH']
    csi2000 = results.get('399303.SZ', {})
    print(f"\n  ⚠ KEY OBSERVATION:")
    print(f"  中证500: -{abs(csi500['pct_from_52w_high']):.0f}% from 52w high, RSI={csi500['rsi14']:.0f}")
    if csi2000:
        print(f"  国证2000: -{abs(csi2000['pct_from_52w_high']):.0f}% from 52w high, RSI={csi2000['rsi14']:.0f}")

print(f"\n  📊 VERDICT:")

# Check the latest trend direction
latest_trend = []
for k, v in results.items():
    if v['ma'].get('ma5', 0) > v['ma'].get('ma20', 1):
        latest_trend.append('bull')
    else:
        latest_trend.append('bear')
bull_count = latest_trend.count('bull')
bear_count = latest_trend.count('bear')

if bull_count > bear_count * 2:
    print(f"  Broad bull trend ({bull_count}/{len(latest_trend)} indices above MA5/MA20)")
elif bear_count > bull_count * 2:
    print(f"  Broad bear trend ({bear_count}/{len(latest_trend)} indices below MA5/MA20)")
else:
    print(f"  Mixed/divergent ({bull_count} bull, {bear_count} bear)")

if avg_rsi > 65:
    print(f"  Market stretched bullish — wait for pullback before adding positions")
elif avg_rsi < 35:
    print(f"  Market oversold — accumulation zone but trend is down, wait for stabilization pattern")
else:
    print(f"  Market in neutral zone — selective opportunities")

# Identify safest and riskiest
print(f"\n  ✅ Safest (best risk-reward):")
sorted_by_high = sorted(results.values(), key=lambda r: r['pct_from_52w_high'], reverse=True)
for r in sorted_by_high[-3:]:
    print(f"    {r['name']} -{abs(r['pct_from_52w_high']):.0f}% from high, RSI={r['rsi14']:.0f}")

print(f"\n  ⚡ Riskiest (closest to highs):")
for r in sorted_by_high[:3]:
    print(f"    {r['name']} -{abs(r['pct_from_52w_high']):.0f}% from high, RSI={r['rsi14']:.0f}")

print(f"\n  🎯 When will market 'stabilize'?")
if avg_rsi > 65:
    print(f"  Market is extended. Watch for: RSI cooling below 60, MACD cross below signal line on major indices.")
    print(f"  Risk-on assets likely to correct 5-10% first.")
elif avg_rsi < 35:
    print(f"  Market is deeply oversold. Watch for: RSI recovering above 40, +DI crossing above -DI,")
    print(f"  volume expansion on up days. 'Stable' when index holds above MA20 for 3+ days.")
else:
    print(f"  Market is mixed. Watch the divergent sectors:")
    print(f"  - High-flyers (中证500/2000): need correction to bring RSI below 60")
    print(f"  - Value (上证50): need to hold support and build higher lows")
    print(f"  'Stable' when 上证50 breaks MA20 and high-flyers pull back to neutral RSI")

print()
