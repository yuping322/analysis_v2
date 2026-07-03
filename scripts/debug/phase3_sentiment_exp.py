"""
Phase 3 — 双维度条件化实验 (因子 Regime × 情绪 Regime)
测试情绪 regime 对 10d 最优策略的额外提升
"""

import pandas as pd
import numpy as np
import warnings, os, time
warnings.filterwarnings("ignore")

FACTOR_PANEL = "data_cache/temp/research/phase1_e1/factor_panel.parquet"
REGIME_CSV = "data_cache/temp/research/phase0_q3/csi300_with_transitions.csv"
SENTIMENT_CSV = "data_cache/temp/research/s1_final_results.csv"
OUTPUT_DIR = "data_cache/temp/research/phase3_sentiment"
INITIAL_CAPITAL = 1_000_000
TOP_K_PCT = 0.20
TRANSACTION_COST = 0.002

# Factor weights (from Phase 2.1)
REGIME_FACTOR_WEIGHTS = {
    "QUIET": {
        "VOL5": -2.0, "VOL10": -1.5, "TVMA6": -1.5, "money_flow_20": -1.0,
        "fifty_two_week_close_rank": +2.0, "cfo_to_ev": +1.5,
        "eps_ttm": +1.0, "roe_ttm": +0.5, "MAC60": +1.0, "BIAS10": -0.5,
    },
    "HIGH_VOL": {
        "Price1M": -2.0, "BIAS10": -1.5, "ROC6": -1.5,
        "MAC10": +1.5, "MAC20": +2.0, "VOL5": +1.5, "VOL10": +1.0,
        "fifty_two_week_close_rank": +1.0, "MFI14": -1.0,
    },
    "TRENDING_UP": {
        "MAC20": +2.0, "MAC10": +1.5, "MAC60": +1.0,
        "fifty_two_week_close_rank": +1.5, "VOL5": -0.5, "cfo_to_ev": +0.5,
    },
    "TRENDING_DOWN": {},
}
ALL_FACTORS = set()
for w in REGIME_FACTOR_WEIGHTS.values():
    ALL_FACTORS.update(w.keys())

FREQ = 10  # optimal from Phase 2.2
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === 1. Load data ===
print("="*60)
print("Phase 3 — Dual Regime Conditioning (Factor × Sentiment)")
print("="*60)
print("[1/4] Loading data...")
fp = pd.read_parquet(FACTOR_PANEL)
fp['date_str'] = fp['trade_date'].dt.strftime('%Y-%m-%d')

reg = pd.read_csv(REGIME_CSV)
reg = reg[reg['regime'].notna() & (reg['regime'] != '')].copy()
reg['date_str'] = reg['date'].astype(str)

# Sentiment data
sent = pd.read_csv(SENTIMENT_CSV)
sent['date'] = pd.to_datetime(sent['date'])
sent['date_str'] = sent['date'].dt.strftime('%Y-%m-%d')
sent = sent[['date_str', 'regime', 'premium', 'prem_quintile']].copy()
sent.columns = ['date_str', 'sent_regime', 'premium', 'prem_quintile']

# Full calendar for forward-filling
bt_start = fp['trade_date'].min()
bt_end = fp['trade_date'].max()
full_cal = pd.DataFrame({
    'date_str': [d.strftime('%Y-%m-%d') for d in pd.date_range(bt_start, bt_end, freq='B')]
})
sent_ff = full_cal.merge(sent, on='date_str', how='left')
# Forward-fill sentiment regime
sent_ff['sent_regime'] = sent_ff['sent_regime'].ffill()
sent_ff['prem_quintile'] = sent_ff['prem_quintile'].ffill()
sent_ff['premium'] = sent_ff['premium'].ffill()
sent_ff = sent_ff.dropna(subset=['sent_regime'])

# Merge all data
fp = fp.merge(reg[['date_str', 'regime', 'ret_20d', 'price_position']], on='date_str', how='left')
fp = fp.merge(sent_ff[['date_str', 'sent_regime', 'prem_quintile', 'premium']], on='date_str', how='left')
fp = fp.dropna(subset=['regime', 'sent_regime'])

print(f"  Loaded {len(fp)} rows, {fp['date_str'].nunique()} dates with dual regime data")
factor_cols = [c for c in fp.columns if c not in (
    'instrument', 'trade_date', 'close', 'date_str', 'regime', 'ret_20d',
    'price_position', 'sent_regime', 'prem_quintile', 'premium')]
available = set(factor_cols) & ALL_FACTORS
print(f"  Available regime factors: {len(available)}/{len(ALL_FACTORS)}")

dates_sorted = sorted(fp['date_str'].unique())
print(f"  Date range: {dates_sorted[0]} -> {dates_sorted[-1]} ({len(dates_sorted)} days)")

# === 2. Lookup structures ===
close_lookup = {}
for _, row in fp.iterrows():
    close_lookup[(row['instrument'], row['date_str'])] = float(row['close'])
date_groups = dict(tuple(fp.groupby('date_str')))
regime_lookup = dict(zip(fp['date_str'], fp['regime']))
ret20d_lookup = dict(zip(fp['date_str'], fp.get('ret_20d', 0.0)))
pp_lookup = dict(zip(fp['date_str'], fp.get('price_position', 0.5)))
sent_regime_lookup = dict(zip(fp['date_str'], fp['sent_regime']))
sent_quintile_lookup = dict(zip(fp['date_str'], fp['prem_quintile']))

# === 3. Factor scoring ===
def compute_regime_score(day_data, regime, factor_cols):
    weights = REGIME_FACTOR_WEIGHTS.get(regime, {})
    scores = np.zeros(len(day_data), dtype=float)
    has_any = np.zeros(len(day_data), dtype=bool)
    for fc, w in weights.items():
        if fc not in day_data.columns:
            continue
        vals = day_data[fc].values
        valid = ~np.isnan(vals)
        if valid.sum() < 20:
            continue
        order = np.argsort(vals[valid])
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        z = (rank / max(1, len(rank) - 1)) * 2.0 - 1.0
        scores[valid] += w * z
        has_any[valid] = True
    scores[~has_any] = np.nan
    return scores

# === 4. Backtest with configurable target_exposure ===
def run_backtest(dates, freq=10,
                 use_factor_risk=False,             # factor regime risk overlay
                 sentiment_exposure=None,            # {sent_regime: target_exposure}
                 ):
    """Backtest with dual regime conditioning."""
    portfolio_value = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0  # track actual deployed exposure
    daily_records = []

    for i, date in enumerate(dates):
        regime = regime_lookup.get(date, 'QUIET')
        sent_regime = sent_regime_lookup.get(date, 'normal')
        ret_20d = ret20d_lookup.get(date, 0.0)
        price_pos = pp_lookup.get(date, 0.5)
        is_rebalance = (i % freq == 0)

        # Target exposure from factor regime risk overlay
        target_exp = 1.0
        if use_factor_risk:
            if regime == 'TRENDING_DOWN':
                target_exp = 0.0
            elif regime == 'HIGH_VOL':
                target_exp = 0.5
            if ret_20d < -0.03:
                target_exp = 0.0

        # Sentiment-based exposure modulation (overrides factor risk if set)
        if sentiment_exposure is not None:
            target_exp = sentiment_exposure.get(sent_regime, 1.0)

        # Step 1: Daily PnL
        daily_return = 0.0
        if holdings:
            stock_returns = []
            dropped = []
            for inst, prev_close in holdings.items():
                today_close = close_lookup.get((inst, date))
                if today_close is not None and today_close > 0 and prev_close > 0:
                    stock_returns.append(today_close / prev_close - 1.0)
                    holdings[inst] = today_close
                else:
                    dropped.append(inst)
            for inst in dropped:
                del holdings[inst]
            if stock_returns:
                daily_return = float(np.mean(stock_returns)) * cur_exp
        portfolio_value *= 1.0 + daily_return

        # Step 2: Rebalance
        day_data = date_groups.get(date)
        if is_rebalance:
            if target_exp <= 0.0:
                holdings.clear()
                cur_exp = 0.0
            elif day_data is None or len(day_data) < 50:
                holdings.clear()
                cur_exp = 0.0
            else:
                day_data = day_data.copy()
                scores = compute_regime_score(day_data, regime, factor_cols)
                day_data['score'] = scores
                valid_d = day_data.dropna(subset=['score'])
                if len(valid_d) < 30:
                    holdings.clear()
                    cur_exp = 0.0
                else:
                    valid_d = valid_d.sort_values('score', ascending=False)
                    n_select = max(1, int(len(valid_d) * TOP_K_PCT))
                    selected = valid_d.head(n_select)
                    new_holdings = {}
                    for _, row in selected.iterrows():
                        c = float(row['close'])
                        if c > 0:
                            new_holdings[row['instrument']] = c
                    if not new_holdings:
                        holdings.clear()
                        cur_exp = 0.0
                    else:
                        tc = portfolio_value * target_exp * TRANSACTION_COST * 2.0
                        portfolio_value -= tc
                        holdings = new_holdings
                        cur_exp = target_exp

        daily_records.append({
            'date': date, 'regime': regime,
            'sent_regime': sent_regime,
            'portfolio_value': round(portfolio_value, 2),
            'daily_return': round(daily_return, 6),
            'n_held': len(holdings),
            'target_exposure': cur_exp,
        })
    return pd.DataFrame(daily_records)

def compute_metrics(df):
    equity = df['portfolio_value'].values
    returns = np.diff(equity) / equity[:-1]
    if len(returns) < 20: return None
    ann_ret = float(np.mean(returns) * 252)
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    max_dd = float(np.min(dd))
    total_ret = float(cum[-1] - 1.0)
    win_rate = float((returns > 0).mean())
    return {'total_return': total_ret, 'ann_return': ann_ret,
            'sharpe': sharpe, 'max_dd': max_dd,
            'win_rate': win_rate, 'n_days': len(df)}

# === 5. Experiments ===
print("\n[2/4] Running sentiment modulation experiments at 10d frequency...")
t0 = time.time()
results_all = []
is_dates = [d for d in dates_sorted if d < '2025-07-01']
oos_dates = [d for d in dates_sorted if d >= '2025-07-01']

# Baseline: 10d state_risk (Phase 2.2 best)
print("\n--- Baseline: 10d state_risk ---")
for period_name, period_dates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
    df = run_backtest(period_dates, freq=10, use_factor_risk=True, sentiment_exposure=None)
    m = compute_metrics(df)
    if m:
        results_all.append({'freq': f'{FREQ}d', 'scenario': f'baseline_state_risk_{period_name}', **m})
        print(f"  {period_name:5s} | Sharpe={m['sharpe']:.4f} | Ret={m['ann_return']*100:.1f}% | DD={m['max_dd']:.2%}")

# Sentiment-only exposure schemes (no factor risk overlay)
exposure_schemes = {
    'sent_only_exit_fear':        {'euphoria': 1.0, 'normal': 1.0, 'freezing': 0.0},
    'sent_only_reduce_normal':    {'euphoria': 1.0, 'normal': 0.5, 'freezing': 0.0},
    'sent_only_agg_reduce':       {'euphoria': 1.0, 'normal': 0.3, 'freezing': 0.0},
    'sent_only_partial_fear':     {'euphoria': 1.0, 'normal': 1.0, 'freezing': 0.3},
    'sent_only_euphoria_only':    {'euphoria': 1.0, 'normal': 0.0, 'freezing': 0.0},
}
# Also with factor risk + sentiment combined
combined_schemes = {
    'sent+factor_exit_fear':      {'euphoria': 0.7, 'normal': 0.5, 'freezing': 0.0},
    'sent+factor_euphoria_boost': {'euphoria': 1.0, 'normal': 0.5, 'freezing': 0.0},
    'sent+factor_conservative':   {'euphoria': 0.7, 'normal': 0.3, 'freezing': 0.0},
}

print("\n--- Sentiment-Only Exposure ---")
for scheme_name, exp_map in exposure_schemes.items():
    for period_name, period_dates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
        df = run_backtest(period_dates, freq=10, use_factor_risk=False, sentiment_exposure=exp_map)
        m = compute_metrics(df)
        if m:
            results_all.append({'freq': f'{FREQ}d', 'scenario': f'{scheme_name}_{period_name}', **m})
    # Print summary line
    for period_name in ['OOS', 'FULL']:
        rows = [r for r in results_all if r['scenario'] == f'{scheme_name}_{period_name}']
        if rows:
            r = rows[-1]
            print(f"  {scheme_name:30s} {period_name:5s} | Sharpe={r['sharpe']:.4f} | Ret={r['ann_return']*100:.1f}% | DD={r['max_dd']:.2%}")

print("\n--- Combined: Sentiment + Factor Risk ---")
for scheme_name, exp_map in combined_schemes.items():
    for period_name, period_dates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
        df = run_backtest(period_dates, freq=10, use_factor_risk=False, sentiment_exposure=exp_map)
        m = compute_metrics(df)
        if m:
            results_all.append({'freq': f'{FREQ}d', 'scenario': f'{scheme_name}_{period_name}', **m})
    for period_name in ['OOS', 'FULL']:
        rows = [r for r in results_all if r['scenario'] == f'{scheme_name}_{period_name}']
        if rows:
            r = rows[-1]
            print(f"  {scheme_name:30s} {period_name:5s} | Sharpe={r['sharpe']:.4f} | Ret={r['ann_return']*100:.1f}% | DD={r['max_dd']:.2%}")

# Quintile-based: use prem_quintile as exposure modulator
print("\n--- Quintile-Based Exposure ---")
# Idea: higher prem_quintile → more exposure (premium = bullish sentiment)
quintile_exp = {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 1.0}
# Alternative: lower quintile → more exposure (premium = overbought, mean reversion)
quintile_exp_rev = {1: 1.0, 2: 0.8, 3: 0.6, 4: 0.4, 5: 0.2}

# For quintile-based, we need a modified backtest that uses quintile
def run_backtest_quintile(dates, quintile_exp_map, freq=10):
    """Backtest with prem_quintile-based exposure."""
    portfolio_value = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0
    daily_records = []
    for i, date in enumerate(dates):
        regime = regime_lookup.get(date, 'QUIET')
        prem_q = sent_quintile_lookup.get(date, 3)
        target_exp = quintile_exp_map.get(prem_q, 0.5)
        is_rebalance = (i % freq == 0)
        daily_return = 0.0
        if holdings:
            stock_returns = []
            dropped = []
            for inst, prev_close in holdings.items():
                today_close = close_lookup.get((inst, date))
                if today_close is not None and today_close > 0 and prev_close > 0:
                    stock_returns.append(today_close / prev_close - 1.0)
                    holdings[inst] = today_close
                else:
                    dropped.append(inst)
            for inst in dropped: del holdings[inst]
            if stock_returns: daily_return = float(np.mean(stock_returns)) * cur_exp
        portfolio_value *= 1.0 + daily_return
        day_data = date_groups.get(date)
        if is_rebalance:
            if target_exp <= 0.0:
                holdings.clear()
                cur_exp = 0.0
            elif day_data is None or len(day_data) < 50:
                holdings.clear()
                cur_exp = 0.0
            else:
                day_data = day_data.copy()
                scores = compute_regime_score(day_data, regime, factor_cols)
                day_data['score'] = scores
                valid_d = day_data.dropna(subset=['score'])
                if len(valid_d) < 30:
                    holdings.clear()
                    cur_exp = 0.0
                else:
                    valid_d = valid_d.sort_values('score', ascending=False)
                    n_select = max(1, int(len(valid_d) * TOP_K_PCT))
                    selected = valid_d.head(n_select)
                    new_holdings = {}
                    for _, row in selected.iterrows():
                        c = float(row['close'])
                        if c > 0: new_holdings[row['instrument']] = c
                    if not new_holdings:
                        holdings.clear()
                        cur_exp = 0.0
                    else:
                        tc = portfolio_value * target_exp * TRANSACTION_COST * 2.0
                        portfolio_value -= tc
                        holdings = new_holdings
                        cur_exp = target_exp
        daily_records.append({
            'date': date,
            'portfolio_value': round(portfolio_value, 2),
            'target_exposure': cur_exp,
        })
    return pd.DataFrame(daily_records)

for qname, qmap in [('quintile_direct', quintile_exp), ('quintile_reverse', quintile_exp_rev)]:
    for period_name, period_dates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
        df = run_backtest_quintile(period_dates, qmap, freq=FREQ)
        m = compute_metrics(df)
        if m:
            results_all.append({'freq': f'{FREQ}d', 'scenario': f'{qname}_{period_name}', **m})
    for period_name in ['OOS', 'FULL']:
        rows = [r for r in results_all if r['scenario'] == f'{qname}_{period_name}']
        if rows:
            r = rows[-1]
            print(f"  {qname:30s} {period_name:5s} | Sharpe={r['sharpe']:.4f} | Ret={r['ann_return']*100:.1f}% | DD={r['max_dd']:.2%}")


# === Combined Experiments: quintile_reverse + override signals ===

def run_backtest_combined(dates, quintile_exp_map, overrides=None, freq=10):
    """Backtest with quintile base exposure + override conditions."""
    portfolio_value = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0
    daily_records = []
    for i, date in enumerate(dates):
        regime = regime_lookup.get(date, 'QUIET')
        sent_regime = sent_regime_lookup.get(date, 'normal')
        ret_20d = ret20d_lookup.get(date, 0.0)
        price_pos = pp_lookup.get(date, 0.5)
        prem_q = sent_quintile_lookup.get(date, 3)
        target_exp = quintile_exp_map.get(prem_q, 0.5)
        is_rebalance = (i % freq == 0)
        if overrides:
            for ov in sorted(overrides, key=lambda x: x.get('priority', 0)):
                if ov['condition'](regime, sent_regime, ret_20d, price_pos, prem_q):
                    if ov['action'] == 'set_zero':
                        target_exp = 0.0
                    elif ov['action'] == 'set_one':
                        target_exp = 1.0
        target_exp = max(0.0, min(1.0, target_exp))
        daily_return = 0.0
        if holdings:
            stock_returns = []
            dropped = []
            for inst, prev_close in holdings.items():
                today_close = close_lookup.get((inst, date))
                if today_close is not None and today_close > 0 and prev_close > 0:
                    stock_returns.append(today_close / prev_close - 1.0)
                    holdings[inst] = today_close
                else:
                    dropped.append(inst)
            for inst in dropped: del holdings[inst]
            if stock_returns: daily_return = float(np.mean(stock_returns)) * cur_exp
        portfolio_value *= 1.0 + daily_return
        day_data = date_groups.get(date)
        if is_rebalance:
            if target_exp <= 0.0:
                holdings.clear(); cur_exp = 0.0
            elif day_data is None or len(day_data) < 50:
                holdings.clear(); cur_exp = 0.0
            else:
                day_data = day_data.copy()
                scores = compute_regime_score(day_data, regime, factor_cols)
                day_data['score'] = scores
                valid_d = day_data.dropna(subset=['score'])
                if len(valid_d) < 30:
                    holdings.clear(); cur_exp = 0.0
                else:
                    valid_d = valid_d.sort_values('score', ascending=False)
                    n_select = max(1, int(len(valid_d) * TOP_K_PCT))
                    selected = valid_d.head(n_select)
                    new_holdings = {}
                    for _, row in selected.iterrows():
                        c = float(row['close'])
                        if c > 0: new_holdings[row['instrument']] = c
                    if not new_holdings:
                        holdings.clear(); cur_exp = 0.0
                    else:
                        tc = portfolio_value * target_exp * TRANSACTION_COST * 2.0
                        portfolio_value -= tc
                        holdings = new_holdings
                        cur_exp = target_exp
        daily_records.append({
            'date': date,
            'portfolio_value': round(portfolio_value, 2),
            'target_exposure': cur_exp,
        })
    return pd.DataFrame(daily_records)

_fear_exit = lambda r, sr, ret, pp, pq: sr == 'freezing'
_p1d_exit = lambda r, sr, ret, pp, pq: (ret > 3.0) or (pp < 0.262)
_td_exit = lambda r, sr, ret, pp, pq: r == 'TRENDING_DOWN'
_p1d_enter = lambda r, sr, ret, pp, pq: ret < -2.9

combined_scenarios = [
    ('qr+fear',       'qr rev + freezing->0',    10, 'set_zero', _fear_exit),
    ('qr+p1d_exit',   'qr rev + p1d exit->0',     10, 'set_zero', _p1d_exit),
    ('qr+td',         'qr rev + TRENDING_DOWN->0', 10, 'set_zero', _td_exit),
    ('qr_all_override','qr rev + all exits->0',      10, 'set_zero',
        lambda r,sr,ret,pp,pq: sr=='freezing' or (ret>3.0 or pp<0.262) or r=='TRENDING_DOWN'),
    ('qr+p1d_enter',  'qr rev + p1d enter->1',     20, 'set_one',  _p1d_enter),
    ('qr+td+p1d_exit','qr rev + TD+p1d exit->0',  10, 'set_zero',
        lambda r,sr,ret,pp,pq: r=='TRENDING_DOWN' or (ret>3.0 or pp<0.262)),
]

print("\n--- Combined Experiments (quintile_reverse base + overrides) ---")
for sname, sdesc, priority, action, condition in combined_scenarios:
    overrides = [{'name': sname, 'condition': condition, 'action': action, 'priority': priority}]
    for period_name, period_dates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
        df = run_backtest_combined(period_dates, quintile_exp_rev, overrides=overrides, freq=FREQ)
        m = compute_metrics(df)
        if m:
            results_all.append({'freq': f'{FREQ}d', 'scenario': f'{sname}_{period_name}', **m})
    for period_name in ['OOS', 'FULL']:
        rows = [r for r in results_all if r['scenario'] == f'{sname}_{period_name}']
        if rows:
            r = rows[-1]
            print(f"  {sname:30s} {period_name:5s} | Sharpe={r['sharpe']:.4f} | Ret={r['ann_return']*100:.1f}% | DD={r['max_dd']:.2%}")

# === Regime-Conditional Premium: DIRECT in HIGH_VOL, REVERSE otherwise ===
def run_backtest_regime_cond(dates, freq=10):
    """HIGH_VOL→direct(Q5=high), QUIET/TD→reverse(Q1=high), TU→neutral."""
    portfolio_value = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0
    daily_records = []
    for i, date in enumerate(dates):
        regime = regime_lookup.get(date, 'QUIET')
        prem_q = sent_quintile_lookup.get(date, 3)
        if regime == 'HIGH_VOL':
            target_exp = quintile_exp.get(prem_q, 0.5)  # direct: high prem = high exp
        elif regime in ('QUIET', 'TRENDING_DOWN'):
            target_exp = quintile_exp_rev.get(prem_q, 0.5)  # reverse: low prem = high exp
        else:  # TRENDING_UP — neutral
            target_exp = 0.5
        is_rebalance = (i % freq == 0)
        daily_return = 0.0
        if holdings:
            stock_returns = []
            dropped = []
            for inst, prev_close in holdings.items():
                today_close = close_lookup.get((inst, date))
                if today_close is not None and today_close > 0 and prev_close > 0:
                    stock_returns.append(today_close / prev_close - 1.0)
                    holdings[inst] = today_close
                else:
                    dropped.append(inst)
            for inst in dropped: del holdings[inst]
            if stock_returns: daily_return = float(np.mean(stock_returns)) * cur_exp
        portfolio_value *= 1.0 + daily_return
        day_data = date_groups.get(date)
        if is_rebalance:
            if target_exp <= 0.0:
                holdings.clear(); cur_exp = 0.0
            elif day_data is None or len(day_data) < 50:
                holdings.clear(); cur_exp = 0.0
            else:
                day_data = day_data.copy()
                scores = compute_regime_score(day_data, regime, factor_cols)
                day_data['score'] = scores
                valid_d = day_data.dropna(subset=['score'])
                if len(valid_d) < 30:
                    holdings.clear(); cur_exp = 0.0
                else:
                    valid_d = valid_d.sort_values('score', ascending=False)
                    n_select = max(1, int(len(valid_d) * TOP_K_PCT))
                    selected = valid_d.head(n_select)
                    new_holdings = {}
                    for _, row in selected.iterrows():
                        c = float(row['close'])
                        if c > 0: new_holdings[row['instrument']] = c
                    if not new_holdings:
                        holdings.clear(); cur_exp = 0.0
                    else:
                        tc = portfolio_value * target_exp * TRANSACTION_COST * 2.0
                        portfolio_value -= tc
                        holdings = new_holdings
                        cur_exp = target_exp
        daily_records.append({
            'date': date,
            'portfolio_value': round(portfolio_value, 2),
            'target_exposure': cur_exp,
        })
    return pd.DataFrame(daily_records)

print("\n--- Regime-Conditional Premium ---")
for period_name, period_dates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
    df = run_backtest_regime_cond(period_dates, freq=FREQ)
    m = compute_metrics(df)
    if m:
        results_all.append({'freq': f'{FREQ}d', 'scenario': f'regime_conditional_{period_name}', **m})
for period_name in ['OOS', 'FULL']:
    rows = [r for r in results_all if r['scenario'] == f'regime_conditional_{period_name}']
    if rows:
        r = rows[-1]
        print(f"  regime_conditional{'':14s} {period_name:5s} | Sharpe={r['sharpe']:.4f} | Ret={r['ann_return']*100:.1f}% | DD={r['max_dd']:.2%}")

# === 6. Summary ===
print("\n\n[4/4] Summary — All Phase 3 Results Sorted by OOS Sharpe")
results_df = pd.DataFrame(results_all)
oos_only = results_df[results_df['scenario'].str.contains('_OOS')].sort_values('sharpe', ascending=False)
print(f"\n{'Scenario':40s} {'Sharpe':>8} {'AnnRet%':>8} {'MaxDD%':>8} {'WinRate':>8}")
print("-" * 75)
for _, r in oos_only.iterrows():
    print(f"{r['scenario']:40s} {r['sharpe']:>8.2f} {r['ann_return']*100:>7.1f}% {r['max_dd']*100:>7.1f}% {r['win_rate']:>7.1%}")

results_df.to_csv(f"{OUTPUT_DIR}/phase3_results.csv", index=False)
print(f"\nSaved to {OUTPUT_DIR}/phase3_results.csv")

best_oos = oos_only.iloc[0]
print(f"\n=== BEST OOS CONFIG ===")
print(f"  Scenario: {best_oos['scenario']}")
print(f"  Sharpe:   {best_oos['sharpe']:.4f}")
print(f"  Ann Ret:  {best_oos['ann_return']*100:.2f}%")
print(f"  Max DD:   {best_oos['max_dd']*100:.2f}%")
print(f"  Total:    {best_oos['total_return']*100:.2f}%")
print(f"  Win Rate: {best_oos['win_rate']:.1%}")

# Compare with Phase 2.2 baseline
baseline = [r for r in results_all if r['scenario'] == 'baseline_state_risk_OOS']
if baseline:
    b = baseline[0]
    print(f"\n=== Comparison with Phase 2.2 Baseline ===")
    print(f"  Baseline:  Sharpe {b['sharpe']:.4f}, Ret {b['ann_return']*100:.1f}%")
    print(f"  Best:      Sharpe {best_oos['sharpe']:.4f}, Ret {best_oos['ann_return']*100:.1f}%")
    print(f"  Δ Sharpe:  {best_oos['sharpe'] - b['sharpe']:+.4f}")
    print(f"  Δ Return:  {(best_oos['ann_return'] - b['ann_return'])*100:+.1f}pp")
