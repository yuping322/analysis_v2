"""
Phase 2 Frequency & Regime Experiment — 修正版后验
基于 phase2_backtest.py 已验证的回测引擎（价格标记到市场 + 复合收益）
"""

import pandas as pd
import numpy as np
import warnings, os, time
warnings.filterwarnings("ignore")

# === Config ===
FACTOR_PANEL = "data_cache/temp/research/phase1_e1/factor_panel.parquet"
REGIME_CSV = "data_cache/temp/research/phase0_q3/csi300_with_transitions.csv"
OUTPUT_DIR = "data_cache/temp/research/phase2_exp"
INITIAL_CAPITAL = 1_000_000
TOP_K_PCT = 0.20
TRANSACTION_COST = 0.002
FREQUENCIES = [3, 5, 7, 10, 20]

# === 1. Load data ===
print("[1/4] Loading data...")
fp = pd.read_parquet(FACTOR_PANEL)
fp['date_str'] = fp['trade_date'].dt.strftime('%Y-%m-%d')
reg = pd.read_csv(REGIME_CSV)
reg = reg[reg['regime'].notna() & (reg['regime'] != '')].copy()
reg['date_str'] = reg['date'].astype(str)

fp = fp.merge(reg[['date_str', 'regime', 'ret_20d']], on='date_str', how='left')
fp = fp.dropna(subset=['regime'])
print(f"  Loaded {len(fp)} rows, {fp['date_str'].nunique()} dates")

factor_cols = [c for c in fp.columns
               if c not in ('instrument', 'trade_date', 'close', 'date_str', 'regime', 'ret_20d')]
print(f"  Using {len(factor_cols)} factors: {factor_cols}")

dates_sorted = sorted(fp['date_str'].unique())
print(f"  Date range: {dates_sorted[0]} -> {dates_sorted[-1]} ({len(dates_sorted)} days)")

is_dates = [d for d in dates_sorted if d < '2025-07-01']
oos_dates = [d for d in dates_sorted if d >= '2025-07-01']
print(f"  IS: {len(is_dates)} days ({is_dates[0]} -> {is_dates[-1]})")
print(f"  OOS: {len(oos_dates)} days ({oos_dates[0]} -> {oos_dates[-1]})")

# === 2. Build lookup structures ===
close_lookup = {}
for _, row in fp.iterrows():
    close_lookup[(row['instrument'], row['date_str'])] = float(row['close'])

date_groups = dict(tuple(fp.groupby('date_str')))
regime_lookup = dict(zip(reg['date_str'], reg['regime']))
ret20d_lookup = dict(zip(reg['date_str'], reg.get('ret_20d', 0.0)))


def compute_composite_score(day_data, factor_cols):
    """Cross-sectional rank -> z-score -> equal-weight sum."""
    scores = np.zeros(len(day_data), dtype=float)
    has_any = np.zeros(len(day_data), dtype=bool)
    for fc in factor_cols:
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
        scores[valid] += z
        has_any[valid] = True
    scores[~has_any] = np.nan
    return scores


def run_backtest(dates, freq=3, use_risk_control=True):
    """Backtest with price-based mark-to-market and compound returns."""
    portfolio_value = float(INITIAL_CAPITAL)
    holdings = {}
    daily_records = []
    total_tc = 0.0
    n_trades = 0

    for i, date in enumerate(dates):
        regime = regime_lookup.get(date, 'QUIET')
        ret_20d = ret20d_lookup.get(date, 0.0)
        target_exposure = 1.0
        if use_risk_control:
            if regime == 'TRENDING_DOWN':
                target_exposure = 0.0
            elif regime == 'HIGH_VOL':
                target_exposure = 0.5
            if ret_20d < -0.03:
                target_exposure = 0.0
        is_rebalance = (i % freq == 0)

        # Step 1: Daily PnL (mark to market)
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
                daily_return = float(np.mean(stock_returns))

        portfolio_value *= 1.0 + daily_return

        # Step 2: Rebalance
        day_data = date_groups.get(date)

        if is_rebalance:
            if target_exposure <= 0.0:
                holdings.clear()
            elif day_data is None or len(day_data) < 50:
                holdings.clear()
            else:
                day_data = day_data.copy()
                scores = compute_composite_score(day_data, factor_cols)
                day_data['score'] = scores
                valid_d = day_data.dropna(subset=['score'])

                if len(valid_d) < 30:
                    holdings.clear()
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
                    else:
                        tc = portfolio_value * target_exposure * TRANSACTION_COST * 2.0
                        total_tc += tc
                        n_trades += 1
                        portfolio_value -= tc
                        holdings = new_holdings

        daily_records.append({
            'date': date,
            'regime': regime,
            'portfolio_value': round(portfolio_value, 2),
            'daily_return': round(daily_return, 6),
            'n_held': len(holdings),
            'is_rebalance': is_rebalance,
            'target_exposure': target_exposure,
        })

    return pd.DataFrame(daily_records)


def compute_metrics(df):
    """Annualized Sharpe, return, max DD from daily records."""
    equity = df['portfolio_value'].values
    returns = np.diff(equity) / equity[:-1]
    if len(returns) < 20:
        return None
    ann_ret = float(np.mean(returns) * 252)
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    max_dd = float(np.min(dd))
    total_ret = float(cum[-1] - 1.0)
    win_rate = float((returns > 0).mean())
    return {
        'total_return': total_ret,
        'ann_return': ann_ret,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'win_rate': win_rate,
        'n_days': len(df),
    }


# === 4. Run experiments ===
print("\n[3/4] Running backtest experiments (corrected engine)...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
t0 = time.time()
results_all = []

for freq in FREQUENCIES:
    for use_rc in [False, True]:
        scenario = 'unconditional' if not use_rc else 'state_risk'

        # IS
        is_dates_only = [d for d in dates_sorted if d < '2025-07-01']
        result_df = run_backtest(is_dates_only, freq=freq, use_risk_control=use_rc)
        if result_df is not None and len(result_df) > 20:
            m = compute_metrics(result_df)
            if m:
                results_all.append({'freq': f'{freq}d', 'scenario': f'{scenario}_IS', **m})
                print(f"  {freq:3d}d | {scenario:16s} IS  | Sharpe={m['sharpe']:.4f} | Ret={m['ann_return']*100:.1f}% | DD={m['max_dd']:.2%} | n={m['n_days']}")

        # OOS
        oos_dates_only = [d for d in dates_sorted if d >= '2025-07-01']
        result_oos_df = run_backtest(oos_dates_only, freq=freq, use_risk_control=use_rc)
        if result_oos_df is not None and len(result_oos_df) > 10:
            m = compute_metrics(result_oos_df)
            if m:
                results_all.append({'freq': f'{freq}d', 'scenario': f'{scenario}_OOS', **m})
                print(f"  {freq:3d}d | {scenario:16s} OOS | Sharpe={m['sharpe']:.4f} | Ret={m['ann_return']*100:.1f}% | DD={m['max_dd']:.2%} | n={m['n_days']}")

# Full period
print("\n  --- Full Period ---")
for freq in FREQUENCIES:
    for use_rc in [False, True]:
        scenario = 'unconditional' if not use_rc else 'state_risk'
        result_df = run_backtest(dates_sorted, freq=freq, use_risk_control=use_rc)
        if result_df is not None and len(result_df) > 20:
            m = compute_metrics(result_df)
            if m:
                results_all.append({'freq': f'{freq}d', 'scenario': f'{scenario}_FULL', **m})
                rebal_count = result_df['is_rebalance'].sum()
                print(f"  {freq:3d}d | {scenario:16s} FULL | Sharpe={m['sharpe']:.4f} | Ret={m['ann_return']*100:.1f}% | DD={m['max_dd']:.2%} | n={m['n_days']} | rebal={rebal_count}")

# === 5. Summary ===
print("\n[4/4] Summary...")
results_df = pd.DataFrame(results_all)
print("\n=== Results Summary ===")
pivot = results_df.pivot_table(
    index=['freq', 'scenario'],
    values=['sharpe', 'ann_return', 'max_dd', 'win_rate', 'n_days'],
    aggfunc='first')
print(pivot.round(4).to_string())

results_df.to_csv(f"{OUTPUT_DIR}/frequency_experiment.csv", index=False)
print(f"\nSaved to {OUTPUT_DIR}/frequency_experiment.csv")
print(f"Total time: {time.time()-t0:.1f}s")

best = results_df.loc[results_df['sharpe'].idxmax()]
print(f"\n=== Best Config ===")
print(f"  Freq: {best['freq']}")
print(f"  Scenario: {best['scenario']}")
print(f"  Sharpe: {best['sharpe']:.4f}")
print(f"  Ann Return: {best['ann_return']*100:.2f}%")
