#!/usr/bin/env python3
"""
Phase 4 — 渐变式多信号融合实验

核心假设:
  1. price_position 作为调仓日暴露修饰器，可在零TC下改善风险调整后收益
  2. DT Alpha 截面信号作为因子权重偏移，可叠加提高选股效率
  3. 两信号联合使用可进一步提升表现

基线: Phase 3 quintile_direct (prem_quintile 1→5, 线性暴露 20%→100%, 10天调仓)
"""

from __future__ import annotations
import logging, warnings, time, json, os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("phase4")

# ── 路径 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FACTOR_PANEL = PROJECT_ROOT / "data_cache/temp/research/phase1_e1/factor_panel.parquet"
REGIME_CSV = PROJECT_ROOT / "data_cache/temp/research/phase0_q3/csi300_with_transitions.csv"
SENTIMENT_CSV = PROJECT_ROOT / "data_cache/temp/research/s1_final_results.csv"
DRAGON_TIGER_DIR = PROJECT_ROOT / "data_cache/market_data/daily/dragon_tiger"
OUTPUT_DIR = PROJECT_ROOT / "data_cache/temp/research/phase4_fusion"
os.makedirs(OUTPUT_DIR, exist_ok=True)

INITIAL_CAPITAL = 1_000_000
TOP_K_PCT = 0.20
TRANSACTION_COST = 0.002  # 双边0.2%

# ── 因子权重 ──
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

# ── Price Position 修饰器 ──
def pp_step_rebalance(price_pos: float) -> float:
    """调仓日静态阈值修饰器 (零额外TC)."""
    if price_pos < 0.15:
        return 0.40
    elif price_pos < 0.25:
        return 0.60
    elif price_pos < 0.40:
        return 0.80
    elif price_pos > 0.85:
        return 1.15
    return 1.00

def pp_linear_rebalance(price_pos: float) -> float:
    """调仓日线性修饰器 (零额外TC). 0→0.5, 0.4→1.0, 0.85→1.15."""
    if price_pos < 0.4:
        return 0.5 + 0.5 * (price_pos / 0.4)
    elif price_pos < 0.85:
        return 1.0
    else:
        return 1.0 + 0.15 * ((price_pos - 0.85) / 0.15)

def pp_daily_override(price_pos: float) -> float | None:
    """日频盘中修饰器 (有额外TC). 仅极端信号触发."""
    if price_pos < 0.10:
        return 0.20
    elif price_pos < 0.15:
        return 0.40
    elif price_pos > 0.90:
        return 1.20
    elif price_pos > 0.85:
        return 1.10
    return None

# ── 得分计算 ──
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

# ── 指标计算 ──
def compute_metrics(df):
    if len(df) < 20:
        return None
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
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0
    total_ret = float(cum[-1] - 1.0)
    win_rate = float((returns > 0).mean())
    return {
        'total_return': total_ret, 'ann_return': ann_ret,
        'ann_vol': ann_vol, 'sharpe': sharpe, 'max_dd': max_dd,
        'calmar': calmar, 'win_rate': win_rate, 'n_days': len(df),
    }

# ── 数据加载 ──
def load_data():
    log.info("加载数据...")
    fp = pd.read_parquet(FACTOR_PANEL)
    fp['date_str'] = fp['trade_date'].dt.strftime('%Y-%m-%d')

    reg = pd.read_csv(REGIME_CSV)
    reg = reg[reg['regime'].notna() & (reg['regime'] != '')].copy()
    reg['date_str'] = reg['date'].astype(str)

    sent = pd.read_csv(SENTIMENT_CSV)
    sent['date'] = pd.to_datetime(sent['date'])
    sent['date_str'] = sent['date'].dt.strftime('%Y-%m-%d')
    sent = sent[['date_str', 'regime', 'premium', 'prem_quintile']].copy()
    sent.columns = ['date_str', 'sent_regime', 'premium', 'prem_quintile']

    bt_start = fp['trade_date'].min()
    bt_end = fp['trade_date'].max()
    full_cal = pd.DataFrame({
        'date_str': [d.strftime('%Y-%m-%d') for d in pd.date_range(bt_start, bt_end, freq='B')]
    })
    sent_ff = full_cal.merge(sent, on='date_str', how='left')
    sent_ff['sent_regime'] = sent_ff['sent_regime'].ffill()
    sent_ff['prem_quintile'] = sent_ff['prem_quintile'].ffill()
    sent_ff['premium'] = sent_ff['premium'].ffill()
    sent_ff = sent_ff.dropna(subset=['sent_regime'])

    fp = fp.merge(reg[['date_str', 'regime', 'ret_20d', 'price_position']], on='date_str', how='left')
    fp = fp.merge(sent_ff[['date_str', 'sent_regime', 'prem_quintile', 'premium']], on='date_str', how='left')
    fp = fp.dropna(subset=['regime', 'sent_regime'])

    factor_cols = [c for c in fp.columns if c not in (
        'instrument', 'trade_date', 'close', 'date_str', 'regime', 'ret_20d',
        'price_position', 'sent_regime', 'prem_quintile', 'premium')]
    available = set(factor_cols) & ALL_FACTORS
    log.info(f"  因子: {len(available)}/{len(ALL_FACTORS)}")

    close_lookup = {(r['instrument'], r['date_str']): float(r['close'])
                    for _, r in fp.iterrows()}
    date_groups = dict(tuple(fp.groupby('date_str')))
    regime_lookup = dict(zip(fp['date_str'], fp['regime']))
    pp_lookup = dict(zip(fp['date_str'], fp['price_position']))
    sent_quintile_lookup = dict(zip(fp['date_str'], fp['prem_quintile']))

    dates_sorted = sorted(fp['date_str'].unique())
    log.info(f"  日期: {dates_sorted[0]} → {dates_sorted[-1]} ({len(dates_sorted)}天)")

    return (factor_cols, dates_sorted, close_lookup, date_groups,
            regime_lookup, pp_lookup, sent_quintile_lookup)

def load_dt_alpha():
    """加载DT Alpha截面信号."""
    log.info("加载DT Alpha数据...")
    dt = None
    try:
        import duckdb
        con = duckdb.connect()
        dt = con.sql(f"""
            SELECT date, symbol, SUM(net_amount) as total_net_amount
            FROM read_parquet('{DRAGON_TIGER_DIR}/**/*.parquet', hive_partitioning=true)
            GROUP BY date, symbol
        """).fetchdf()
    except Exception:
        pass
    
    if dt is None or dt.empty:
        log.warning("DT数据加载失败, 跳过DT Alpha实验")
        return {}
    
    log.info(f"  DT: {dt['date'].nunique()}天, {dt['symbol'].nunique()}标的")
    dt['dt_rank'] = dt.groupby('date')['total_net_amount'].rank(pct=True)
    dt_lookup = {}
    for _, r in dt.iterrows():
        dt_lookup[(str(r['date'])[:10], str(r['symbol']).strip())] = float(r['dt_rank'])
    log.info(f"  DT lookup: {len(dt_lookup)}键")
    return dt_lookup

# ── 回测 ──
QUINTILE_EXP = {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 1.0}

def run_backtest_standard(
    dates, *, freq=10,
    pp_fn=None,          # 调仓日price_position函数 (None=不用)
    pp_daily=False,      # 日频price_position检查
    dt_lookup=None, dt_boost=0.5,  # DT Alpha
):
    """回测: quintile_base + 可选信号."""
    # 全局数据
    close_lk = g_close_lookup
    date_grps = g_date_groups
    reg_lk = g_regime_lookup
    pp_lk = g_pp_lookup
    sq_lk = g_sent_quintile_lookup
    fcols = g_factor_cols

    pv = float(INITIAL_CAPITAL)
    holdings = {}
    records = []
    cur_exp = 0.0

    for i, date in enumerate(dates):
        regime = reg_lk.get(date, 'QUIET')
        prem_q = sq_lk.get(date, 3)
        price_pos = pp_lk.get(date, 0.5)
        is_rebalance = (i % freq == 0)

        # 目标暴露: quintile base
        target = QUINTILE_EXP.get(prem_q, 0.5)

        # PP修饰 (调仓日)
        if pp_fn and is_rebalance:
            target *= pp_fn(price_pos)

        # PP日频
        if pp_daily:
            daily_pp = pp_daily_override(price_pos)
            if daily_pp is not None and daily_pp != target:
                delta = abs(daily_pp - target)
                pv -= pv * delta * TRANSACTION_COST
                target = daily_pp

        target = max(0.0, min(1.0, target))

        # 每日PnL
        dr = 0.0
        if holdings:
            rets = []
            dropped = []
            for inst, pc in holdings.items():
                tc = close_lk.get((inst, date))
                if tc and tc > 0 and pc > 0:
                    rets.append(tc / pc - 1.0)
                    holdings[inst] = tc
                else:
                    dropped.append(inst)
            for inst in dropped:
                del holdings[inst]
            if rets:
                dr = float(np.mean(rets)) * cur_exp
        pv *= 1.0 + dr

        # 调仓
        dd = date_grps.get(date)
        if is_rebalance:
            if target <= 0 or dd is None or len(dd) < 50:
                holdings.clear()
                cur_exp = 0.0
            else:
                dd = dd.copy()
                scores = compute_regime_score(dd, regime, fcols)

                # DT Alpha 叠加
                if dt_lookup and len(dt_lookup) > 0:
                    adj = []
                    for _, r in dd.iterrows():
                        k = (date, r['instrument'])
                        drk = dt_lookup.get(k)
                        adj.append(dt_boost * (drk - 0.5) * 2.0 if drk is not None else 0.0)
                    scores = scores + np.array(adj)

                dd['score'] = scores
                valid = dd.dropna(subset=['score'])
                if len(valid) < 30:
                    holdings.clear()
                    cur_exp = 0.0
                else:
                    valid = valid.sort_values('score', ascending=False)
                    n_sel = max(1, int(len(valid) * TOP_K_PCT))
                    sel = valid.head(n_sel)
                    nh = {}
                    for _, r in sel.iterrows():
                        c = float(r['close'])
                        if c > 0:
                            nh[r['instrument']] = c
                    if not nh:
                        holdings.clear()
                        cur_exp = 0.0
                    else:
                        pv -= pv * target * TRANSACTION_COST * 2.0
                        holdings = nh
                        cur_exp = target

        records.append({
            'date': date, 'portfolio_value': round(pv, 2),
            'target_exposure': round(cur_exp, 3),
            'n_held': len(holdings), 'price_position': round(price_pos, 3),
        })

    return pd.DataFrame(records)

# ── 全局状态 (populated in main) ──
g_close_lookup = {}
g_date_groups = {}
g_regime_lookup = {}
g_pp_lookup = {}
g_sent_quintile_lookup = {}
g_factor_cols = []

# ── 主流程 ──
def main():
    global g_close_lookup, g_date_groups, g_regime_lookup
    global g_pp_lookup, g_sent_quintile_lookup, g_factor_cols

    t0 = time.time()

    # 加载数据
    (g_factor_cols, dates_sorted, g_close_lookup, g_date_groups,
     g_regime_lookup, g_pp_lookup, g_sent_quintile_lookup) = load_data()
    dt_lookup = load_dt_alpha()

    is_dates = [d for d in dates_sorted if d < '2025-07-01']
    oos_dates = [d for d in dates_sorted if d >= '2025-07-01']
    log.info(f"IS: {len(is_dates)}天, OOS: {len(oos_dates)}天")

    # ── 实验定义 ──
    experiments = [
        # (name, desc, base_kwargs, pp_fn, pp_daily, dt_kwargs)
        # Baseline
        ("A_baseline",          "Baseline: quintile_direct (Phase 3)",  {}, None, False, {}),
        # PP rebalance (零TC)
        ("B1_pp_step",          "PP step rebalance (零TC)",            {}, pp_step_rebalance, False, {}),
        ("B2_pp_linear",        "PP linear rebalance (零TC)",          {}, pp_linear_rebalance, False, {}),
        # PP daily (有TC)
        ("C1_pp_daily",         "PP daily mid-cycle (有TC)",           {}, None, True, {}),
        # DT Alpha (零TC)
        ("D1_dt_03",            "DT Alpha boost=0.3 (零TC)",           {}, None, False, {'dt_boost': 0.3}),
        ("D2_dt_05",            "DT Alpha boost=0.5 (零TC)",           {}, None, False, {'dt_boost': 0.5}),
        ("D3_dt_08",            "DT Alpha boost=0.8 (零TC)",           {}, None, False, {'dt_boost': 0.8}),
        # PP + DT combined
        ("E1_pp_step_dt_05",    "PP step + DT 0.5 (零TC)",             {}, pp_step_rebalance, False, {'dt_boost': 0.5}),
        ("E2_pp_linear_dt_05",  "PP linear + DT 0.5 (零TC)",           {}, pp_linear_rebalance, False, {'dt_boost': 0.5}),
        ("F1_pp_daily_dt_05",   "PP daily + DT 0.5 (有TC)",           {}, None, True, {'dt_boost': 0.5}),
    ]

    log.info("[3/5] 运行实验...")
    all_results = []
    for name, desc, base_kw, pp_fn, pp_daily, dt_kw in experiments:
        # Build kwargs
        kwargs = dict(base_kw)
        if pp_fn:
            kwargs['pp_fn'] = pp_fn
        kwargs['pp_daily'] = pp_daily
        if dt_kw:
            kwargs['dt_lookup'] = dt_lookup
            kwargs.update(dt_kw)

        for pname, pdates in [('IS', is_dates), ('OOS', oos_dates), ('FULL', dates_sorted)]:
            df = run_backtest_standard(pdates, **kwargs)
            m = compute_metrics(df)
            if m:
                all_results.append({'name': name, 'desc': desc, 'period': pname, **m})

        oos_row = [r for r in all_results if r['name'] == name and r['period'] == 'OOS']
        if oos_row:
            r = oos_row[0]
            log.info(f"  {name:25s} OOS | Sharpe={r['sharpe']:.4f} | Ret={r['ann_return']*100:.1f}% | DD={r['max_dd']:.2%}")

    # ── 结果汇总 ──
    elapsed = time.time() - t0
    log.info(f"[4/5] 完成, 耗时{elapsed:.1f}s")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f"{OUTPUT_DIR}/all_results.csv", index=False)

    # 格式化输出
    print("\n" + "=" * 90)
    print("PHASE 4 — 渐变式多信号融合实验")
    print("=" * 90)

    # Build summary from unique experiment names
    seen = set()
    summary = []
    for r in all_results:
        if r['name'] not in seen:
            seen.add(r['name'])
            oos = [x for x in all_results if x['name'] == r['name'] and x['period'] == 'OOS']
            is_ = [x for x in all_results if x['name'] == r['name'] and x['period'] == 'IS']
            summary.append({
                'name': r['name'], 'desc': r['desc'],
                'IS_Sharpe': is_[0]['sharpe'] if is_ else None,
                'OOS_Sharpe': oos[0]['sharpe'] if oos else None,
                'OOS_AnnRet': oos[0]['ann_return'] if oos else None,
                'OOS_MaxDD': oos[0]['max_dd'] if oos else None,
            })

    baseline = next((s for s in summary if s['name'] == 'A_baseline'), None)
    baseline_sharpe = baseline['OOS_Sharpe'] if baseline else None

    print(f"\n{'#':2s} {'实验':25s} {'IS Sharpe':>10} {'OOS Sharpe':>10} {'OOS Ret%':>9} {'OOS DD%':>8} {'Δ Sharpe':>9}")
    print("-" * 75)
    for i, s in enumerate(summary):
        is_s = f"{s['IS_Sharpe']:.3f}" if s['IS_Sharpe'] else "N/A"
        oos_s = f"{s['OOS_Sharpe']:.3f}" if s['OOS_Sharpe'] else "N/A"
        oos_r = f"{s['OOS_AnnRet']*100:.1f}" if s['OOS_AnnRet'] else "N/A"
        oos_d = f"{s['OOS_MaxDD']*100:.1f}" if s['OOS_MaxDD'] else "N/A"
        delta = s['OOS_Sharpe'] - baseline_sharpe if (s['OOS_Sharpe'] and baseline_sharpe is not None) else None
        d_str = f"{delta:+.3f}" if delta is not None else "N/A"
        print(f"{i+1:2d} {s['name']:25s} {is_s:>10} {oos_s:>10} {oos_r:>8}% {oos_d:>8}% {d_str:>9}")

    print("\n" + "=" * 90)
    if baseline_sharpe:
        print(f"Baseline OOS Sharpe: {baseline_sharpe:.4f}")

    candidates = [s for s in summary if s['OOS_Sharpe'] is not None]
    if candidates:
        best = max(candidates, key=lambda x: x['OOS_Sharpe'] if x['OOS_Sharpe'] else -999)
        print(f"Best OOS: {best['name']} (Sharpe: {best['OOS_Sharpe']:.4f})")
        if baseline_sharpe:
            print(f"Improvement: {best['OOS_Sharpe'] - baseline_sharpe:+.4f}")

    # 保存JSON
    result_json = {
        'experiment': 'phase4_predictive_fusion',
        'timestamp': datetime.now().isoformat(),
        'elapsed_seconds': round(elapsed, 1),
        'baseline': 'A_baseline',
        'baseline_sharpe': baseline_sharpe,
        'results': summary,
    }
    with open(f"{OUTPUT_DIR}/result.json", 'w') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    log.info(f"结果保存到 {OUTPUT_DIR}")
    return 0

if __name__ == '__main__':
    import sys
    sys.exit(main())
