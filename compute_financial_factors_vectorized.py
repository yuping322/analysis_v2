"""向量化批量算财务因子 — 全量加载财务数据到内存，一次算所有股票

策略:
1. SessionDataSource 预加载所有财务数据到内存
2. 遍历每只股票，从缓存取 data，向量化算 TTM/growth/ratio
3. 单进程串行（免去 Python 多线程开销），每只 <0.01s
4. 与已有 parquet merge

用法:
    python compute_financial_factors_vectorized.py --date 2026-04-29
    python compute_financial_factors_vectorized.py --date 2026-04-29 --all-dates
"""
import os, sys, time, warnings, logging, argparse
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')
os.environ['TQDM_DISABLE'] = '1'

PROJ_ROOT = Path(__file__).resolve().parent
FACTOR_CACHE_DIR = PROJ_ROOT / 'data_cache' / 'factors'
SYMBOL_FILE = PROJ_ROOT / 'analysis_v2' / 'core' / 'all_symbols.txt'

from analysis_v2.core.utils import safe_divide, calc_ttm


def _ttm(series):
    return calc_ttm(series)


def _get_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return df[c].astype(float)
    return None


def _get_revenue(income):
    return _get_col(income, ["operating_revenue", "total_revenue", "营业收入", "营业总收入"])


def _get_total_shares(income, balance):
    col = _get_col(income, ["total_shares", "总股本", "期末总股本"])
    if col is not None and col.notna().any():
        return col
    if balance is not None and not balance.empty:
        col = _get_col(balance, ["total_shares", "总股本", "期末总股本"])
        if col is not None and col.notna().any():
            return col
    return None


def compute_all_financial_factors_for_stock(sym, session):
    """Compute all financial TTM/growth/ratio factors for one stock.
    Returns dict {factor_name: latest_value}.
    """
    result = {}

    inc_df = session.get_financial(sym, 'income', 'quarterly')
    bal_df = session.get_financial(sym, 'balance', 'quarterly')
    cf_df = session.get_financial(sym, 'cashflow', 'quarterly')
    ind_df = session.get_finance_indicators(sym)

    if inc_df is None or inc_df.empty:
        return result

    # ── Income statement columns ──
    rev = _get_revenue(inc_df)
    op_rev = _get_col(inc_df, ["operating_revenue", "营业收入"])
    total_rev = _get_col(inc_df, ["total_revenue", "营业总收入"])
    op_cost = _get_col(inc_df, ["operating_cost", "营业成本"])
    net_profit = _get_col(inc_df, ["net_profit", "净利润"])
    total_profit = _get_col(inc_df, ["total_profit", "利润总额"])
    op_profit = _get_col(inc_df, ["operating_profit", "营业利润"])
    np_parent = _get_col(inc_df, ["net_profit_parent", "归属于母公司股东的净利润", "归母净利润"])
    sale_exp = _get_col(inc_df, ["sale_expense", "销售费用"])
    admin_exp = _get_col(inc_df, ["admin_expense", "管理费用"])
    fin_exp = _get_col(inc_df, ["financial_expense", "财务费用"])
    adj_np = _get_col(inc_df, ["adjusted_net_profit", "扣除非经常性损益后的净利润"])
    eps_raw = _get_col(inc_df, ["eps", "每股收益", "basic_eps"])
    asset_imp = _get_col(inc_df, ["asset_impairment_loss", "资产减值损失"])
    invest_inc = _get_col(inc_df, ["invest_income", "投资收益"])
    fair_val = _get_col(inc_df, ["fair_value_change_income", "公允价值变动收益"])
    operate_ni = _get_col(inc_df, ["operate_net_income", "经营活动净收益"])
    total_cost = _get_col(inc_df, ["operating_total_cost", "营业总成本"])
    non_op_inc = _get_col(inc_df, ["non_operating_income", "营业外收入"])
    non_op_exp = _get_col(inc_df, ["non_operating_expense", "营业外支出"])

    total_shares = _get_total_shares(inc_df, bal_df)

    # ── Balance sheet columns ──
    bal_ok = bal_df is not None and not bal_df.empty
    total_assets = _get_col(bal_df, ["total_assets", "资产总计"]) if bal_ok else None
    total_liab = _get_col(bal_df, ["total_liabilities", "负债合计"]) if bal_ok else None
    total_equity = _get_col(bal_df, ["total_equity", "股东权益合计", "净资产"]) if bal_ok else None
    cur_assets = _get_col(bal_df, ["current_assets", "流动资产合计"]) if bal_ok else None
    cur_liab = _get_col(bal_df, ["current_liabilities", "流动负债合计"]) if bal_ok else None
    inventory = _get_col(bal_df, ["inventory", "存货"]) if bal_ok else None
    acct_recv = _get_col(bal_df, ["accounts_receivable", "应收账款"]) if bal_ok else None
    acct_pay = _get_col(bal_df, ["accounts_payable", "应付账款"]) if bal_ok else None
    cash_eq = _get_col(bal_df, ["cash_equivalents", "货币资金"]) if bal_ok else None
    lt_debt = _get_col(bal_df, ["long_term_debt", "长期借款"]) if bal_ok else None

    # ── Cashflow columns ──
    cf_ok = cf_df is not None and not cf_df.empty
    ocf = _get_col(cf_df, ["operating_cf", "经营活动产生的现金流量净额"]) if cf_ok else None
    icf = _get_col(cf_df, ["investing_cf", "投资活动产生的现金流量净额"]) if cf_ok else None
    fcf = _get_col(cf_df, ["financing_cf", "筹资活动产生的现金流量净额"]) if cf_ok else None
    goods_cash = _get_col(cf_df, ["goods_service_cash", "销售商品提供劳务收到的现金"]) if cf_ok else None

    def _last(series):
        if series is None or series.empty:
            return np.nan
        val = series.dropna()
        return float(val.iloc[-1]) if len(val) > 0 else np.nan

    def _ttm_last(series):
        if series is None or series.empty:
            return np.nan
        ttm_val = _ttm(series)
        val = ttm_val.dropna()
        return float(val.iloc[-1]) if len(val) > 0 else np.nan

    def _growth_last(series, min_prev_ttm=0.0):
        """TTM 同比增长率。prev_TTM <= min_prev_ttm 时返回 NaN（亏损标跳过）"""
        if series is None or series.empty:
            return np.nan
        is_q1 = series.index.month == 3
        discrete = series.diff()
        discrete[is_q1] = series[is_q1]
        ttm_val = discrete.rolling(4, min_periods=4).sum()
        prev = ttm_val.shift(4)

        latest_idx = ttm_val.dropna().index[-1] if ttm_val.notna().any() else None
        if latest_idx is None:
            return np.nan
        if pd.notna(prev.loc[latest_idx]) and prev.loc[latest_idx] <= min_prev_ttm:
            return np.nan
        growth = safe_divide(ttm_val - prev, prev.abs())
        val = growth.dropna()
        return float(val.iloc[-1]) if len(val) > 0 else np.nan

    def _ratio_last(a, b):
        if a is None or b is None or a.empty or b.empty:
            return np.nan
        ttm_a = _ttm(a)
        ttm_b = _ttm(b)
        idx = ttm_a.index.intersection(ttm_b.index)
        if len(idx) == 0:
            return np.nan
        ratio = safe_divide(ttm_a.loc[idx], ttm_b.loc[idx])
        val = ratio.dropna()
        return float(val.iloc[-1]) if len(val) > 0 else np.nan

    # ── TTM factors ──
    if op_rev is not None:
        result['operating_revenue_ttm'] = _ttm_last(op_rev)
    if total_rev is not None:
        result['total_operating_revenue_ttm'] = _ttm_last(total_rev)
    if net_profit is not None:
        result['net_profit_ttm'] = _ttm_last(net_profit)
    if op_cost is not None:
        result['operating_cost_ttm'] = _ttm_last(op_cost)
    if op_profit is not None:
        result['operating_profit_ttm'] = _ttm_last(op_profit)
    if total_profit is not None:
        result['total_profit_ttm'] = _ttm_last(total_profit)
    if np_parent is not None:
        result['np_parent_company_owners_ttm'] = _ttm_last(np_parent)
    if sale_exp is not None:
        result['sale_expense_ttm'] = _ttm_last(sale_exp)
    if admin_exp is not None:
        result['administration_expense_ttm'] = _ttm_last(admin_exp)
    if fin_exp is not None:
        result['financial_expense_ttm'] = _ttm_last(fin_exp)

    # gross_profit_ttm = (revenue - cost).ttm
    if op_rev is not None and op_cost is not None:
        gp = op_rev - op_cost
        result['gross_profit_ttm'] = _ttm_last(gp)

    # eps_ttm = np_parent_ttm / total_shares
    if np_parent is not None and total_shares is not None:
        np_ttm = _ttm(np_parent)
        idx = np_ttm.index.intersection(total_shares.index)
        if len(idx) > 0:
            eps_val = safe_divide(np_ttm.loc[idx], total_shares.loc[idx])
            result['eps_ttm'] = _last(eps_val)

    # ── Growth rates (TTM-based, only for profitable periods) ──
    if op_rev is not None:
        result['operating_revenue_growth_rate'] = _growth_last(op_rev)
        result['revenue_growth'] = _growth_last(op_rev)
    if np_parent is not None:
        result['net_profit_growth_rate'] = _growth_last(np_parent)
        result['np_parent_growth'] = _growth_last(np_parent)
    if total_profit is not None:
        result['total_profit_growth_rate'] = _growth_last(total_profit)
    if op_profit is not None:
        result['operating_profit_growth_rate'] = _growth_last(op_profit)

    # ── Cashflow TTM + growth ──
    if ocf is not None:
        result['net_operate_cash_flow_ttm'] = _ttm_last(ocf)
        result['net_operate_cashflow_growth_rate'] = _growth_last(ocf)
    if icf is not None:
        result['net_invest_cash_flow_ttm'] = _ttm_last(icf)
    if fcf is not None:
        result['net_finance_cash_flow_ttm'] = _ttm_last(fcf)
        result['financing_cash_growth_rate'] = _growth_last(fcf)
    if goods_cash is not None:
        result['goods_sale_and_service_render_cash_ttm'] = _ttm_last(goods_cash)
        if rev is not None:
            result['goods_service_cash_to_operating_revenue_ttm'] = _ratio_last(goods_cash, rev)
            result['cash_rate_of_sales'] = _ratio_last(goods_cash, rev)

    # ── Ratios ──
    if rev is not None and net_profit is not None:
        result['profit_margin_ttm'] = _ratio_last(net_profit, rev)
    if rev is not None and op_cost is not None:
        result['gross_income_ratio'] = _ratio_last(rev - op_cost, rev) * 100
        result['operating_cost_to_operating_revenue_ratio'] = _ratio_last(op_cost, rev)

    # ── Balance sheet ratios ──
    if total_equity is not None and total_assets is not None:
        result['equity_to_asset_ratio'] = _ratio_last(total_equity, total_assets)
    if total_liab is not None and total_assets is not None:
        result['debt_to_asset_ratio'] = _ratio_last(total_liab, total_assets)
    if total_liab is not None and total_equity is not None:
        result['debt_to_equity_ratio'] = _ratio_last(total_liab, total_equity)
    if cur_assets is not None and cur_liab is not None:
        result['current_ratio'] = _ratio_last(cur_assets, cur_liab)

    # ── Per share items ──
    if total_shares is not None:
        if np_parent is not None:
            result['operating_profit_per_share_ttm'] = _ratio_last(np_parent, total_shares)
        if ocf is not None:
            result['net_operate_cash_flow_per_share'] = _ratio_last(ocf, total_shares)

    # ── Other TTM ──
    if adj_np is not None:
        result['adjusted_profit_ttm'] = _ttm_last(adj_np)
    if asset_imp is not None:
        result['asset_impairment_loss_ttm'] = _ttm_last(asset_imp)
    if invest_inc is not None:
        result['invest_income_ttm'] = _ttm_last(invest_inc)
    if fair_val is not None:
        result['value_change_profit_ttm'] = _ttm_last(fair_val)
    if operate_ni is not None:
        result['OperateNetIncome'] = _ttm_last(operate_ni)

    return result


def run_single_date(date, session, symbols):
    """Compute all financial factors for all symbols and merge into parquet."""
    t0 = time.time()

    rows = []
    n_computed = 0
    for sym in symbols:
        try:
            fdict = compute_all_financial_factors_for_stock(sym, session)
            if fdict:
                fdict['symbol'] = sym
                fdict['date'] = date
                rows.append(fdict)
                n_computed += 1
        except Exception:
            pass

    elapsed = time.time() - t0
    print(f'  Computed {n_computed}/{len(symbols)} symbols in {elapsed:.0f}s', flush=True)

    if not rows:
        return

    new_df = pd.DataFrame(rows)
    fn = len([c for c in new_df.columns if c not in ('date', 'symbol')])
    fn_vals = sum(new_df[c].notna().sum() for c in new_df.columns if c not in ('date', 'symbol'))

    # Load existing and merge
    fp = FACTOR_CACHE_DIR / date[:4] / date / 'factors.parquet'
    if fp.exists():
        existing = pd.read_parquet(fp)
        new_cols = [c for c in new_df.columns if c not in existing.columns]
        if new_cols:
            existing = existing.merge(new_df[['date', 'symbol'] + new_cols],
                                      on=['date', 'symbol'], how='left')
        else:
            for c in new_df.columns:
                if c not in ('date', 'symbol') and c in existing.columns:
                    existing[c] = new_df.set_index('symbol')[c].reindex(existing['symbol']).values
    else:
        existing = new_df

    out_dir = FACTOR_CACHE_DIR / date[:4] / date
    out_dir.mkdir(parents=True, exist_ok=True)
    existing.to_parquet(str(out_dir / 'factors.parquet'), index=False)
    print(f'  Saved: {len(existing)} rows, {fn} new factors, {fn_vals} values', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--date', type=str, help='Single date')
    p.add_argument('--all-dates', action='store_true', help='Process all dates in factor cache')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext

    base_ds = init_data_source()
    with open(SYMBOL_FILE) as f:
        symbols = [line.strip() for line in f if line.strip()]
    print(f'Symbols: {len(symbols)}')

    print(f'Preloading SessionDataSource...')
    t0 = time.time()
    session = SessionDataSource(base_ds, symbols, end_date='2026-05-09')
    DataSourceContext.set_data_source(session)
    print(f'  Income: {len(session._financial_income)}, '
          f'Balance: {len(session._financial_balance)}, '
          f'Cashflow: {len(session._financial_cashflow)} '
          f'({time.time()-t0:.0f}s)')

    # Determine dates
    if args.date:
        dates = [args.date]
    else:
        dates = []
        for y_dir in sorted(FACTOR_CACHE_DIR.iterdir()):
            if y_dir.is_dir() and y_dir.name.startswith('202'):
                for d_dir in sorted(y_dir.iterdir()):
                    if (d_dir / 'factors.parquet').exists():
                        dates.append(d_dir.name)
        # Only do dates from 2026 onwards (new factor system)
        dates = [d for d in dates if d >= '2026-04-01']

    print(f'Dates: {len(dates)}')

    if args.dry_run:
        print('DRY RUN - no changes')
        return

    for idx, date in enumerate(dates):
        print(f'[{idx+1}/{len(dates)}] {date}', flush=True)
        try:
            run_single_date(date, session, symbols)
        except Exception as e:
            print(f'  FAILED: {e}')
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    main()
