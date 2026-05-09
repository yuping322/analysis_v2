"""
补齐财务/风险因子 — 走 FactorRegistry individual path 计算并合并到 parquet

流程:
  1. 加载指定日期的现有 parquet，检查哪些财务/风险因子是 NaN
  2. 用 SessionDataSource 预加载数据到内存
  3. 逐因子调 compute_batch() 计算（ThreadPool 并发）
  4. 展平结果并合并写入 parquet（non-force 模式）

用法:
  python3 analysis_factors/scripts/complete_financial_risk.py --date 2026-04-29
  python3 analysis_factors/scripts/complete_financial_risk.py --date 2026-04-29 --dry-run
  python3 analysis_factors/scripts/complete_financial_risk.py --all-april
  python3 analysis_factors/scripts/complete_financial_risk.py --date 2026-04-29 --workers 4
"""
import argparse
import logging
import os
import sys
import time
import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.basicConfig(level=logging.ERROR, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.ERROR)
os.environ['OPCODE_CONCURRENCY'] = '4'


def _ensure_factors_registered():
    import analysis_v2.factors  # noqa: F401
    import analysis_factors.new_factors.financial_ratios  # noqa: F401
    import analysis_factors.new_factors.financial_ratios_extra  # noqa: F401
    import analysis_factors.new_factors.risk_extra  # noqa: F401


# ─── 因子分类清单 ─────────────────────────────────────
# 按数据依赖分组，确保每组内因子共享数据源加载

GROUPS = {
    "cashflow": [
        "cash_earnings_to_price_ratio",
        "cash_rate_of_sales",
        "cashflow_per_share_ttm",
        "cfo_to_ev",
        "goods_sale_and_service_render_cash_ttm",
        "goods_service_cash_to_operating_revenue_ttm",
        "net_operate_cash_flow_to_asset",
        "net_operate_cash_flow_to_net_debt",
        "net_operate_cash_flow_to_total_current_liability",
        "net_operate_cash_flow_to_total_liability",
        "net_operate_cash_flow_ttm",
        "net_operating_cash_flow_coverage",
        "net_operate_cashflow_growth_rate",
        "net_operate_cash_flow_per_share",
    ],
    "balance_sheet": [
        "super_quick_ratio",
        "total_operating_cost_ttm",
        "asset_turnover_ttm",
        "roe_ttm", "roa_ttm", "roic_ttm",
        "quick_ratio", "current_ratio",
        "long_debt_to_asset_ratio",
        "long_debt_to_working_capital_ratio",
        "inventory_turnover_rate",
        "non_current_asset_ratio",
        "operating_profit_to_total_profit",
        "total_asset_growth_rate",
        "total_operating_revenue_per_share",
        "total_operating_revenue_per_share_ttm",
        "operating_cost_to_operating_revenue_ratio",
        "net_profit_to_total_operate_revenue_ttm",
        "total_profit_to_cost_ratio",
        "sales_to_price_ratio",
        "net_profit_to_total_operate_revenue_ttm",
        "administration_expense_ttm",
        "admin_expense_rate",
        "financial_expense_ttm",
        "financial_expense_rate",
        "sale_expense_ttm",
        "sale_expense_to_operating_revenue",
        "operating_cost_ttm",
        "gross_profit_ttm",
        "operating_profit_ttm",
        "operating_revenue_ttm",
        "total_operating_revenue_ttm",
        "total_profit_ttm",
        "net_profit_ttm",
        "profit_margin_ttm",
        "non_operating_net_profit_ttm",
        "asset_impairment_loss_ttm",
        "value_change_profit_ttm",
        "net_interest_expense",
        "operating_profit_to_operating_revenue",
        "operating_profit_growth_rate",
        "sales_growth",
        "total_profit_growth_rate",
        "net_profit_growth_rate",
        "operating_revenue_growth_rate",
        "net_operating_cash_flow_coverage",
        "interest_carry_current_liability",
        "interest_free_current_liability",
        "operating_liability",
        "accounts_payable_turnover_days",
        "accounts_payable_turnover_rate",
        "equity_turnover_rate",
        "fixed_assets_turnover_rate",
        "current_asset_turnover_rate",
        "inventory_turnover_days",
        "surplus_reserve_fund_per_share",
        "capital_reserve_fund_per_share",
        "retained_profit_per_share",
        "retained_earnings_per_share",
        "net_asset_per_share",
        "operating_profit_per_share",
        "operating_profit_per_share_ttm",
        "operating_revenue_per_share",
        "operating_revenue_per_share_ttm",
        "eps_ttm",
        "np_parent_company_owners_ttm",
        "non_recurring_gain_loss",
        "adjusted_profit_to_total_profit",
        "invest_income_associates_to_total_profit",
        "net_operating_cash_flow_coverage",
        "net_finance_cash_flow_ttm",
        "net_invest_cash_flow_ttm",
        "financing_cash_growth_rate",
        "net_debt", "net_working_capital",
        "financial_assets", "financial_liability",
        "operating_assets", "operating_liability",
        "intangible_asset_ratio",
        "retained_earnings",
        "debt_to_equity_ratio",
        "debt_to_tangible_equity_ratio",
        "equity_to_fixed_asset_ratio",
        "fixed_asset_ratio",
        "cash_to_current_liability",
        "cash_and_equivalents_per_share",
    ],
    "risk": [
        "raw_beta",
        "relative_strength",
        "maximum_margin",
    ],
    "long_term": [
        "roe_ttm_8y", "roa_ttm_8y",
        "margin_stability",
        "DEGM", "DEGM_8y",
    ],
    "analyst": [
        "predicted_earnings_to_price_ratio",
        "short_term_predicted_earnings_growth",
        "long_term_predicted_earnings_growth",
    ],
}

ALL_FACTORS = []
for group_list in GROUPS.values():
    ALL_FACTORS.extend(group_list)


# ─── 日期工具 ─────────────────────────────────────────

def get_april_dates():
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import CACHE_DIR
    store = FactorStore(CACHE_DIR / "factors")
    existing = store.list_dates()
    return sorted([d for d in existing if d.startswith("2026-04")])


def get_trading_dates_for_month(year_month):
    import glob
    prefix = f"data_cache/ml_data/factors/{year_month[:4]}/factors_"
    files = sorted(glob.glob(f"{prefix}{year_month.replace('-','')}*.csv"))
    return [f.split("factors_")[1].split(".csv")[0] for f in files]


# ─── 计算单个因子 ──────────────────────────────────────

def compute_factor(fac, symbols, date_str):
    try:
        df = fac.compute_batch(symbols, end_date=date_str)
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            valid = sum(1 for c in df.columns if pd.notna(df.iloc[-1].get(c)))
            return fac.name, df, valid
        return fac.name, None, 0
    except Exception as e:
        return fac.name, None, -1


def flatten_results(results, date_str, symbols, factor_names):
    rows = {}
    for factor_name in factor_names:
        if factor_name not in results:
            continue
        df = results[factor_name]
        if df is None or df.empty:
            continue
        last = df.iloc[-1] if len(df) > 1 else df.iloc[0]
        for sym in df.columns:
            key = (date_str, sym)
            if key not in rows:
                rows[key] = {"date": date_str, "symbol": sym}
            rows[key][factor_name] = last.get(sym, np.nan)
    if not rows:
        return pd.DataFrame()
    flat = pd.DataFrame(list(rows.values()))
    return flat


# ─── 主流程 ────────────────────────────────────────────

def complete_date(date_str, workers=2, dry_run=False):
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.factor_compute.runner import get_commercial_symbols

    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"  Date: {date_str}")
    print(f"{'='*60}")

    init_data_source("data_cache/market_data")
    store = FactorStore(CACHE_DIR / "factors")

    # Step 1: 确定哪些因子需要计算
    existing = store.read(date_str, "factors")
    existing_cols = set(existing.columns) - {"date", "symbol"}
    to_compute = []
    for f in ALL_FACTORS:
        if f not in existing_cols:
            to_compute.append(f)
        elif existing[f].isna().all():
            to_compute.append(f)

    if not to_compute:
        print(f"  All {len(ALL_FACTORS)} factors already have data. Nothing to do.")
        return 0, 0, 0

    print(f"  Factors to compute: {len(to_compute)}/{len(ALL_FACTORS)}")

    # Step 2: 验证哪些因子已注册
    valid_factors = []
    for f in to_compute:
        try:
            FactorRegistry.get(f)
            valid_factors.append(f)
        except ValueError:
            print(f"  SKIP (not registered): {f}")
    print(f"  Registered factors: {len(valid_factors)}")

    symbols = get_commercial_symbols()
    print(f"  Symbols: {len(symbols)}")

    if dry_run:
        print(f"  [DRY RUN] Would compute {len(valid_factors)} factors for {len(symbols)} symbols")
        return len(valid_factors), 0, 0

    # Step 3: 并发计算
    all_results = {}
    n_error = 0
    n_empty = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {}
        for name in valid_factors:
            fac = FactorRegistry.get(name)
            f = ex.submit(compute_factor, fac, symbols, date_str)
            futures[f] = name

        for f in concurrent.futures.as_completed(futures):
            name, df, valid = f.result()
            elapsed = time.time() - t0
            if valid > 0:
                all_results[name] = df
                print(f"  [{elapsed:5.0f}s] {name}: {valid}/{len(symbols)} valid")
            elif valid == -1:
                n_error += 1
                print(f"  [{elapsed:5.0f}s] {name}: ERROR")
            else:
                n_empty += 1
                print(f"  [{elapsed:5.0f}s] {name}: empty result")

    # Step 5: 展平并合并
    print(f"\n  Flattening {len(all_results)} factor results...")
    flat = flatten_results(all_results, date_str, symbols, valid_factors)

    if flat.empty:
        print(f"  ❌ No results to merge")
        return 0, n_error, n_empty

    store.merge_and_write(date_str, flat, meta={"note": "financial_risk_completion"})
    elapsed = time.time() - t0

    # Step 5: 报告
    new_df = store.read(date_str, "factors")
    ok = sum(1 for c in ALL_FACTORS if c in new_df.columns and new_df[c].notna().any())
    still_nan = sum(1 for c in ALL_FACTORS if c in new_df.columns and new_df[c].isna().all())
    missing = sum(1 for c in ALL_FACTORS if c not in new_df.columns)
    print(f"\n  ✅ {date_str}: {ok} ok, {still_nan} still-nan, {missing} missing ({elapsed:.0f}s)")
    return ok, n_error, n_empty


def main():
    parser = argparse.ArgumentParser(description="补齐财务/风险因子到 parquet")
    parser.add_argument("--date", default=None, help="单个日期 YYYY-MM-DD")
    parser.add_argument("--all-april", action="store_true", help="处理所有 April 2026 日期")
    parser.add_argument("--workers", type=int, default=2, help="并发 worker 数")
    parser.add_argument("--dry-run", action="store_true", help="只列出要计算的因子，不实际执行")
    args = parser.parse_args()

    _ensure_factors_registered()

    dates = []
    if args.all_april:
        dates = get_april_dates()
        print(f"All April dates: {len(dates)}: {dates[0]} ~ {dates[-1]}")
    elif args.date:
        dates = [args.date]
    else:
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        dates = [today]

    total_ok = 0
    total_error = 0
    total_empty = 0
    t_start = time.time()

    for date_str in dates:
        ok, n_err, n_empty = complete_date(date_str, workers=args.workers, dry_run=args.dry_run)
        total_ok += ok
        total_error += n_err
        total_empty += n_empty

    total_elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Summary: {len(dates)} dates processed")
    print(f"  Total valid: {total_ok}, errors: {total_error}, empty: {total_empty}")
    print(f"  Total time: {total_elapsed:.0f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
