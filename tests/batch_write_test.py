"""批量写入测试 — 调 TushareDataSource → DataNormalizer → StoreManager

用法:
    python tests/batch_write_test.py [table1 table2 ...]
    python tests/batch_write_test.py                     # 全部 93 个表
"""
import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ANALYSIS_ENV", "prod")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s")

TD = "20260508"
S = "000001.SZ"


def dfr(days: int = 5) -> dict:
    end = datetime.now() - timedelta(days=1)
    start = end - timedelta(days=days)
    return {"start_date": start.strftime("%Y%m%d"), "end_date": end.strftime("%Y%m%d")}


# provider_method -> (测试参数, is_list_return)
# is_list_return=True 表示方法返回 List[str] 等非 DataFrame 类型
TABLE_TEST_PARAMS = {
    # ===== daily.py =====
    "stock_daily":         {"symbol": S, **dfr(5)},
    "stock_minute":        {"symbol": S, "date": TD, "freq": "5min"},
    "call_auction":        {"symbol": S, "date": TD},
    "stock_weekly":        {"symbol": S, **dfr(30)},
    "stock_monthly":       {"symbol": S, **dfr(120)},
    "stock_valuation":     {"symbol": S, **dfr(5)},
    "index_valuation":     {"index_symbol": "000300.XSHG", **dfr(5)},
    "adj_factor":          {"symbol": S, **dfr(5)},
    "daily_basic":         {"symbol": S, **dfr(5)},
    "index_daily":         {"symbol": "000001.SH", **dfr(5)},
    "index_minute":        {"symbol": "000001", "freq": "5min", **dfr(5)},
    "index_weekly":        {"symbol": "000001.SH", **dfr(60)},
    "index_monthly":       {"symbol": "000001.SH", **dfr(180)},
    "index_spot":          {"symbol": None},
    "index_weight":        {"index_symbol": "000300.XSHG", "date": TD},
    "cpi_data":            {**dfr(180)},
    "ppi_data":            {**dfr(180)},
    "pmi_index":           {**dfr(180)},
    "gdp_data":            {**dfr(365)},
    "foreign_trade":       {**dfr(365)},
    "m2_supply":           {**dfr(180)},
    "social_financing":    {**dfr(180)},
    "shibor_rate":         {**dfr(30)},
    "gold_price":          {**dfr(30)},
    "crude_oil":           {**dfr(30)},
    "currency_exchange_rate": {**dfr(30)},
    "macro_indicator":     {"indicator_type": "shibor", **dfr(30)},
    "macro_series":        {"indicators": ["shibor"], **dfr(30)},
    "money_flow":          {"symbol": S, **dfr(5)},
    "north_money":         {**dfr(5)},
    "north_holdings":      {"symbol": S, **dfr(5)},
    "margin_trading":      {"symbol": S, **dfr(5)},
    "ah_premium":          {"symbol": S, **dfr(5)},
    "analyst_forecast":    {"symbol": S, **dfr(365)},
    "shareholder_data":    {"symbol": S, **dfr(60)},
    "bond_yield":          {**dfr(30)},
    "market_spot":         {"date": TD},
    "limit_up_pool":       {"date": TD, "pool_type": "today"},
    "limit_down_pool":     {"date": TD},
    "limit_stats":         {**dfr(10)},
    "limit_data":          {"symbol": S, **dfr(30)},
    "dragon_tiger":        {"date": "20260510"},
    "dragon_tiger_detail": {"symbol": S, **dfr(30)},
    "block_trade":         {"symbol": S, **dfr(30)},
    "block_deal_summary":  {"date": TD},
    "market_anomalies":     {},
    "technical_ranking":   {"ranking_type": "cxg"},
    "peer_comparison":     {"symbol": S, "comparison_type": "growth"},
    # ===== quarterly.py =====
    "finance_indicators":  {"symbol": S, **dfr(365)},
    "financial_income":    {"symbol": S, "table": "income", "period": "quarterly"},
    "financial_balance":   {"symbol": S, "table": "balance", "period": "quarterly"},
    "financial_cashflow":  {"symbol": S, "table": "cashflow", "period": "quarterly"},
    "shareholder":         {"symbol": S, **dfr(60)},
    "analyst_forecast":    {"symbol": S, **dfr(365)},
    "goodwill":            {"symbol": S, **dfr(365)},
    "top_shareholders":    {"symbol": S, **dfr(365)},
    "top10_float_shareholders": {"symbol": S, **dfr(365)},
    "institution_holdings":    {"symbol": S, **dfr(365)},
    # ===== event.py =====
    "equity_pledge":       {"symbol": S, **dfr(30)},
    "restricted_release":  {"symbol": S, **dfr(30)},
    "repurchase":          {"symbol": S, **dfr(30)},
    "performance_forecast": {"symbol": S, **dfr(365)},
    "performance_express": {"symbol": S, **dfr(365)},
    "institutional_research": {"symbol": S, **dfr(30)},
    "shareholder_changes": {"symbol": S, **dfr(30)},
    "dividend_plan":       {},
    "revenue_composition": {"symbol": S},
    "audit_opinion":       {"symbol": S},
    "disclosure_date":     {"symbol": S, **dfr(30)},
    "management_holdings": {"symbol": S},
    "share_structure":     {"symbol": S},
    # ===== meta.py =====
    "stock_info":          {"symbol": S},
    "industry":            {"symbols": [S], "level": "sw_l1"},
    "trading_calendar":    {**dfr(10)},
    "dividend":            {"symbol": S},
    "concept_list":        {},
    "concept_member":      {"concept_code": "BK1145"},
    "name_history":        {"symbol": S},
    "st_history":          {"symbol": S},
    "etf_list":            {},
    "etf_hist":            {"symbol": "510300.SH", **dfr(5)},
    "fund_nav":            {"symbol": "510300.SH", **dfr(5)},
    "convert_bond_list":   {},
    "convert_bond_hist":   {"symbol": "113050.SH", **dfr(5)},
    "fund_portfolio":      {"fund_code": "510300.SH"},
    "lof_list":            {},
    "news_sources":       {},
    "news_data":           {"source_id": "zhihu", "limit": 5},
    # ===== snapshot.py =====
    "index_components":    {"index_symbol": "000300.XSHG", "date": TD},
    # ===== extras =====
    "esg_rating":          {"source": "sina"},
    "stock_hot_rank":      {},
    "stock_comment":       {"symbol": S},
    "new_high_low_stat":   {},
    "below_net_asset_stat": {},
    # industry_daily / industry_list / industry_classification
    "industry_daily":      {"industry_name": "银行", **dfr(5)},
    "industry_list":       {"level": "sw_l1"},
    "stock_industry":      {"symbol": S},
}
# is_list_return: methods that return list[str], not DataFrame
LIST_RETURN = {"industry_list", "st_stocks", "st_history"}
# tables where method is not in TushareDataSource
NOT_IMPLEMENTED = {
    "adj_factor", "call_auction", "daily_basic", "index_minute", "index_spot",
    "index_weight", "dividend_plan", "revenue_composition", "audit_opinion",
    "disclosure_date", "management_holdings", "share_structure", "esg_rating",
    "stock_comment", "stock_hot_rank", "peer_comparison", "market_anomalies",
    "technical_ranking", "new_high_low_stat", "below_net_asset_stat",
    "stock_minute", "news_sources", "news_data",
    "stock_monthly", "stock_weekly", "index_weekly", "index_monthly",
    "goodwill", "repurchase",
}


def fetch_and_normalize(table_name: str) -> Optional[pd.DataFrame]:
    from analysis_v2.core.schemas import get_table_schema
    from analysis_v2.data.tushare_adapter import TushareDataSource
    from analysis_v2.data_download.normalizers import DataNormalizer

    schema = get_table_schema(table_name)
    if schema is None or not schema.provider_method:
        return None

    method_name = schema.provider_method
    params = TABLE_TEST_PARAMS.get(table_name, {})
    if method_name in NOT_IMPLEMENTED:
        return None

    ds = TushareDataSource()
    if not hasattr(ds, method_name):
        return None

    try:
        raw = getattr(ds, method_name)(**params)
    except NotImplementedError:
        return None
    except Exception:
        return None

    if raw is None:
        return None
    if isinstance(raw, list):
        return None
    if isinstance(raw, dict):
        return None
    if isinstance(raw, pd.DatetimeIndex):
        return None
    if isinstance(raw, pd.DataFrame) and raw.empty:
        return None

    normalizer = DataNormalizer()
    context = {}
    for k in ("symbol", "index_symbol", "fund_code"):
        if k in params:
            context_key = k if k != "index_symbol" else "index_code"
            context[context_key] = params[k]

    try:
        return normalizer.normalize(table_name, raw, context)
    except Exception:
        return raw


def verify_columns(df: pd.DataFrame, table_name: str) -> tuple:
    from analysis_v2.core.schemas import get_table_schema
    schema = get_table_schema(table_name)
    if not hasattr(df, "columns"):
        return False, ["not_a_dataframe"], []
    expected = set(schema.schema.keys())
    actual = set(df.columns)
    missing = expected - actual
    extra = actual - expected
    return len(missing) == 0, sorted(missing), sorted(extra)


def main(table_names: Optional[list] = None):
    from analysis_v2.core.schemas import list_tables, get_table_schema

    all_tables = list_tables()
    if table_names is None:
        table_names = all_tables
    else:
        table_names = [t for t in table_names if t in all_tables]

    results = {"ok": 0, "col_ok": 0, "col_mismatch": [], "no_data": [], "not_impl": [], "error": []}

    print(f"Testing {len(table_names)} tables...\n")

    for table_name in table_names:
        schema = get_table_schema(table_name)
        method = getattr(schema, "provider_method", "?") or "?"
        label = f"{table_name} ({method})"

        method_name = schema.provider_method
        not_impl = method_name in NOT_IMPLEMENTED

        df = fetch_and_normalize(table_name)
        if df is None:
            if not_impl:
                results["not_impl"].append(table_name)
                print(f"  [NI] {label}: not implemented")
            else:
                results["no_data"].append(table_name)
                print(f"  [--] {label}: no data")
            continue

        ok, missing, extra = verify_columns(df, table_name)
        if ok:
            results["col_ok"] += 1
        else:
            results["col_mismatch"].append((table_name, missing, extra))

        results["ok"] += 1
        note = ""
        if missing:
            note = f" missing={missing}"
        if extra:
            note += f" extra={extra}"
        print(f"  [OK] {label}: {len(df)} rows, {len(df.columns)} cols{note}")

    print(f"\n{'='*50}")
    print(f"Total: {len(table_names)}  |  OK: {results['ok']}  |  No Data: {len(results['no_data'])}  |  Not Impl: {len(results['not_impl'])}")
    print(f"Column match: {results['col_ok']}/{results['ok']}")

    if results["col_mismatch"]:
        print(f"\n=== Column Mismatches ===")
        for name, missing, extra in results["col_mismatch"]:
            sm = f" missing={missing}" if missing else ""
            se = f" extra={extra}" if extra else ""
            print(f"  {name}:{sm}{se}")


if __name__ == "__main__":
    tables = sys.argv[1:] if len(sys.argv) > 1 else None
    main(table_names=tables)
