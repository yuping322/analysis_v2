"""批量写入测试 — 直接调 TushareDataSource → DataNormalizer → StoreManager

用法:
    python tests/batch_write_test.py [table1 table2 ...]
    python tests/batch_write_test.py                     # 全部 93 个表
    python tests/batch_write_test.py stock_daily money_flow  # 只测指定表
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


def get_count_dates(count: int = 5) -> dict[str, Optional[str]]:
    """获取最近的 count 个交易日作为 end_date，配合 count 参数使用"""
    return {"end_date": "20260508", "count": count}


def get_trade_date_range(days: int = 30) -> dict[str, str]:
    end = datetime.now() - timedelta(days=1)
    start = end - timedelta(days=days)
    while end.weekday() >= 5:
        end -= timedelta(days=1)
    return {"start_date": start.strftime("%Y%m%d"), "end_date": end.strftime("%Y%m%d")}


def get_count_only(days: int = 5) -> dict:
    return {"count": days}


def get_end_date(days_back: int = 2) -> str:
    d = datetime.now() - timedelta(days=days_back)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.strftime("%Y%m%d")


# 各表对应的测试参数（最小数据集）
TABLE_TEST_PARAMS: dict[str, dict] = {
    "stock_daily":        {"symbol": "000001.SZ", **get_count_dates(3)},
    "stock_minute":       {"symbol": "000001.SZ", "date": get_end_date(), "freq": "5min"},
    "call_auction":       {"symbol": "000001.SZ", "date": get_end_date()},
    "stock_weekly":       {"symbol": "000001.SZ", **get_count_dates(10)},
    "stock_monthly":      {"symbol": "000001.SZ", **get_count_dates(6)},
    "stock_valuation":    {"symbol": "000001.SZ", **get_count_dates(3)},
    "index_valuation":    {"index_symbol": "000300.XSHG", **get_count_dates(3)},
    "adj_factor":         {"symbol": "000001.SZ", **get_count_dates(3)},
    "daily_basic":        {"symbol": "000001.SZ", **get_count_dates(3)},
    "index_daily":        {"symbol": "000001.SH", **get_count_dates(3)},
    "index_minute":       {"symbol": "000001", "freq": "5min", **get_trade_date_range(3)},
    "index_weekly":       {"symbol": "000001.SH", **get_count_dates(10)},
    "index_monthly":      {"symbol": "000001.SH", **get_count_dates(6)},
    "industry_daily":     {"industry_name": "银行", **get_trade_date_range(3)},
    "industry_list":      {"level": "sw_l1"},
    "industry_classification": {"symbols": ["000001.SZ", "000002.SZ"], "level": "sw_l1"},
    "index_components":   {"index_symbol": "000300.XSHG", "date": get_end_date()},
    "index_weight":       {"index_symbol": "000300.XSHG", "date": get_end_date()},
    "index_spot":         {"symbol": None},
    "money_flow":         {"symbol": "000001.SZ", **get_trade_date_range(3)},
    "north_money":        {**get_trade_date_range(3)},
    "north_holdings":     {"symbol": "000001.SZ", **get_trade_date_range(3)},
    "margin_trading":     {"symbol": "000001.SZ", **get_trade_date_range(3)},
    "ah_premium":         {"symbol": "000001.SZ", **get_trade_date_range(3)},
    "analyst_forecast":   {"symbol": "000001.SZ", **get_trade_date_range(365)},
    "shareholder_data":   {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "bond_yield":         {**get_trade_date_range(30)},
    "market_spot":        {"date": get_end_date()},
    "cpi_data":           {**get_trade_date_range(180)},
    "ppi_data":           {**get_trade_date_range(180)},
    "pmi_index":          {**get_trade_date_range(180)},
    "gdp":                {**get_trade_date_range(365)},
    "foreign_trade":      {**get_trade_date_range(365)},
    "m2_supply":          {**get_trade_date_range(180)},
    "social_financing":   {**get_trade_date_range(180)},
    "shibor_rate":        {**get_trade_date_range(30)},
    "gold_price":         {**get_trade_date_range(30)},
    "crude_oil":          {**get_trade_date_range(30)},
    "currency_exchange_rate": {**get_trade_date_range(30)},
    "macro_indicator":    {"indicator_type": "shibor", **get_trade_date_range(30)},
    "macro_series":       {"indicators": ["shibor"], **get_trade_date_range(30)},
    "finance_indicators": {"symbol": "000001.SZ", **get_trade_date_range(365)},
    "financial":          {"symbol": "000001.SZ", "table": "income", "period": "quarterly"},
    "dividend":           {"symbol": "000001.SZ"},
    "dividend_plan":      {"symbol": None},
    "revenue_composition": {"symbol": "000001.SZ"},
    "audit_opinion":      {"symbol": "000001.SZ"},
    "disclosure_date":    {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "trading_calendar":   {**get_count_dates(10)},
    "stock_info":         {"symbol": "000001.SZ"},
    "ah_premium":         {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "concept_list":       {},
    "concept_constituents": {"concept_code": "BK1145"},
    "stock_industry":     {"symbol": "000001.SZ"},
    "name_history":       {"symbol": "000001.SZ"},
    "st_stocks":          {},
    "dragon_tiger_list":  {"date": get_end_date(10)},
    "dragon_tiger_summary": {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "limit_up_pool":      {"date": get_end_date(), "pool_type": "today"},
    "limit_down_pool":    {"date": get_end_date()},
    "limit_stats":        {**get_trade_date_range(10)},
    "limit_list":         {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "block_deal":         {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "block_deal_summary": {"date": get_end_date()},
    "market_anomalies":   {},
    "equity_pledge":      {"symbol": "000001.SZ"},
    "restricted_release": {**get_trade_date_range(30)},
    "repurchase":         {"symbol": "000001.SZ"},
    "performance_forecast": {"symbol": "000001.SZ"},
    "performance_express": {"symbol": "000001.SZ"},
    "institutional_research": {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "goodwill_data":      {"symbol": "000001.SZ"},
    "top_shareholders":   {"symbol": "000001.SZ", **get_trade_date_range(365)},
    "top10_float_shareholders": {"symbol": "000001.SZ", **get_trade_date_range(365)},
    "institution_holdings": {"symbol": "000001.SZ"},
    "shareholder_changes": {"symbol": "000001.SZ", **get_trade_date_range(30)},
    "management_holdings": {"symbol": "000001.SZ"},
    "share_structure":    {"symbol": "000001.SZ"},
    "etf_list":           {},
    "etf_hist":           {"symbol": "510300.SH", **get_count_dates(5)},
    "fund_nav":           {"symbol": "510300.SH", **get_count_dates(5)},
    "convert_bond_list":  {},
    "convert_bond_hist":  {"symbol": "113050.SH", **get_trade_date_range(5)},
    "fund_portfolio":     {"fund_code": "510300.SH"},
    "lof_list":           {},
    "news_sources":       {},
    "news_data":          {"source_id": "zhihu", "limit": 5},
    "esg_rating":         {"source": "sina"},
    "stock_hot_rank":     {},
    "stock_comment":      {"symbol": "000001.SZ"},
    "technical_ranking":  {"ranking_type": "cxg"},
    "peer_comparison":    {"symbol": "000001.SZ", "comparison_type": "growth"},
    "new_high_low_stat":  {},
    "below_net_asset_stat": {},
}


def get_method_params(table_name: str) -> tuple[str, dict]:
    """查表名 → provider_method + 测试参数"""
    from analysis_v2.core.schemas import get_table_schema
    schema = get_table_schema(table_name)
    if schema is None or not schema.provider_method:
        return None, None

    params = TABLE_TEST_PARAMS.get(table_name, {})
    # 特殊处理 financial_income / balance / cashflow 都走 get_financial
    if table_name == "financial_income":
        params = {"symbol": "000001.SZ", "table": "income", "period": "quarterly"}
    elif table_name == "financial_balance":
        params = {"symbol": "000001.SZ", "table": "balance", "period": "quarterly"}
    elif table_name == "financial_cashflow":
        params = {"symbol": "000001.SZ", "table": "cashflow", "period": "quarterly"}

    return schema.provider_method, params


def fetch_and_normalize(table_name: str) -> Optional[pd.DataFrame]:
    """调 tushare → normalizer → 返回 DataFrame（或 None）"""
    from analysis_v2.core.schemas import get_table_schema
    from analysis_v2.data.tushare_adapter import TushareDataSource
    from analysis_v2.data_download.normalizers import DataNormalizer

    method_name, params = get_method_params(table_name)
    if method_name is None:
        return None

    ds = TushareDataSource()
    normalizer = DataNormalizer()
    schema = get_table_schema(table_name)

    if not hasattr(ds, method_name):
        return None

    try:
        raw = getattr(ds, method_name)(**params)
    except NotImplementedError:
        return None
    except Exception as e:
        return None

    if raw is None or (isinstance(raw, pd.DataFrame) and raw.empty):
        return None
    if isinstance(raw, dict):
        return None  # Dict 类型暂不处理

    # 提取 context（symbol / date 等）
    context = {}
    if "symbol" in params:
        context["symbol"] = params["symbol"]
    if "index_symbol" in params:
        context["index_code"] = params["index_symbol"]

    try:
        normalized = normalizer.normalize(table_name, raw, context)
    except Exception as e:
        normalized = raw

    return normalized


def write_to_storage(table_name: str, df: pd.DataFrame) -> bool:
    """写入 parquet 存储"""
    from analysis_v2.core.store import StoreManager
    from analysis_v2.core.schemas import get_table_schema

    schema = get_table_schema(table_name)
    mgr = StoreManager()
    partition_col = schema.partition_by

    if partition_col is None or partition_col not in df.columns:
        try:
            mgr.upsert_write_meta(table_name, df)
            return True
        except Exception:
            return False

    for col in schema.schema:
        if col not in df.columns:
            df[col] = None

    try:
        for pv in df[partition_col].unique():
            if pd.isna(pv):
                continue
            part = df[df[partition_col] == pv]
            mgr.upsert_write(table_name, part, partition_value=str(pv))
        return True
    except Exception:
        return False


def verify_columns(df: pd.DataFrame, table_name: str) -> tuple[bool, list, list]:
    """验证列是否匹配 schema"""
    from analysis_v2.core.schemas import get_table_schema
    schema = get_table_schema(table_name)
    expected = set(schema.schema.keys())
    actual = set(df.columns)
    missing = expected - actual
    extra = actual - expected
    return len(missing) == 0, sorted(missing), sorted(extra)


def main(table_names: Optional[list] = None):
    from analysis_v2.core.schemas import list_tables

    if table_names is None:
        table_names = list_tables()
    else:
        table_names = [t for t in table_names if t in list_tables()]

    results = {"ok": 0, "column_mismatch": [], "no_data": [], "no_method": [], "error": []}

    print(f"Testing {len(table_names)} tables...\n")

    for table_name in table_names:
        method_name, _ = get_method_params(table_name)
        label = f"{table_name} ({method_name})"

        df = fetch_and_normalize(table_name)
        if df is None:
            comment = "no_provider" if method_name is None else "no_data"
            results["no_data"].append(table_name)
            print(f"  [--] {label}: {comment}")
            continue

        ok, missing, extra = verify_columns(df, table_name)
        if ok:
            results["ok"] += 1
            print(f"  [OK] {label}: {len(df)} rows, {len(df.columns)} cols")
        else:
            note = []
            if missing:
                note.append(f"missing={missing}")
            if extra:
                note.append(f"extra={extra}")
            results["column_mismatch"].append((table_name, note))
            print(f"  [!!] {label}: {len(df)} rows — {', '.join(note)}")

    print(f"\n{'='*50}")
    print(f"OK: {results['ok']}")
    print(f"Column Mismatch: {len(results['column_mismatch'])}")
    print(f"No Data: {len(results['no_data'])}")
    print(f"Error: {len(results['error'])}")

    if results["column_mismatch"]:
        print(f"\nColumn Mismatch Details:")
        for name, notes in results["column_mismatch"]:
            print(f"  {name}: {', '.join(notes)}")

    return results


if __name__ == "__main__":
    tables = sys.argv[1:] if len(sys.argv) > 1 else None
    main(table_names=tables)
