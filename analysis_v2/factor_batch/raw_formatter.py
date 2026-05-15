"""将原始数据展开为 raw_ 前缀列，附加到因子结果中"""

from __future__ import annotations

import logging

import pandas as pd

from ..core.schemas import build_flatten_config as _build_flatten_config
from ..data.abstract_data_source import DataSourceContext

logger = logging.getLogger(__name__)

FLATTEN_CONFIG = _build_flatten_config()


def batch_format_raw_data(
    dates: list[str], symbols: list[str]
) -> dict[str, pd.DataFrame]:
    """批量展开原始数据：逐一日期调用 format_raw_data 并合并结果。

    Parameters
    ----------
    dates : list[str]
        日期列表 "YYYY-MM-DD"。
    symbols : list[str]
        股票代码列表。

    Returns
    -------
    dict[str, pd.DataFrame]
        {date: raw_df} 每个日期对应的 raw_ 因子 DataFrame。
    """
    result: dict[str, pd.DataFrame] = {}
    for date in dates:
        try:
            df = format_raw_data(date, symbols)
            result[date] = df
        except Exception as e:
            logger.warning("batch_format_raw_data failed for %s: %s", date, e)
    return result


def format_raw_data(date: str, symbols: list[str]) -> pd.DataFrame:
    ds = DataSourceContext.get_data_source()
    rows = []

    for symbol in symbols:
        row = {"date": date, "symbol": symbol}

        if FLATTEN_CONFIG.get("daily", {}).get("enabled"):
            _format_daily(row, ds, symbol, date, FLATTEN_CONFIG["daily"])
        if FLATTEN_CONFIG.get("valuation", {}).get("enabled"):
            _format_valuation(row, ds, symbol, date, FLATTEN_CONFIG["valuation"])
        if FLATTEN_CONFIG.get("finance_indicators", {}).get("enabled"):
            _format_finance_indicators(
                row, ds, symbol, date, FLATTEN_CONFIG["finance_indicators"]
            )
        if FLATTEN_CONFIG.get("money_flow", {}).get("enabled"):
            _format_money_flow(row, ds, symbol, date, FLATTEN_CONFIG["money_flow"])
        if FLATTEN_CONFIG.get("north_holdings", {}).get("enabled"):
            _format_north_holdings(
                row, ds, symbol, date, FLATTEN_CONFIG["north_holdings"]
            )
        if FLATTEN_CONFIG.get("industry", {}).get("enabled"):
            _format_industry(row, ds, symbol, date, FLATTEN_CONFIG["industry"])
        if FLATTEN_CONFIG.get("shareholder", {}).get("enabled"):
            _format_shareholder(row, ds, symbol, date, FLATTEN_CONFIG["shareholder"])
        if FLATTEN_CONFIG.get("analyst_forecast", {}).get("enabled"):
            _format_analyst_forecast(
                row, ds, symbol, date, FLATTEN_CONFIG["analyst_forecast"]
            )
        if FLATTEN_CONFIG.get("financial_income", {}).get("enabled"):
            _format_financial_income(
                row, ds, symbol, date, FLATTEN_CONFIG["financial_income"]
            )
        if FLATTEN_CONFIG.get("financial_balance", {}).get("enabled"):
            _format_financial_balance(
                row, ds, symbol, date, FLATTEN_CONFIG["financial_balance"]
            )
        if FLATTEN_CONFIG.get("financial_cashflow", {}).get("enabled"):
            _format_financial_cashflow(
                row, ds, symbol, date, FLATTEN_CONFIG["financial_cashflow"]
            )

        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _format_daily(row, ds, symbol, date, cfg):
    try:
        daily = ds.get_stock_daily(symbol, end_date=date, count=400, adjust="qfq")
        if not daily.empty:
            for i, (_, series) in enumerate(daily.tail(cfg["max_lag"]).iterrows()):
                for field in cfg["fields"]:
                    if field in series.index:
                        row[f"raw_daily_{field}_lag{i}"] = series[field]
        else:
            logger.debug("raw_daily: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning("raw_daily failed for %s on %s: %s", symbol, date, e)


def _format_valuation(row, ds, symbol, date, cfg):
    try:
        val = ds.get_valuation(symbol, end_date=date)
        if isinstance(val, dict):
            val = val.get(symbol, pd.DataFrame())
        if not val.empty:
            for i, (_, series) in enumerate(val.tail(cfg["max_lag"]).iterrows()):
                for field in cfg["fields"]:
                    if field in series.index:
                        row[f"raw_valuation_{field}_lag{i}"] = series[field]
        else:
            logger.debug("raw_valuation: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning("raw_valuation failed for %s on %s: %s", symbol, date, e)


def _format_finance_indicators(row, ds, symbol, date, cfg):
    try:
        df = ds.get_finance_indicators(symbol, end_date=date)
        if not df.empty:
            series = df.iloc[-1]
            for field in cfg["fields"]:
                if field in series.index:
                    row[f"raw_finance_indicators_{field}"] = series[field]
        else:
            logger.debug("raw_finance_indicators: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning(
            "raw_finance_indicators failed for %s on %s: %s", symbol, date, e
        )


def _format_money_flow(row, ds, symbol, date, cfg):
    try:
        mf = ds.get_money_flow(symbol, end_date=date)
        if not mf.empty:
            for i, (_, series) in enumerate(mf.tail(cfg["max_lag"]).iterrows()):
                for field in cfg["fields"]:
                    if field in series.index:
                        row[f"raw_money_flow_{field}_lag{i}"] = series[field]
        else:
            logger.debug("raw_money_flow: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning("raw_money_flow failed for %s on %s: %s", symbol, date, e)


def _format_north_holdings(row, ds, symbol, date, cfg):
    try:
        nh = ds.get_north_money_holdings(symbol, end_date=date)
        if not nh.empty:
            series = nh.iloc[-1]
            for field in cfg["fields"]:
                if field in series.index:
                    row[f"raw_north_holdings_{field}"] = series[field]
        else:
            logger.debug("raw_north_holdings: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning("raw_north_holdings failed for %s on %s: %s", symbol, date, e)


def _format_industry(row, ds, symbol, date, cfg):
    try:
        ind = ds.get_stock_industry(symbol)
        if ind:
            for field in cfg["fields"]:
                if field in ind:
                    row[f"raw_industry_{field}"] = ind[field]
        else:
            logger.debug("raw_industry: no data for %s", symbol)
    except Exception as e:
        logger.warning("raw_industry failed for %s: %s", symbol, e)


def _format_shareholder(row, ds, symbol, date, cfg):
    try:
        sh = ds.get_shareholder_data(symbol, end_date=date)
        if not sh.empty:
            series = sh.iloc[-1]
            _default_fields = [
                "num_shareholders",
                "num_shareholders_change",
                "num_shareholders_change_pct",
            ]
            fields = cfg.get("fields", _default_fields)
            for field in fields:
                if field in series.index:
                    row[f"raw_shareholder_{field}"] = series[field]
        else:
            logger.debug("raw_shareholder: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning("raw_shareholder failed for %s on %s: %s", symbol, date, e)


def _format_analyst_forecast(row, ds, symbol, date, cfg):
    try:
        af = ds.get_analyst_forecast(symbol, end_date=date)
        if not af.empty:
            series = af.iloc[-1]
            for field in cfg["fields"]:
                if field in series.index:
                    row[f"raw_analyst_forecast_{field}"] = series[field]
        else:
            logger.debug("raw_analyst_forecast: no data for %s on %s", symbol, date)
    except Exception as e:
        logger.warning("raw_analyst_forecast failed for %s on %s: %s", symbol, date, e)


def _format_financial_income(row, ds, symbol, date, cfg):
    try:
        fi = ds.get_financial(symbol, "income")
        if not fi.empty:
            series = fi.iloc[-1]
            for field in cfg["fields"]:
                if field in series.index:
                    row[f"raw_financial_income_{field}"] = series[field]
        else:
            logger.debug("raw_financial_income: no data for %s", symbol)
    except Exception as e:
        logger.warning("raw_financial_income failed for %s: %s", symbol, e)


def _format_financial_balance(row, ds, symbol, date, cfg):
    try:
        fb = ds.get_financial(symbol, "balance")
        if not fb.empty:
            series = fb.iloc[-1]
            for field in cfg["fields"]:
                if field in series.index:
                    row[f"raw_financial_balance_{field}"] = series[field]
        else:
            logger.debug("raw_financial_balance: no data for %s", symbol)
    except Exception as e:
        logger.warning("raw_financial_balance failed for %s: %s", symbol, e)


def _format_financial_cashflow(row, ds, symbol, date, cfg):
    try:
        fc = ds.get_financial(symbol, "cashflow")
        if not fc.empty:
            series = fc.iloc[-1]
            for field in cfg["fields"]:
                if field in series.index:
                    row[f"raw_financial_cashflow_{field}"] = series[field]
        else:
            logger.debug("raw_financial_cashflow: no data for %s", symbol)
    except Exception as e:
        logger.warning("raw_financial_cashflow failed for %s: %s", symbol, e)
