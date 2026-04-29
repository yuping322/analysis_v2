#!/usr/bin/env python
"""
BigQuant 数据适配器

通过调用 bigquant_data_cli.js 获取数据，返回 pandas DataFrame。
支持 BigQuant Notebook 环境（通过 Task/TaskRun API）。

使用方式:
    from analysis_v2.data import get_stock_daily, get_valuation

    # 设置 BigQuant 为数据源
    export ANALYSIS_DEFAULT_DATA_SOURCE=bigquant

    df = get_stock_daily("000001.XSHE", count=30)

环境变量:
    ANALYSIS_BIGQUANT_SESSION_FILE  Session 文件路径 (默认: data/session.json)
    ANALYSIS_BIGQUANT_STUDIO_ID      Studio ID
    ANALYSIS_BIGQUANT_SKILL_PATH     bigquant_strategy skill 路径
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────────

def _get_skill_path() -> Path:
    """获取 bigquant_strategy skill 路径"""
    skill_path = os.getenv("ANALYSIS_BIGQUANT_SKILL_PATH", "")
    if skill_path:
        return Path(skill_path)
    # 尝试从当前文件位置推断
    # analysis_v2/data/bigquant_data_adapter.py -> ../../skills/bigquant_strategy
    current_file = Path(__file__).resolve()
    candidate = current_file.parent.parent.parent / "skills" / "bigquant_strategy" / "data_source"
    if candidate.exists():
        return candidate
    # 尝试从环境变量推断
    for base in [Path.home() / "Downloads" / "git" / "testlixingren" / "skills",
                 Path(os.getenv("HOME", "")) / "skills"]:
        candidate = base / "bigquant_strategy" / "data_source"
        if candidate.exists():
            return candidate
    return Path(__file__).parent.parent.parent / "skills" / "bigquant_strategy" / "data_source"


def _get_cli_path() -> Path:
    """获取 CLI 脚本路径"""
    # 从环境变量读取
    cli_path = os.getenv("ANALYSIS_BIGQUANT_CLI_PATH", "")
    if cli_path and os.path.exists(cli_path):
        return Path(cli_path)

    # 尝试从 skill 目录推断
    skill_dir = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    default_cli = os.path.join(skill_dir, "bigquant_strategy", "data_source", "bigquant_data_cli.js")
    if os.path.exists(default_cli):
        return Path(default_cli)

    raise FileNotFoundError(
        f"BigQuant CLI 脚本未找到。"
        "请设置 ANALYSIS_BIGQUANT_CLI_PATH 环境变量，"
        "或确保存在 bigquant_strategy/data_source/bigquant_data_cli.js"
    )


def _get_session_file() -> str:
    """获取 Session 文件路径"""
    return os.getenv("ANALYSIS_BIGQUANT_SESSION_FILE", "")


# ── CLI 调用 ───────────────────────────────────────────────────────────────────

def _run_cli(function_name: str, kwargs: Dict) -> Dict:
    """调用 BigQuant CLI 并返回 JSON 结果"""
    cli_path = _get_cli_path()

    cmd = [
        "node",
        str(cli_path),
        function_name,
        json.dumps(kwargs, ensure_ascii=False),
    ]

    session_file = _get_session_file()
    if session_file:
        env = os.environ.copy()
        env["BIGQUANT_SESSION_FILE"] = session_file
    else:
        env = None

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )

        if result.returncode != 0:
            logger.error(f"CLI error: {result.stderr}")
            return {"error": result.stderr.strip(), "function": function_name}

        # 解析输出
        output = result.stdout.strip()
        if not output:
            return {"error": "No output from CLI", "function": function_name}

        try:
            return json.loads(output)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}, output: {output[:200]}")
            return {"error": f"JSON parse error: {e}", "output": output[:500], "function": function_name}

    except subprocess.TimeoutExpired:
        return {"error": "CLI timeout (120s)", "function": function_name}
    except FileNotFoundError as e:
        return {"error": str(e), "function": function_name}
    except Exception as e:
        return {"error": str(e), "function": function_name}


def _parse_result(result: Dict) -> pd.DataFrame:
    """解析 CLI 返回结果为 DataFrame"""
    if "error" in result and result["error"]:
        if "taskUrl" in result:
            logger.warning(f"任务已创建，请在浏览器打开: {result['taskUrl']}")
        return pd.DataFrame()

    if "data" not in result:
        return pd.DataFrame()

    data = result["data"]
    if isinstance(data, list) and len(data) > 0:
        df = pd.DataFrame(data)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.set_index("date")
        return df
    elif isinstance(data, dict):
        return pd.DataFrame([data])
    elif isinstance(data, list) and len(data) == 0:
        return pd.DataFrame()

    return pd.DataFrame()


# ── BigQuantDataSource 实现 ────────────────────────────────────────────────────

class BigQuantDataSource:
    """BigQuant 数据源实现（通过 CLI 调用）"""

    def __init__(self):
        self._available = self._check_available()

    def _check_available(self) -> bool:
        """检查 BigQuant CLI 是否可用"""
        try:
            cli_path = _get_cli_path()
            return cli_path.exists()
        except Exception:
            return False

    def is_available(self) -> bool:
        return self._available

    # ── 行情数据 ────────────────────────────────────────────────────────────────

    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            result = {}
            for s in symbol:
                result[s] = self.get_stock_daily(s, start_date, end_date, count, adjust)
            return result
        kwargs = {"symbol": symbol}
        if start_date:
            kwargs["start_date"] = start_date
        if end_date:
            kwargs["end_date"] = end_date
        if count:
            kwargs["count"] = count
        kwargs["adjust"] = adjust

        result = _run_cli("get_stock_daily", kwargs)
        return _parse_result(result)

    def get_stock_minute(self, symbol: str, date: str, freq: str = "5min") -> pd.DataFrame:
        logger.warning("BigQuant 不支持分钟级数据")
        return pd.DataFrame()

    def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持集合竞价")
        return pd.DataFrame()

    # ── 估值数据 ────────────────────────────────────────────────────────────────

    def get_valuation(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            result = {}
            for s in symbol:
                result[s] = self.get_valuation(s, start_date, end_date)
            return result
        kwargs = {"symbol": symbol}
        if start_date:
            kwargs["start_date"] = start_date
        if end_date:
            kwargs["end_date"] = end_date

        result = _run_cli("get_valuation", kwargs)
        return _parse_result(result)

    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        kwargs = {"index_symbol": index_symbol}
        if end_date:
            kwargs["end_date"] = end_date

        result = _run_cli("get_index_valuation", kwargs)
        return _parse_result(result)

    # ── 财务数据 ────────────────────────────────────────────────────────────────

    def get_financial(self, symbol: str, table: str = "income", period: str = "quarterly") -> pd.DataFrame:
        logger.warning("BigQuant get_financial 需通过 dai.query 实现")
        return pd.DataFrame()

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        logger.warning("BigQuant get_finance_indicators 需通过 dai.query 实现")
        return pd.DataFrame()

    def get_dividend(self, symbol: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持 get_dividend")
        return pd.DataFrame()

    # ── 指数与行业 ─────────────────────────────────────────────────────────────

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        kwargs = {"symbol": symbol}
        if start_date:
            kwargs["start_date"] = start_date
        if end_date:
            kwargs["end_date"] = end_date
        if count:
            kwargs["count"] = count

        result = _run_cli("get_index_daily", kwargs)
        return _parse_result(result)

    def get_index_components(self, index_symbol: str, date: str) -> List[str]:
        kwargs = {"index_symbol": index_symbol, "date": date}
        result = _run_cli("get_index_components", kwargs)
        if "data" in result:
            return result["data"]
        return []

    def get_industry_daily(self, industry_name: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持行业指数")
        return pd.DataFrame()

    def get_industry_list(self, level: str = "sw_l1") -> List[str]:
        result = _run_cli("get_industry_list", {"level": level})
        if "data" in result:
            return result["data"]
        return []

    def get_industry_classification(self, symbols: List[str], level: str = "sw_l1") -> pd.DataFrame:
        logger.warning("BigQuant get_industry_classification 需通过其他方式实现")
        return pd.DataFrame()

    # ── 宏观与情绪 ─────────────────────────────────────────────────────────────

    def get_bond_yield(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持国债收益率")
        return pd.DataFrame()

    def get_market_spot(self, date: str) -> pd.DataFrame:
        result = _run_cli("get_market_spot", {"date": date})
        return _parse_result(result)

    def get_money_flow(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持资金流向")
        return pd.DataFrame()

    def get_north_money(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持北向资金")
        return pd.DataFrame()

    def get_north_money_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持北向资金持仓")
        return pd.DataFrame()

    def get_analyst_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持分析师预测")
        return pd.DataFrame()

    def get_shareholder_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持股东数据")
        return pd.DataFrame()

    def get_macro_indicator(self, indicator_type: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持宏观数据")
        return pd.DataFrame()

    # ── 辅助数据 ───────────────────────────────────────────────────────────────

    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DatetimeIndex:
        kwargs = {}
        if start_date:
            kwargs["start_date"] = start_date
        if end_date:
            kwargs["end_date"] = end_date
        if count:
            kwargs["count"] = count

        result = _run_cli("get_trading_calendar", kwargs)
        if "data" in result:
            dates = [pd.Timestamp(d) for d in result["data"]]
            return pd.DatetimeIndex(dates)
        return pd.DatetimeIndex([])

    def get_stock_info(self, symbol: str) -> Dict:
        result = _run_cli("get_stock_info", {"symbol": symbol})
        if "data" in result:
            return result["data"]
        return {}

    def get_ah_premium(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持AH溢价")
        return pd.DataFrame()

    def get_margin_trading(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持融资融券")
        return pd.DataFrame()

    # ── 交易事件 ───────────────────────────────────────────────────────────────

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持龙虎榜")
        return pd.DataFrame()

    def get_dragon_tiger_summary(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持龙虎榜")
        return pd.DataFrame()

    def get_limit_up_pool(self, date: str) -> pd.DataFrame:
        result = _run_cli("get_limit_up_pool", {"date": date})
        return _parse_result(result)

    def get_limit_down_pool(self, date: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持跌停池")
        return pd.DataFrame()

    def get_limit_stats(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持涨跌停统计")
        return pd.DataFrame()

    def get_limit_list(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持涨跌停历史")
        return pd.DataFrame()

    def get_block_deal(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持大宗交易")
        return pd.DataFrame()

    def get_block_deal_summary(self, date: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持大宗交易汇总")
        return pd.DataFrame()

    # ── 公司事件 ───────────────────────────────────────────────────────────────

    def get_equity_pledge(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持股权质押")
        return pd.DataFrame()

    def get_restricted_release(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持限售解禁")
        return pd.DataFrame()

    def get_goodwill_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持商誉数据")
        return pd.DataFrame()

    def get_repurchase_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持回购数据")
        return pd.DataFrame()

    def get_performance_forecast(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持业绩预告")
        return pd.DataFrame()

    def get_performance_express(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持业绩快报")
        return pd.DataFrame()

    def get_institutional_research(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持机构调研")
        return pd.DataFrame()

    # ── 板块与概念 ────────────────────────────────────────────────────────────

    def get_concept_list(self) -> pd.DataFrame:
        logger.warning("BigQuant 不支持概念板块")
        return pd.DataFrame()

    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持概念板块")
        return pd.DataFrame()

    def get_stock_industry(self, symbol: str) -> Dict:
        logger.warning("BigQuant 不支持个股行业")
        return {}

    def get_name_history(self, symbol: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持更名历史")
        return pd.DataFrame()

    def get_st_stocks(self) -> List[str]:
        logger.warning("BigQuant 不支持ST股票列表")
        return []

    # ── 基金与可转债 ───────────────────────────────────────────────────────────

    def get_etf_list(self) -> pd.DataFrame:
        logger.warning("BigQuant 不支持ETF列表")
        return pd.DataFrame()

    def get_etf_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        return self.get_index_daily(symbol, start_date, end_date)

    def get_fund_nav(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持基金净值")
        return pd.DataFrame()

    def get_convert_bond_list(self) -> pd.DataFrame:
        logger.warning("BigQuant 不支持可转债列表")
        return pd.DataFrame()

    def get_convert_bond_hist(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        return self.get_stock_daily(symbol, start_date, end_date)

    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame:
        logger.warning("BigQuant 不支持基金持仓")
        return pd.DataFrame()

    def get_lof_list(self) -> pd.DataFrame:
        logger.warning("BigQuant 不支持LOF列表")
        return pd.DataFrame()

    # ── 宏观扩展 ──────────────────────────────────────────────────────────────

    def get_cpi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持CPI")
        return pd.DataFrame()

    def get_ppi_data(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持PPI")
        return pd.DataFrame()

    def get_pmi_index(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持PMI")
        return pd.DataFrame()

    def get_m2_supply(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持M2")
        return pd.DataFrame()

    def get_gdp(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持GDP")
        return pd.DataFrame()

    def get_gold_price(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持黄金价格")
        return pd.DataFrame()

    def get_crude_oil(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持原油价格")
        return pd.DataFrame()

    def get_shibor_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持Shibor")
        return pd.DataFrame()

    def get_social_financing(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持社融")
        return pd.DataFrame()

    def get_foreign_trade(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持外贸数据")
        return pd.DataFrame()

    def get_currency_exchange_rate(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持汇率数据")
        return pd.DataFrame()

    def get_macro_series(self, indicators: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持宏观指标")
        return pd.DataFrame()

    # ── 股东深度 ───────────────────────────────────────────────────────────────

    def get_top_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持前十大股东")
        return pd.DataFrame()

    def get_top10_float_shareholders(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持前十大流通股东")
        return pd.DataFrame()

    def get_institution_holdings(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持机构持仓")
        return pd.DataFrame()

    def get_shareholder_changes(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        logger.warning("BigQuant 不支持股东增减持")
        return pd.DataFrame()
