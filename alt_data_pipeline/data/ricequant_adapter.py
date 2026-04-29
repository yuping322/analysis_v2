"""RiceQuant (米筐) 数据源实现

通过 JS CLI 调用 RiceQuant Notebook 获取数据。
需要先配置 RiceQuant session 才能使用。

使用方法:
    from analysis_v2.data import RiceQuantDataSource
    ds = RiceQuantDataSource()
    df = ds.get_index_components("000300.XSHG")

环境变量:
    ANALYSIS_RICEQUANT_CLI_PATH    # ricequant_data_cli.js 路径
    ANALYSIS_RICEQUANT_NOTEBOOK_URL  # Notebook URL (可选)
"""

import json
import logging
import subprocess
import os
from typing import Optional, List, Dict

import pandas as pd

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
)

logger = logging.getLogger(__name__)


def _get_cli_path() -> str:
    """获取 CLI 脚本路径"""
    # 直接从环境变量读取，不走 get_env 的前缀逻辑
    cli_path = os.environ.get("ANALYSIS_RICEQUANT_CLI_PATH", "")

    if cli_path and os.path.exists(cli_path):
        return cli_path

    # 尝试从 skill 目录推断
    skill_dir = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)
    ))))
    default_cli = os.path.join(skill_dir, "ricequant_strategy", "data_source", "ricequant_data_cli.js")
    if os.path.exists(default_cli):
        return default_cli

    raise FileNotFoundError(
        "RiceQuant CLI 脚本未找到。"
        "请设置 ANALYSIS_RICEQUANT_CLI_PATH 环境变量，"
        "或确保存在 ricequant_strategy/data_source/ricequant_data_cli.js"
    )


def _run_cli(function: str, args: Dict) -> Dict:
    """运行 CLI 并返回结果"""
    cli_path = _get_cli_path()
    # 过滤掉 None 值，避免 JSON 中的 null 在 Notebook 中无法解析
    clean_args = {k: v for k, v in args.items() if v is not None}
    cmd = ["node", cli_path, function, json.dumps(clean_args, ensure_ascii=False)]

    env = os.environ.copy()
    notebook_url = env.get("ANALYSIS_RICEQUANT_NOTEBOOK_URL", "")
    if notebook_url:
        env["RICEQUANT_NOTEBOOK_URL"] = notebook_url

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        if result.returncode != 0:
            logger.error("CLI 执行失败: %s", result.stderr)
            return {"error": result.stderr}

        output = result.stdout.strip()
        if not output:
            return {"error": "无输出"}

        # 解析最后一行 JSON（忽略控制台日志）
        for line in reversed(output.split('\n')):
            line = line.strip()
            if line.startswith('{') or line.startswith('['):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        return {"error": f"无法解析输出: {output[:500]}"}
    except subprocess.TimeoutExpired:
        return {"error": "执行超时"}
    except json.JSONDecodeError as e:
        logger.error("JSON 解析失败: %s, 输出: %s", e, result.stdout[:500])
        return {"error": f"JSON解析失败: {e}"}
    except Exception as e:
        logger.error("CLI 执行异常: %s", e)
        return {"error": str(e)}


class RiceQuantDataSource(AbstractDataSource):
    """RiceQuant (米筐) 数据源实现

    通过 JS CLI 调用 RiceQuant Notebook 环境获取数据。

    支持的数据:
    - 指数成分股: get_index_components
    - 交易日历: get_trading_calendar
    - 日线行情: get_stock_daily, get_index_daily
    - 估值数据: get_valuation
    - 财务指标: get_finance_indicators

    不支持的数据:
    - 分钟级数据
    - 资金流向、北向资金
    - 融资融券
    - 龙虎榜、涨跌停池
    - 宏观数据
    - 股东数据
    - 行业分类
    """

    def __init__(self):
        """初始化适配器"""
        self._available = True
        try:
            cli_path = _get_cli_path()
            logger.info("RiceQuant CLI 路径: %s", cli_path)
        except FileNotFoundError as e:
            logger.warning("%s", e)
            self._available = False

    def is_available(self) -> bool:
        return self._available

    def _require_available(self):
        if not self._available:
            raise RuntimeError(
                "RiceQuant 数据源未初始化。请配置 ANALYSIS_RICEQUANT_CLI_PATH"
            )

    def _call(self, function: str, **kwargs) -> Dict:
        """调用 CLI 并处理结果"""
        result = _run_cli(function, kwargs)

        if "error" in result:
            # RiceQuant 不支持的接口返回 error 且包含"不支持"
            if "不支持" in result.get("error", ""):
                return {"error": result["error"], "unsupported": True}
            # 真正错误
            logger.warning("%s 调用失败: %s", function, result["error"])
            return {"error": result["error"]}

        return result

    def _result_to_df(self, result: Dict, index_col: str = None) -> pd.DataFrame:
        """将 CLI 结果转为 DataFrame"""
        if "error" in result:
            if result.get("unsupported"):
                raise NotImplementedError(result["error"])
            raise ValueError(result["error"])

        data = result.get("data", [])
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        columns = result.get("columns", [])
        if columns and len(columns) == len(df.columns):
            df.columns = columns

        if index_col and index_col in df.columns:
            df[index_col] = pd.to_datetime(df[index_col])
            df = df.set_index(index_col)
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")

        return df

    # ═══════════════════════════════════════════════════════
    # 第一类：行情数据
    # ═══════════════════════════════════════════════════════

    def get_stock_daily(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            self._require_available()
            result = self._call("get_stock_daily_batch",
                symbols=symbol, start_date=start_date, end_date=end_date,
                count=count, adjust=adjust)
            if "error" in result and not result.get("unsupported"):
                logger.error("get_stock_daily_batch failed: %s", result["error"])
                return {s: pd.DataFrame() for s in symbol}
            outputs = {}
            for s, sym_result in result.items():
                if isinstance(sym_result, dict) and "data" in sym_result:
                    outputs[s] = self._result_to_df(sym_result)
                else:
                    outputs[s] = pd.DataFrame()
            return outputs
        self._require_available()
        try:
            args = {"symbol": symbol, "adjust": adjust}
            if count:
                args["count"] = count
            else:
                if start_date:
                    args["start_date"] = start_date
                if end_date:
                    args["end_date"] = end_date
            result = self._call("get_stock_daily", **args)
            return self._result_to_df(result)
        except Exception as e:
            logger.error("get_stock_daily failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_stock_minute(
        self,
        symbol: str,
        date: str,
        freq: MinuteFreq = "5min",
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持分钟级数据")

    def get_call_auction(
        self,
        symbol: str,
        date: str,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持集合竞价数据")

    # ═══════════════════════════════════════════════════════
    # 第二类：估值数据
    # ═══════════════════════════════════════════════════════

    def get_valuation(
        self,
        symbol: str | List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame | Dict[str, pd.DataFrame]:
        if isinstance(symbol, list):
            self._require_available()
            result = self._call("get_valuation_batch",
                symbols=symbol, start_date=start_date, end_date=end_date)
            if "error" in result and not result.get("unsupported"):
                return {s: pd.DataFrame() for s in symbol}
            outputs = {}
            for s, sym_result in result.items():
                if isinstance(sym_result, dict) and "data" in sym_result:
                    outputs[s] = self._result_to_df(sym_result)
                else:
                    outputs[s] = pd.DataFrame()
            return outputs
        self._require_available()
        try:
            result = self._call("get_valuation",
                symbol=symbol, start_date=start_date, end_date=end_date)
            return self._result_to_df(result)
        except Exception as e:
            logger.error("get_valuation failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_index_valuation(
        self,
        index_symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不直接支持指数估值")

    # ═══════════════════════════════════════════════════════
    # 第三类：财务数据
    # ═══════════════════════════════════════════════════════

    def get_financial(
        self,
        symbol: str,
        table: FinancialTable = "income",
        period: ReportPeriod = "quarterly",
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持财务报表查询")

    def get_finance_indicators(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            result = self._call("get_finance_indicators",
                symbol=symbol, start_date=start_date, end_date=end_date)
            return self._result_to_df(result)
        except Exception as e:
            logger.error("get_finance_indicators failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_dividend(
        self,
        symbol: str,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持分红送转数据")

    # ═══════════════════════════════════════════════════════
    # 第四类：指数与行业
    # ═══════════════════════════════════════════════════════

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            args = {"symbol": symbol}
            if count:
                args["count"] = count
            else:
                if start_date:
                    args["start_date"] = start_date
                if end_date:
                    args["end_date"] = end_date

            result = self._call("get_index_daily", **args)
            return self._result_to_df(result)
        except Exception as e:
            logger.error("get_index_daily failed for %s: %s", symbol, e)
            return pd.DataFrame()

    def get_index_components(
        self,
        index_symbol: str,
        date: Optional[str] = None,
    ) -> List[str]:
        self._require_available()
        try:
            result = self._call("get_index_components",
                index_symbol=index_symbol, date=date)
            if "error" in result:
                logger.error("get_index_components failed: %s", result["error"])
                return []
            return result.get("data", [])
        except Exception as e:
            logger.error("get_index_components failed: %s", e)
            return []

    def get_industry_daily(
        self,
        industry_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持行业指数日线")

    def get_industry_list(
        self,
        level: IndustryLevel = "sw_l1",
    ) -> List[str]:
        raise NotImplementedError("RiceQuant 不支持行业列表")

    def get_industry_classification(
        self,
        symbols: List[str],
        level: IndustryLevel = "sw_l1",
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持行业分类")

    # ═══════════════════════════════════════════════════════
    # 第五类：宏观与情绪
    # ═══════════════════════════════════════════════════════

    def get_bond_yield(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持国债收益率")

    def get_market_spot(
        self,
        date: str,
    ) -> pd.DataFrame:
        self._require_available()
        try:
            result = self._call("get_market_spot", date=date)
            return self._result_to_df(result)
        except Exception as e:
            logger.error("get_market_spot failed: %s", e)
            return pd.DataFrame()

    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持资金流向")

    def get_north_money(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持北向资金")

    def get_north_money_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持北向资金持仓")

    def get_analyst_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持分析师预测")

    def get_shareholder_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持股东数据")

    def get_macro_indicator(
        self,
        indicator_type: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持宏观数据")

    # ═══════════════════════════════════════════════════════
    # 第六类：辅助数据
    # ═══════════════════════════════════════════════════════

    def get_trading_calendar(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DatetimeIndex:
        self._require_available()
        try:
            args = {}
            if count:
                args["count"] = count
            else:
                if start_date:
                    args["start_date"] = start_date
                if end_date:
                    args["end_date"] = end_date

            result = self._call("get_trading_calendar", **args)
            if "error" in result:
                logger.error("get_trading_calendar failed: %s", result["error"])
                return pd.DatetimeIndex([])

            dates = result.get("data", [])
            return pd.DatetimeIndex(sorted(dates))
        except Exception as e:
            logger.error("get_trading_calendar failed: %s", e)
            return pd.DatetimeIndex([])

    def get_stock_info(
        self,
        symbol: str,
    ) -> Dict:
        self._require_available()
        try:
            result = self._call("get_stock_info", symbol=symbol)
            if "error" in result:
                logger.error("get_stock_info failed: %s", result["error"])
                return {}
            return result.get("data", {})
        except Exception as e:
            logger.error("get_stock_info failed: %s", e)
            return {}

    def get_ah_premium(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持AH股溢价")

    def get_margin_trading(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持融资融券")

    # ═══════════════════════════════════════════════════════
    # 第七类：交易事件
    # ═══════════════════════════════════════════════════════

    def get_dragon_tiger_list(self, date: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持龙虎榜")

    def get_dragon_tiger_summary(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持龙虎榜")

    def get_limit_up_pool(self, date: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持涨停池")

    def get_limit_down_pool(self, date: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持跌停池")

    def get_limit_stats(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持涨跌停统计")

    def get_limit_list(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持涨跌停历史")

    def get_block_deal(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持大宗交易")

    def get_block_deal_summary(self, date: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持大宗交易")

    # ═══════════════════════════════════════════════════════
    # 第八类：公司事件
    # ═══════════════════════════════════════════════════════

    def get_equity_pledge(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持股权质押")

    def get_restricted_release(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持限售解禁")

    def get_goodwill_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持商誉数据")

    def get_repurchase_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持回购数据")

    def get_performance_forecast(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持业绩预告")

    def get_performance_express(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持业绩快报")

    def get_institutional_research(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持机构调研")

    # ═══════════════════════════════════════════════════════
    # 第九类：板块与概念
    # ═══════════════════════════════════════════════════════

    def get_concept_list(self) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持概念板块")

    def get_concept_constituents(self, concept_code: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持概念板块")

    def get_stock_industry(self, symbol: str) -> Dict:
        raise NotImplementedError("RiceQuant 不支持个股行业信息")

    def get_name_history(self, symbol: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持股票更名历史")

    def get_st_stocks(self) -> List[str]:
        raise NotImplementedError("RiceQuant 不支持ST股票列表")

    # ═══════════════════════════════════════════════════════
    # 第十类：基金与可转债
    # ═══════════════════════════════════════════════════════

    def get_etf_list(self) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持ETF列表")

    def get_etf_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持ETF历史行情")

    def get_fund_nav(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持基金净值")

    def get_convert_bond_list(self) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持可转债列表")

    def get_convert_bond_hist(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持可转债历史行情")

    def get_fund_portfolio(self, fund_code: str) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持基金持仓")

    def get_lof_list(self) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持LOF列表")

    # ═══════════════════════════════════════════════════════
    # 第十一类：宏观扩展
    # ═══════════════════════════════════════════════════════

    def get_cpi_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持CPI数据")

    def get_ppi_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持PPI数据")

    def get_pmi_index(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持PMI数据")

    def get_m2_supply(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持M2数据")

    def get_gdp(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持GDP数据")

    def get_gold_price(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持黄金价格")

    def get_crude_oil(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持原油价格")

    def get_shibor_rate(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持Shibor利率")

    def get_social_financing(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持社会融资规模")

    def get_foreign_trade(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持外贸数据")

    def get_currency_exchange_rate(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持汇率数据")

    def get_macro_series(
        self,
        indicators: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持宏观指标")

    # ═══════════════════════════════════════════════════════
    # 第十二类：股东深度
    # ═══════════════════════════════════════════════════════

    def get_top_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持前十大股东")

    def get_top10_float_shareholders(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持前十大流通股东")

    def get_institution_holdings(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持机构持仓")

    def get_shareholder_changes(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError("RiceQuant 不支持股东增减持")