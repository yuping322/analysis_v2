#!/usr/bin/env python3
"""
全面数据源接口测试脚本

测试所有数据源的所有接口，输出：
1. 响应时间
2. 返回字段检查
3. 失败原因分类（未实现/网络错误/API变更/Token过期/空数据）
4. 二维表MD格式汇总
5. 每次运行输出发现的问题

运行方式:
    python scripts/test_all_data_sources.py

输出:
    - 控制台详细输出
    - test_all_sources_report_{timestamp}.md 报告文件
"""

import time
import sys
import os
import signal
import inspect
from datetime import datetime
from typing import Optional, List, Dict, Tuple, Any, Callable
from dataclasses import dataclass, field
from enum import Enum

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd


class FailureType(Enum):
    """失败类型枚举"""
    OK = "OK"
    EMPTY = "EMPTY"
    NOT_IMPLEMENTED = "NOT_IMPL"
    NETWORK_ERROR = "NETWORK"
    API_ERROR = "API_ERROR"
    TOKEN_EXPIRED = "TOKEN"
    TIMEOUT = "TIMEOUT"
    UNKNOWN = "UNKNOWN"


@dataclass
class TestResult:
    """单个接口测试结果"""
    interface: str
    data_source: str
    status: FailureType = FailureType.UNKNOWN
    rows: int = 0
    cols: int = 0
    response_time: float = 0.0
    fields: List[str] = field(default_factory=list)
    error_message: str = ""
    suggestion: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "interface": self.interface,
            "data_source": self.data_source,
            "status": self.status.value,
            "rows": self.rows,
            "cols": self.cols,
            "response_time": f"{self.response_time:.3f}s",
            "fields": self.fields[:5] if self.fields else [],
            "error_message": self.error_message[:100] if self.error_message else "",
            "suggestion": self.suggestion,
        }


@dataclass
class IssueReport:
    """问题报告"""
    interface: str
    data_source: str
    issue_type: str
    description: str
    suggestion: str


class TimeoutError(Exception):
    """自定义超时异常"""
    pass


class DataSourceTester:
    """数据源测试器基类"""

    def __init__(self, name: str, adapter: Any):
        self.name = name
        self.adapter = adapter
        self._test_args_cache = {}  # 缓存每个接口的测试参数

    def is_available(self) -> bool:
        """检查数据源是否可用"""
        try:
            return getattr(self.adapter, 'is_available', lambda: True)()
        except Exception:
            return False

    def _get_valid_args(self, method: Callable, method_name: str) -> Dict[str, Any]:
        """获取方法的有效参数，使用inspect自动检测"""
        if method_name in self._test_args_cache:
            return self._test_args_cache[method_name]

        # 使用inspect获取函数签名
        try:
            sig = inspect.signature(method)
            valid_params = set(sig.parameters.keys())
        except (ValueError, TypeError):
            # 如果无法获取签名，使用常见的默认参数
            valid_params = {'symbol', 'start_date', 'end_date', 'count', 'date'}

        # 根据方法名提供合理的测试参数
        test_args = {}

        # 股票相关
        if 'stock_daily' in method_name and 'batch' not in method_name:
            test_args = {'symbol': '000001.XSHE', 'count': 10}
        elif 'stock_daily_batch' in method_name:
            test_args = {'symbols': ['000001.XSHE'], 'count': 10}
        elif 'stock_minute' in method_name:
            test_args = {'symbol': '000001.XSHE', 'date': '2024-01-02', 'freq': '5min'}
        elif 'call_auction' in method_name:
            test_args = {'symbol': '000001.XSHE', 'date': '2024-01-02'}

        # 估值相关
        elif 'valuation' in method_name and 'batch' not in method_name and 'index' not in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'valuation_batch' in method_name:
            test_args = {'symbols': ['000001.XSHE']}
        elif 'index_valuation' in method_name:
            test_args = {'index_symbol': '000300.XSHG'}

        # 财务相关
        elif 'financial' in method_name:
            test_args = {'symbol': '000001.XSHE', 'table': 'income'}
        elif 'finance_indicators' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'dividend' in method_name:
            test_args = {'symbol': '000001.XSHE'}

        # 指数相关
        elif 'index_daily' in method_name:
            test_args = {'symbol': '000300.XSHG', 'count': 10}
        elif 'index_components' in method_name:
            test_args = {'index_symbol': '000300.XSHG', 'date': '2024-01-02'}

        # 行业相关
        elif 'industry_daily' in method_name:
            test_args = {'industry_name': '银行'}
        elif 'industry_list' in method_name:
            test_args = {'level': 'sw_l1'}
        elif 'industry_classification' in method_name:
            test_args = {'symbols': ['000001.XSHE']}

        # 宏观与情绪
        elif 'bond_yield' in method_name:
            test_args = {}
        elif 'market_spot' in method_name:
            test_args = {'date': '2024-01-02'}
        elif 'money_flow' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'north_money' in method_name and 'holdings' not in method_name:
            test_args = {}
        elif 'north_money_holdings' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'analyst_forecast' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'shareholder_data' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'macro_indicator' in method_name:
            test_args = {'indicator_type': 'gdp'}

        # 辅助数据
        elif 'trading_calendar' in method_name:
            test_args = {}
        elif 'stock_info' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'ah_premium' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'margin_trading' in method_name:
            test_args = {'symbol': '000001.XSHE'}

        # 交易事件
        elif 'dragon_tiger_list' in method_name:
            test_args = {'date': '2024-01-02'}
        elif 'dragon_tiger_summary' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'limit_up_pool' in method_name:
            test_args = {'date': '2024-01-02'}
        elif 'limit_down_pool' in method_name:
            test_args = {'date': '2024-01-15'}
        elif 'limit_stats' in method_name:
            test_args = {}
        elif 'limit_list' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'block_deal' in method_name and 'summary' not in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'block_deal_summary' in method_name:
            test_args = {'date': '2024-01-02'}

        # 公司事件
        elif 'equity_pledge' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'restricted_release' in method_name:
            test_args = {}
        elif 'goodwill_data' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'repurchase_data' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'performance_forecast' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'performance_express' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'institutional_research' in method_name:
            test_args = {'symbol': '000001.XSHE'}

        # 板块与概念
        elif 'concept_list' in method_name:
            test_args = {}
        elif 'concept_constituents' in method_name:
            test_args = {'concept_code': 'BK0001'}
        elif 'stock_industry' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'name_history' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'st_stocks' in method_name:
            test_args = {}

        # 基金相关
        elif 'etf_list' in method_name:
            test_args = {}
        elif 'etf_hist' in method_name:
            test_args = {'symbol': '159919.XSHE'}
        elif 'fund_nav' in method_name:
            test_args = {'symbol': '000001.OF'}
        elif 'convert_bond_list' in method_name:
            test_args = {}
        elif 'convert_bond_hist' in method_name:
            test_args = {'symbol': '113009.XSHG'}
        elif 'fund_portfolio' in method_name:
            test_args = {'fund_code': '000001.OF'}
        elif 'lof_list' in method_name:
            test_args = {}

        # 宏观扩展
        elif 'cpi_data' in method_name:
            test_args = {}
        elif 'ppi_data' in method_name:
            test_args = {}
        elif 'pmi_index' in method_name:
            test_args = {}
        elif 'm2_supply' in method_name:
            test_args = {}
        elif 'gdp' in method_name:
            test_args = {}
        elif 'gold_price' in method_name:
            test_args = {}
        elif 'crude_oil' in method_name:
            test_args = {}
        elif 'shibor_rate' in method_name:
            test_args = {}
        elif 'social_financing' in method_name:
            test_args = {}
        elif 'foreign_trade' in method_name:
            test_args = {}
        elif 'currency_exchange_rate' in method_name:
            test_args = {}
        elif 'macro_series' in method_name:
            test_args = {'indicators': ['gdp']}

        # 股东深度
        elif 'top_shareholders' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'top10_float_shareholders' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'institution_holdings' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        elif 'shareholder_changes' in method_name:
            test_args = {'symbol': '000001.XSHE'}
        else:
            test_args = {'symbol': '000001.XSHE'}

        # 只保留有效参数
        valid_args = {k: v for k, v in test_args.items() if k in valid_params}
        self._test_args_cache[method_name] = valid_args
        return valid_args

    def test_interface(self, method_name: str, timeout: float = 30.0) -> TestResult:
        """测试单个接口"""
        result = TestResult(interface=method_name, data_source=self.name)

        if not hasattr(self.adapter, method_name):
            result.status = FailureType.NOT_IMPLEMENTED
            result.error_message = "方法不存在"
            result.suggestion = "该接口未在适配器中实现"
            return result

        method = getattr(self.adapter, method_name)
        args = self._get_valid_args(method, method_name)

        start_time = time.time()
        try:
            def timeout_handler(signum, frame):
                raise TimeoutError(f"接口调用超时 ({timeout}s)")

            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(timeout))

            try:
                response = method(**args)
            finally:
                signal.alarm(0)

            result.response_time = time.time() - start_time

            if isinstance(response, pd.DataFrame):
                result.rows = len(response)
                result.cols = len(response.columns)
                result.fields = list(response.columns)
                if response.empty:
                    result.status = FailureType.EMPTY
                    result.suggestion = "返回空数据，可能是API无返回或Token过期"
                else:
                    result.status = FailureType.OK
            elif isinstance(response, list):
                result.rows = len(response)
                if len(response) == 0:
                    result.status = FailureType.EMPTY
                    result.suggestion = "返回空列表"
                else:
                    result.status = FailureType.OK
            elif isinstance(response, dict):
                result.rows = len(response)
                if len(response) == 0:
                    result.status = FailureType.EMPTY
                    result.suggestion = "返回空字典"
                else:
                    result.status = FailureType.OK
            elif isinstance(response, pd.DatetimeIndex):
                result.rows = len(response)
                if len(response) == 0:
                    result.status = FailureType.EMPTY
                else:
                    result.status = FailureType.OK
            elif response is None:
                result.status = FailureType.EMPTY
                result.error_message = "返回 None"
            else:
                result.status = FailureType.UNKNOWN
                result.error_message = f"未知返回类型: {type(response)}"

        except NotImplementedError as e:
            result.status = FailureType.NOT_IMPLEMENTED
            result.response_time = time.time() - start_time
            result.error_message = str(e)
            result.suggestion = "该接口未实现"
        except TimeoutError as e:
            result.status = FailureType.TIMEOUT
            result.response_time = time.time() - start_time
            result.error_message = str(e)
            result.suggestion = "接口调用超时，可能网络缓慢或服务端繁忙"
        except ConnectionError as e:
            result.status = FailureType.NETWORK_ERROR
            result.response_time = time.time() - start_time
            result.error_message = str(e)
            result.suggestion = "网络连接错误"
        except OSError as e:
            result.status = FailureType.NETWORK_ERROR
            result.response_time = time.time() - start_time
            result.error_message = str(e)
            result.suggestion = "网络/Socket错误"
        except (KeyError, ValueError, TypeError, IndexError) as e:
            result.status = FailureType.API_ERROR
            result.response_time = time.time() - start_time
            result.error_message = f"{type(e).__name__}: {str(e)[:80]}"
            result.suggestion = "API参数错误或返回格式变更"
        except AttributeError as e:
            result.status = FailureType.API_ERROR
            result.response_time = time.time() - start_time
            result.error_message = f"AttributeError: {str(e)[:80]}"
            result.suggestion = "API返回格式变更，列名或属性不存在"
        except Exception as e:
            error_msg = str(e)
            result.response_time = time.time() - start_time

            if any(keyword in error_msg.lower() for keyword in ['token', '权限', 'permission', 'unauthorized', '积分', '权限不足']):
                result.status = FailureType.TOKEN_EXPIRED
                result.error_message = error_msg[:100]
                result.suggestion = "Token过期或权限不足，请更新Token"
            elif 'NoneType' in error_msg and 'None' in error_msg:
                result.status = FailureType.API_ERROR
                result.error_message = error_msg[:100]
                result.suggestion = "API返回None值，可能是数据不存在"
            else:
                result.status = FailureType.UNKNOWN
                result.error_message = f"{type(e).__name__}: {error_msg[:100]}"
                result.suggestion = f"未知错误: {type(e).__name__}"

        return result


def load_data_sources() -> Dict[str, DataSourceTester]:
    """加载所有数据源"""
    testers = {}

    try:
        from analysis_v2.data.akshare_adapter import AKShareDataSource
        testers['AKShare'] = DataSourceTester('AKShare', AKShareDataSource())
        print("  ✅ AKShare loaded")
    except ImportError as e:
        print(f"  ❌ AKShare not available: {e}")

    try:
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
        testers['EastMoney'] = DataSourceTester('EastMoney', EastMoneyDataSource())
        print("  ✅ EastMoney loaded")
    except ImportError as e:
        print(f"  ❌ EastMoney not available: {e}")

    try:
        from analysis_v2.data.baostock_adapter import BaoStockDataSource
        testers['BaoStock'] = DataSourceTester('BaoStock', BaoStockDataSource())
        print("  ✅ BaoStock loaded")
    except ImportError as e:
        print(f"  ❌ BaoStock not available: {e}")

    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource
        testers['Tushare'] = DataSourceTester('Tushare', TushareDataSource())
        print("  ✅ Tushare loaded")
    except ImportError as e:
        print(f"  ❌ Tushare not available: {e}")

    try:
        from analysis_v2.data.efinance_adapter import EFinanceDataSource
        testers['EFinance'] = DataSourceTester('EFinance', EFinanceDataSource())
        print("  ✅ EFinance loaded")
    except ImportError as e:
        print(f"  ❌ EFinance not available: {e}")

    try:
        from analysis_v2.data.lixinger_adapter import LixingerDataSource
        testers['Lixinger'] = DataSourceTester('Lixinger', LixingerDataSource())
        print("  ✅ Lixinger loaded")
    except ImportError as e:
        print(f"  ❌ Lixinger not available: {e}")

    return testers


def get_all_interfaces() -> List[str]:
    """获取所有接口列表"""
    try:
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        interfaces = sorted([m for m in dir(AbstractDataSource)
                            if m.startswith('get_') and not m.startswith('__')])
        return interfaces
    except ImportError:
        return [
            'get_stock_daily', 'get_stock_daily_batch', 'get_stock_minute', 'get_call_auction',
            'get_valuation', 'get_valuation_batch', 'get_index_valuation',
            'get_financial', 'get_finance_indicators', 'get_dividend',
            'get_index_daily', 'get_index_components', 'get_industry_daily', 'get_industry_list', 'get_industry_classification',
            'get_bond_yield', 'get_market_spot', 'get_money_flow', 'get_north_money', 'get_north_money_holdings',
            'get_analyst_forecast', 'get_shareholder_data', 'get_macro_indicator',
            'get_trading_calendar', 'get_stock_info', 'get_ah_premium', 'get_margin_trading',
            'get_dragon_tiger_list', 'get_dragon_tiger_summary', 'get_limit_up_pool', 'get_limit_down_pool',
            'get_limit_stats', 'get_limit_list', 'get_block_deal', 'get_block_deal_summary',
            'get_equity_pledge', 'get_restricted_release', 'get_goodwill_data', 'get_repurchase_data',
            'get_performance_forecast', 'get_performance_express', 'get_institutional_research',
            'get_concept_list', 'get_concept_constituents', 'get_stock_industry', 'get_name_history', 'get_st_stocks',
            'get_etf_list', 'get_etf_hist', 'get_fund_nav', 'get_convert_bond_list', 'get_convert_bond_hist',
            'get_fund_portfolio', 'get_lof_list',
            'get_cpi_data', 'get_ppi_data', 'get_pmi_index', 'get_m2_supply', 'get_gdp',
            'get_gold_price', 'get_crude_oil', 'get_shibor_rate', 'get_social_financing',
            'get_foreign_trade', 'get_currency_exchange_rate', 'get_macro_series',
            'get_top_shareholders', 'get_top10_float_shareholders', 'get_institution_holdings', 'get_shareholder_changes',
        ]


def run_tests(testers: Dict[str, DataSourceTester], interfaces: List[str]) -> Tuple[List[TestResult], List[IssueReport]]:
    """运行所有测试"""
    all_results = []
    all_issues = []

    for ds_name, tester in testers.items():
        print(f"\n{'='*60}")
        print(f"Testing {ds_name}...")
        print(f"{'='*60}")

        for interface in interfaces:
            print(f"  Testing {interface}...", end=" ", flush=True)
            result = tester.test_interface(interface, timeout=30.0)
            all_results.append(result)

            if result.status == FailureType.OK:
                print(f"✅ {result.rows}r/{result.cols}c ({result.response_time:.2f}s)")
            elif result.status == FailureType.EMPTY:
                print(f"⚠️  EMPTY")
            elif result.status == FailureType.NOT_IMPLEMENTED:
                print(f"🚫 NOT_IMPL")
            elif result.status == FailureType.TOKEN_EXPIRED:
                print(f"🔑 TOKEN_EXPIRED")
            elif result.status == FailureType.API_ERROR:
                print(f"❌ API_ERROR")
            elif result.status == FailureType.NETWORK_ERROR:
                print(f"🌐 NETWORK_ERROR")
            elif result.status == FailureType.TIMEOUT:
                print(f"⏱️  TIMEOUT")
            else:
                print(f"❓ {result.status.value}")

            if result.status in [FailureType.API_ERROR, FailureType.NETWORK_ERROR,
                                 FailureType.TOKEN_EXPIRED, FailureType.TIMEOUT]:
                issue = IssueReport(
                    interface=result.interface,
                    data_source=result.data_source,
                    issue_type=result.status.value,
                    description=result.error_message,
                    suggestion=result.suggestion
                )
                all_issues.append(issue)

    return all_results, all_issues


def generate_markdown_report(results: List[TestResult], issues: List[IssueReport],
                             timestamp: str) -> str:
    """生成 Markdown 格式报告"""

    data_sources = sorted(set(r.data_source for r in results))
    interfaces = sorted(set(r.interface for r in results))

    report = "# 数据源接口测试报告\n\n"
    report += f"**测试时间**: {timestamp}\n"
    report += f"**测试接口数**: {len(interfaces)}\n"
    report += f"**测试数据源数**: {len(data_sources)}\n\n"

    # 按状态统计
    report += "## 一、按数据源统计\n\n"
    report += "| 数据源 | OK | EMPTY | NOT_IMPL | API_ERROR | NETWORK | TOKEN | TIMEOUT | 总计 |\n"
    report += "|--------|-----|-------|----------|-----------|---------|-------|---------|------|\n"

    for ds in data_sources:
        ds_results = [r for r in results if r.data_source == ds]
        ok = len([r for r in ds_results if r.status == FailureType.OK])
        empty = len([r for r in ds_results if r.status == FailureType.EMPTY])
        not_impl = len([r for r in ds_results if r.status == FailureType.NOT_IMPLEMENTED])
        api_err = len([r for r in ds_results if r.status == FailureType.API_ERROR])
        net_err = len([r for r in ds_results if r.status == FailureType.NETWORK_ERROR])
        token = len([r for r in ds_results if r.status == FailureType.TOKEN_EXPIRED])
        timeout = len([r for r in ds_results if r.status == FailureType.TIMEOUT])
        total = len(ds_results)
        rate = f"{ok/total*100:.0f}%" if total > 0 else "0%"

        report += f"| {ds} | {ok} | {empty} | {not_impl} | {api_err} | {net_err} | {token} | {timeout} | {total} |\n"

    # 详细二维表
    report += "\n## 二、接口详细结果\n\n"
    report += "| 接口 |" + " | ".join(data_sources) + " |\n"
    report += "|" + "|".join(["---"] * (len(data_sources) + 1)) + "|\n"

    for interface in interfaces:
        row = [interface]
        for ds in data_sources:
            r = next((r for r in results if r.interface == interface and r.data_source == ds), None)
            if r:
                if r.status == FailureType.OK:
                    row.append(f"✅{r.rows}r/{r.cols}c")
                elif r.status == FailureType.EMPTY:
                    row.append("⚠️ EMPTY")
                elif r.status == FailureType.NOT_IMPLEMENTED:
                    row.append("🚫 N/I")
                elif r.status == FailureType.API_ERROR:
                    row.append("❌ API")
                elif r.status == FailureType.NETWORK_ERROR:
                    row.append("🌐 NET")
                elif r.status == FailureType.TOKEN_EXPIRED:
                    row.append("🔑 TOKEN")
                elif r.status == FailureType.TIMEOUT:
                    row.append("⏱️ TIMEOUT")
                else:
                    row.append(f"❓ {r.status.value}")
            else:
                row.append("-")
        report += "| " + " | ".join(row) + " |\n"

    # 问题列表
    if issues:
        report += "\n## 三、发现的问题\n\n"
        report += "| 接口 | 数据源 | 问题类型 | 错误信息 | 建议 |\n"
        report += "|------|--------|----------|---------|------|\n"

        for issue in issues:
            error_short = issue.description[:50] + "..." if len(issue.description) > 50 else issue.description
            report += f"| {issue.interface} | {issue.data_source} | {issue.issue_type} | {error_short} | {issue.suggestion} |\n"

    # Token问题汇总
    token_issues = [i for i in issues if i.issue_type == "TOKEN"]
    if token_issues:
        report += "\n## 四、Token/权限问题汇总\n\n"
        report += "以下接口可能因Token过期或权限不足返回空数据：\n\n"
        for issue in token_issues:
            report += f"- **{issue.interface}** ({issue.data_source}): {issue.description}\n"
        report += "\n建议：检查Token是否过期，或升级数据源权限。\n"

    # API变更问题汇总
    api_issues = [i for i in issues if i.issue_type == "API_ERROR"]
    if api_issues:
        report += "\n## 五、API变更/错误汇总\n\n"
        report += "以下接口可能因API变更而失败：\n\n"
        for issue in api_issues[:30]:  # 限制数量
            report += f"- **{issue.interface}** ({issue.data_source}): {issue.description}\n"
            report += f"  - 建议: {issue.suggestion}\n\n"
        if len(api_issues) > 30:
            report += f"\n... 还有 {len(api_issues) - 30} 个类似问题\n"

    return report


def print_issues_summary(issues: List[IssueReport]):
    """打印问题汇总到控制台"""
    if not issues:
        print("\n✅ 未发现明显问题！")
        return

    print("\n" + "="*60)
    print("问题汇总")
    print("="*60)

    by_type = {}
    for issue in issues:
        if issue.issue_type not in by_type:
            by_type[issue.issue_type] = []
        by_type[issue.issue_type].append(issue)

    for issue_type, type_issues in by_type.items():
        print(f"\n### {issue_type} ({len(type_issues)}个)")
        print("-" * 40)
        for issue in type_issues[:10]:
            print(f"  • {issue.interface} ({issue.data_source})")
            print(f"    错误: {issue.description[:60]}...")
            print(f"    建议: {issue.suggestion}")
        if len(type_issues) > 10:
            print(f"  ... 还有 {len(type_issues) - 10} 个类似问题")

    token_issues = [i for i in issues if i.issue_type == "TOKEN"]
    if token_issues:
        print("\n" + "="*60)
        print("🔑 Token/权限问题")
        print("="*60)
        print("以下接口可能因Token过期返回空数据：")
        for issue in token_issues:
            print(f"  • {issue.interface} ({issue.data_source})")


def main():
    print("="*60)
    print("数据源接口全面测试")
    print("="*60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n加载数据源...")
    testers = load_data_sources()

    if not testers:
        print("❌ 没有可用的数据源！")
        return

    print(f"\n✅ 成功加载 {len(testers)} 个数据源")

    interfaces = get_all_interfaces()
    print(f"测试接口数: {len(interfaces)}")

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    results, issues = run_tests(testers, interfaces)

    print_issues_summary(issues)

    report = generate_markdown_report(results, issues, timestamp)

    report_filename = f"test_all_sources_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'scripts', report_filename)

    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n报告已保存到: {report_path}")

    print("\n" + "="*60)
    print("报告预览 (前3000字符)")
    print("="*60)
    print(report[:3000])
    if len(report) > 3000:
        print(f"\n... (报告共 {len(report)} 字符，已截断)")

    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
