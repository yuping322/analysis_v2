"""financial 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py::AKShareSinaSource.fetch() 按表名分发到
这里的 FETCHERS 字典。

沙箱网络约束（2026-08-04 真实验证，与 market_data 域 P3 阶段一致，见
data/sources/akshare.py 头部注释）：出口代理不放行东方财富
（push2his.eastmoney.com，ProxyError）。本 financial 域大部分 akshare 实现
走的正是东方财富端点（get_valuation → stock_value_em；get_finance_indicators
→ stock_financial_analysis_indicator_em；get_financial 三张报表 →
stock_profit_sheet_by_report_em 等），逐一 curl 确认过 403：

    curl https://push2his.eastmoney.com/...        -> ProxyError（已知，不重试）

get_analyst_forecast 走的是同花顺 basic.10jqka.com.cn（stock_profit_forecast_ths），
真实 curl 验证同样 403，不实现。

只有 dividend 一张表——旧 adapter get_dividend()
（data/akshare_adapter.py:1313）走的是 ak.stock_history_dividend_detail()，
真实源码里的域名是 vip.stock.finance.sina.com.cn（新浪，见该函数所在文件
akshare/stock_fundamental/stock_finance_sina.py）。真实端到端验证
（2026-08-04，600519.SH）：FETCHERS["dividend"] 真实拿到 31 行数据，
symbol/ex_date/cash_dividend/stock_dividend/stock_split 字段全部正确填充。
本文件只实现这一张。

FETCHERS 只有一个 key：dividend。其余 financial 域的表如果 sources_implementing
里带 akshare，本文件里没有对应实现的，就是因为端点被拦截，不是遗漏。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_DIVIDEND_COLUMNS = [
    "symbol",
    "ex_date",
    "cash_dividend",
    "stock_dividend",
    "stock_split",
    "_source",
]


def _split_code(symbol: str) -> str:
    """ "600519.SH" -> "600519"：sina 的 stockid 只要 6 位代码，不带交易所后缀。"""
    return symbol.partition(".")[0]


def _fetch_dividend(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.stock_history_dividend_detail(indicator="分红")。

    对应旧 adapter get_dividend()（data/akshare_adapter.py:1313）的列名映射：
    "除权除息日"/"分红日期"/"日期" → date（sina 该端点实际列名是"除权除息日"），
    "派息"/"每股派息"/"现金股利" → cash_dividend，"送股"/"送股比例" →
    stock_dividend，"转增"/"转增比例" → stock_split。旧 adapter 的 col_map 是
    "多个候选中文列名 → 同一目标列"的宽松匹配（不同 akshare 版本返回的中文表头
    可能变化），这里原样保留这种宽松写法而不是收窄成单一列名，避免因为
    akshare 版本差异导致映射失效。

    ex_date 直接复用 date（旧 adapter 也是这么做的，"除权除息日"本身就是
    schema 要求的 ex_date 语义）。
    """
    import akshare as ak
    import pandas as pd

    col_map = {
        "除权除息日": "date",
        "分红日期": "date",
        "日期": "date",
        "派息": "cash_dividend",
        "每股派息": "cash_dividend",
        "现金股利": "cash_dividend",
        "送股": "stock_dividend",
        "送股比例": "stock_dividend",
        "转增": "stock_split",
        "转增比例": "stock_split",
    }

    def _fetch_one(symbol: str) -> Any | None:
        code = _split_code(symbol)
        raw = ak.stock_history_dividend_detail(symbol=code, indicator="分红")
        if raw is None or raw.empty:
            return None
        raw = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
        keep_cols = [
            c
            for c in ("date", "cash_dividend", "stock_dividend", "stock_split")
            if c in raw.columns
        ]
        if "date" not in keep_cols:
            return None
        raw = raw[keep_cols].copy()
        raw["symbol"] = symbol
        return raw

    frames: list[Any] = collect_per_symbol(symbols, _fetch_one, table="dividend")
    if not frames:
        return pd.DataFrame(columns=_DIVIDEND_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"date": "ex_date"})
    df["ex_date"] = pd.to_datetime(df["ex_date"], errors="coerce")
    df = df.dropna(subset=["ex_date"])
    df["ex_date"] = df["ex_date"].dt.strftime("%Y-%m-%d")
    df["_source"] = "akshare_sina"
    keep = [c for c in _DIVIDEND_COLUMNS if c in df.columns]
    return df[keep]


FETCHERS = {
    "dividend": _fetch_dividend,
}
