"""index_industry 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py::AKShareSinaSource.fetch() 按表名分发到
这里的 FETCHERS 字典。

沙箱网络约束（2026-08-04 真实验证）：出口代理不放行东方财富的实时行情推送
`push2his.eastmoney.com`（与 market_data/financial 两个域独立验证的结论一致），
但东方财富"数据中心" `datacenter-web.eastmoney.com` 系列统计接口（本会话在
trading_event 域验证过 stock_lhb_detail_em/stock_dzjy_sctj/stock_dzjy_mrmx）
是可以访问的——两者是不同主机。本文件仍然优先选新浪等更轻量的端点，只在
没有替代时才考虑东方财富数据中心接口。

旧 adapter（akshare_adapter.py）的 get_index_daily() 对指数代码按前缀分流：
000/399 开头走东方财富 `stock_zh_index_daily_em`，其余走新浪
`stock_zh_index_daily`。本文件**不照搬这个分流**——真实调用验证新浪端点
`ak.stock_zh_index_daily(symbol="sh000001")` 本身就能拿到上证指数数据（不需要
东方财富），比旧代码的双源分流更简单、更可信，本文件统一走新浪。

真实 API 验证（本会话，2026-08-04）：
- index_daily：真实调用验证 `ak.stock_zh_index_daily(symbol="sh000001")`，
  返回 8696 行，列为 date/open/high/low/close/volume（**没有 amount**，
  新浪该端点本身不提供成交额，留空——已知缺口，不是遗漏）。
- index_components：真实调用验证 `ak.index_stock_cons(symbol="000300")`
  （沪深300成分股），返回 300 行，真实列是"品种代码"/"品种名称"/"纳入日期"
  （不是旧 adapter 假设的通用"代码"/"symbol"关键字匹配，是这三个具体中文
  列名）。该接口只返回"当前"成分股，不是按日期查历史，date 列用请求时的
  end 参数填充（与 index_weight 的按日快照语义不同，是已知的语义近似）。

跳过的表（index_minute/index_monthly/index_spot/index_weekly/industry/
industry_daily）：旧 adapter 对应实现全部依赖东方财富数据中心
（stock_zh_index_spot_em/index_zh_a_hist_min_em）、同花顺
（stock_board_industry_name_ths/stock_board_industry_index_ths，还套了一层
`call_akshare_in_subprocess` 子进程隔离，暗示历史上这条路径本身就不稳定）或
巨潮资讯（stock_profile_cninfo）——这些端点本轮没有安排真实调用验证（验证
预算已优先给 trading_event 域的东方财富数据中心接口），且 industry_daily/
industry 的模糊名称匹配逻辑较复杂，贸然翻译容易引入未经验证的行为。tushare
侧已完整覆盖这 9 张表（见 _tushare_index_industry.py），akshare 侧本文件只
补 tushare 之外没有验证优势的两张。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_INDEX_DAILY_COLUMNS = [
    "index_code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "_source",
]
_INDEX_COMPONENTS_COLUMNS = ["index_code", "date", "symbol", "_source"]


def _split_index_symbol(symbol: str) -> str:
    """ "000001.SH" -> "sh000001"；"399006.SZ" -> "sz399006"。"""
    code, _, exchange = symbol.partition(".")
    return f"{exchange.lower()}{code}"


def _guess_exchange_suffix(code: str) -> str:
    """6 位裸代码猜交易所后缀：6 开头沪市，其余深市（与
    data/sources/akshare.py::_split_symbol 的反向逻辑一致，A 股场景下
    足够，不含北交所——index_stock_cons 的沪深指数成分股不含北交所股票）。
    """
    return "SH" if code.startswith("6") else "SZ"


def _fetch_index_daily(
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04，sh000001）。走新浪 `ak.stock_zh_index_daily`，
    不需要东方财富。amount 该端点不提供，留空。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame(columns=_INDEX_DAILY_COLUMNS)

    def _fetch_one(symbol: str) -> Any | None:
        raw = ak.stock_zh_index_daily(symbol=_split_index_symbol(symbol))
        if raw is None or raw.empty:
            return None
        raw = raw.copy()
        raw["index_code"] = symbol
        return raw

    frames = collect_per_symbol(symbols, _fetch_one, table="index_daily")
    if not frames:
        return pd.DataFrame(columns=_INDEX_DAILY_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    df["amount"] = pd.NA
    df["_source"] = "akshare_sina"
    return df[_INDEX_DAILY_COLUMNS]


def _fetch_index_components(
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04，000300 沪深300）。`ak.index_stock_cons` 只返回
    当前成分股，不是按日期查历史；date 列用 end（或 start）参数填充，代表
    "取数时刻的成分股名单"，不是该指数在历史某天的真实成分股快照——已知的
    语义近似，与 tushare 侧 index_weight 端点（真正按日期查询）不同。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame(columns=_INDEX_COMPONENTS_COLUMNS)
    as_of = end or start

    def _fetch_one(symbol: str) -> Any | None:
        code = symbol.partition(".")[0]
        raw = ak.index_stock_cons(symbol=code)
        if raw is None or raw.empty:
            return None
        codes = raw["品种代码"].astype(str).tolist()
        cons_symbols = [f"{c}.{_guess_exchange_suffix(c)}" for c in codes]
        return pd.DataFrame(
            {
                "index_code": symbol,
                "date": as_of,
                "symbol": cons_symbols,
            }
        )

    frames = collect_per_symbol(symbols, _fetch_one, table="index_components")
    if not frames:
        return pd.DataFrame(columns=_INDEX_COMPONENTS_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df["_source"] = "akshare"
    return df[_INDEX_COMPONENTS_COLUMNS]


FETCHERS: dict[str, Any] = {
    "index_daily": _fetch_index_daily,
    "index_components": _fetch_index_components,
}
