"""shareholder 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`：`(source, start, end, symbols, adjust)`。

本域 5 张表里，2 张实现：institution_holdings、shareholder_changes——都不是
旧 adapter AKShareAdapter 类方法本身用的端点（那些是东方财富 `_em`，被拦截），
而是研究 akshare 包本身找到的、真实验证可用的新浪/同花顺端点，用来补上
`_tushare_shareholder.py` 里因为端点真实性存疑（institution_holdings）或
旧 adapter 有 bug（shareholder_changes）而放弃实现的两张表。shareholder、
top10_float_shareholders、top_shareholders 三张旧 adapter 全部走
`_em` 端点，未实现。

真实 API 验证（2026-08-04，真实网络调用）：

- institution_holdings：`ak.stock_fund_stock_holder(symbol="000001")`
  （`vip.stock.finance.sina.com.cn`，真正的新浪财经站点，函数名带
  "fund_stock_holder" 容易误认为跟基金相关，实际是"基金持有某只个股"的
  反向视角，符合 institution_holdings 语义）。真实返回 993 行，列
  ["基金名称","基金代码","持仓数量","占流通股比例","持股市值","占净值比例",
  "截止日期"]。
- shareholder_changes：`ak.stock_shareholder_change_ths(symbol="000001")`
  （同花顺 10jqka.com.cn）。真实返回 20 行，列
  ["公告日期","变动股东","变动数量","交易均价","剩余股份总数","变动期间",
  "变动途径"]——"变动数量"/"剩余股份总数" 是中文复合字符串（如
  "增持25.00万"、"25.47万"），需要解析方向前缀（增持/减持）和"万"单位
  换算，不是简单改列名，本文件里的解析逻辑基于对这批真实返回样本的观察，
  没有覆盖全部可能出现的文本变体（比如是否存在"万手"这类罕见单位），有
  解析不出的行会落成 NaN，不是静默取错值。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_CHANGE_RE = re.compile(r"(增持|减持)?\s*([\d.]+)\s*(万)?")


def _parse_change_amount(text: Any) -> float | None:
    """"增持25.00万" -> 250000.0；"减持4718.00" -> -4718.0；"未披露" ->
    None。方向前缀决定符号，"万" 后缀 *10000，没有可识别数字的原样返回
    None（不猜测）。"""
    if text is None:
        return None
    s = str(text).strip()
    m = _CHANGE_RE.match(s)
    if not m or not m.group(2):
        return None
    value = float(m.group(2))
    if m.group(3) == "万":
        value *= 10000
    if m.group(1) == "减持":
        value = -value
    return value


def _parse_plain_amount(text: Any) -> float | None:
    """"25.47万" -> 254700.0（无方向前缀的场景，如"剩余股份总数"）。"""
    if text is None:
        return None
    s = str(text).strip()
    m = _CHANGE_RE.match(s)
    if not m or not m.group(2):
        return None
    value = float(m.group(2))
    if m.group(3) == "万":
        value *= 10000
    return value


def _fetch_institution_holdings(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame()

    def _fetch_one(symbol: str) -> Any | None:
        code = symbol.split(".", maxsplit=1)[0]
        raw = ak.stock_fund_stock_holder(symbol=code)
        if raw is None or raw.empty:
            return None
        raw = raw.copy()
        raw["symbol"] = symbol
        return raw

    frames = collect_per_symbol(symbols, _fetch_one, table="institution_holding")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {
        "基金代码": "institution_code",
        "基金名称": "institution_name",
        "持仓数量": "holding_shares",
        "占流通股比例": "holding_ratio",
        "截止日期": "report_date",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["holding_shares"] = pd.to_numeric(df["holding_shares"], errors="coerce")
    df["holding_ratio"] = pd.to_numeric(df["holding_ratio"], errors="coerce")
    df["change"] = pd.NA  # 该端点不提供环比变化，已知缺口
    df["_source"] = "akshare_sina"
    keep = ["symbol", "report_date", "institution_code", "institution_name", "holding_shares", "holding_ratio", "change", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_shareholder_changes(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame()

    def _fetch_one(symbol: str) -> Any | None:
        code = symbol.split(".", maxsplit=1)[0]
        raw = ak.stock_shareholder_change_ths(symbol=code)
        if raw is None or raw.empty:
            return None
        raw = raw.copy()
        raw["symbol"] = symbol
        return raw

    frames = collect_per_symbol(symbols, _fetch_one, table="shareholder_change")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {"公告日期": "announce_date", "变动股东": "shareholder", "变动途径": "change_reason"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["announce_date"] = pd.to_datetime(df["announce_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if "变动数量" in df.columns:
        df["change_shares"] = df["变动数量"].apply(_parse_change_amount)
    if "剩余股份总数" in df.columns:
        df["after_shares"] = df["剩余股份总数"].apply(_parse_plain_amount)
    df["change_ratio"] = pd.NA  # 该端点不直接提供占比，已知缺口
    df["_source"] = "akshare_ths"
    keep = ["symbol", "announce_date", "shareholder", "change_shares", "change_ratio", "change_reason", "after_shares", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


FETCHERS = {
    "institution_holdings": _fetch_institution_holdings,
    "shareholder_changes": _fetch_shareholder_changes,
}
