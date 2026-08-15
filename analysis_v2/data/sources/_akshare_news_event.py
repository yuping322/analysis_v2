"""news_event 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`：`(source, start, end, symbols, adjust)`，与
`akshare.py::AKShareSinaSource` 的写法一致。

五张表，全部用真实调用验证过：

- `insider_trade`：`ak.stock_inner_trade_xq()`（雪球 xueqiu.com）。Tushare
  完全不支持这张表（见 `_tushare_news_event.py` 头部说明），这是唯一可用
  的源。
- `news_flash`：`ak.stock_info_global_sina()`（新浪财经 7x24，
  finance.sina.com.cn）。旧 adapter 的 `_NEWSFLASH_SOURCES` 还有
  cls/futu/ths/em 四个可选源，本文件只实现了 sina 这一路，cls/futu/ths 的
  列名假设未经验证，标注在函数内注释里。
- `major_contract`（2026-08-05 补）：`ak.stock_zdhtmx_em()`（东方财富）。
  Tushare 侧 `get_major_contract` 是打印"use AKShare"后返回空表的桩函数
  （见 `_tushare_trading_event.py` 头部说明的同类情况），AKShare 是唯一
  可用的源。
- `stock_hot_rank`（2026-08-05 补）：`ak.stock_hot_rank_em()`（东方财富）。
  Tushare 侧 `raise NotImplementedError`，AKShare 是唯一可用的源。
- `stock_news`（2026-08-05 补）：`ak.stock_news_em()`（东方财富）。Tushare
  侧同样 `raise NotImplementedError`。真实调用会触发 pandas 3.0 默认开启
  的 Arrow 字符串后端与 akshare 内部 `\\u3000` 正则转义的不兼容
  （`pyarrow.lib.ArrowInvalid: Invalid regular expression`——这是 akshare
  自己代码里 `str.replace(r"\\u3000", "", regex=True)` 的问题，不是我们
  这边的 bug），函数内用 `pd.option_context("future.infer_string", False)`
  临时关掉这个 pandas 选项绕开，只影响这一次调用，不改全局配置。

**网络复测（2026-08-05）——更正之前"东方财富被代理拦截"的结论**：
`docs/plans/data_v2_migration_plan_20260803.md` P3/P4 之前记录过这批
`_em` 后缀接口连接超时/挂起，判断是这个沙箱出口代理拦截了东方财富域名。
用户要求重新测试后发现：`ak.stock_zh_a_hist`/`ak.stock_hot_rank_em`/
`ak.stock_zdhtmx_em`/`ak.stock_news_em`（配合上面的 pandas 选项绕开）
真实调用全部成功——之前的"代理拦截"结论不成立，更可能是当时测试时机赶上
瞬时网络抖动，不是持续性的策略拦截。如实记录更正，历史记录保留在
`docs/plans/...` 里，不删除。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_INSIDER_TRADE_COLUMNS = [
    "symbol", "trade_date", "trader_name", "relation", "change_shares",
    "change_price", "hold_shares_after", "change_type", "_source",
]
_NEWS_FLASH_COLUMNS = [
    "pub_date", "pub_time", "title", "content", "source", "source_id", "_source",
]


def _to_canonical_symbol(raw: str) -> str | None:
    """"SH688403" / "SZ301608" -> "688403.SH" / "301608.SZ"。雪球接口原生
    返回带交易所前缀的代码，不是我们 schema 用的后缀形态——真实调用验证过
    这个格式（见文件头注释）。个别行 `股票代码` 为空（雪球数据本身有缺失，
    真实响应里见过 NaN），跳过。
    """
    if not raw or not isinstance(raw, str) or len(raw) < 3:
        return None
    exchange, code = raw[:2].upper(), raw[2:]
    if exchange not in ("SH", "SZ", "BJ"):
        return None
    return f"{code}.{exchange}"


def _fetch_insider_trade(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，董监高交易没有复权概念
) -> pd.DataFrame:
    """真实调用验证过：`stock_inner_trade_xq()` 返回全市场董监高变动明细，
    列 `股票代码/股票名称/变动日期/变动人/变动股数/成交均价/变动后持股数/
    与董监高关系`，与旧 `akshare_adapter.py::get_insider_trade` 的 col_map
    一致。`change_type`（增持/减持/不变）是旧 adapter 按 `change_shares`
    正负号推导的本地计算，不是接口原生字段，这里照抄同样的推导。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_inner_trade_xq()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_INSIDER_TRADE_COLUMNS)
    col_map = {
        "股票代码": "symbol", "股票名称": "name", "变动日期": "trade_date",
        "变动人": "trader_name", "变动股数": "change_shares",
        "成交均价": "change_price", "变动后持股数": "hold_shares_after",
        "与董监高关系": "relation",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df["symbol"] = df["symbol"].apply(_to_canonical_symbol)
    df = df.dropna(subset=["symbol"])
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    for col in ("change_shares", "change_price", "hold_shares_after"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    if start:
        df = df[df["trade_date"] >= start]
    if end:
        df = df[df["trade_date"] <= end]
    df["change_type"] = df["change_shares"].apply(
        lambda x: "增持" if x > 0 else ("减持" if x < 0 else "不变")
    )
    df["_source"] = "akshare"
    for col in _INSIDER_TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_INSIDER_TRADE_COLUMNS]


def _fetch_news_flash(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,  # noqa: ARG001 - 接口本身不支持区间查询，见 docstring
    end: str | None,  # noqa: ARG001 - 同上
    symbols: Sequence[str] | None,  # noqa: ARG001 - 快讯不按 symbol 过滤
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，快讯没有复权概念
) -> pd.DataFrame:
    """真实调用验证过（新浪一路）：`stock_info_global_sina()` 返回 `时间/内容`
    两列快讯流水（不支持按日期区间查询，接口本身只返回最新一批，旧 adapter
    对这张表的处理方式相同——不做区间过滤，直接全量返回，`start`/`end` 参数
    这里同样不使用，跟旧 adapter 行为一致）。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_info_global_sina()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_NEWS_FLASH_COLUMNS)
    df = raw.rename(columns={"时间": "pub_time", "内容": "content"})
    df["title"] = df["content"]
    df["pub_time"] = pd.to_datetime(df["pub_time"], errors="coerce")
    df["pub_date"] = df["pub_time"].dt.strftime("%Y-%m-%d")
    df["pub_time"] = df["pub_time"].dt.strftime("%H:%M:%S")
    df["source_id"] = "sina"
    df["source"] = "新浪财经"
    df["_source"] = "akshare"
    for col in _NEWS_FLASH_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_NEWS_FLASH_COLUMNS]


_MAJOR_CONTRACT_COLUMNS = [
    "symbol", "announce_date", "contract_type", "contract_name",
    "contract_amount", "revenue_ratio", "counterpart", "_source",
]


def _fetch_major_contract(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，重大合同没有复权概念
) -> pd.DataFrame:
    """真实调用验证（2026-08-05）：`stock_zdhtmx_em(start_date, end_date)`
    返回 `股票代码/股票简称/其他签署方/合同类型/合同名称/合同金额/
    占上年度营业收入比例/公告日期`（部分行 `公告日期` 为空、`签署日期`
    有值，取二者中先有值的那个，与旧 `akshare_adapter.py::
    get_major_contract` 的 `date_col` 择一逻辑一致）。symbol 是不带交易所
    后缀的裸代码，用 `_guess_exchange_suffix` 补后缀。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    sd = (start or "20180101").replace("-", "")
    ed = (end or pd.Timestamp.today().strftime("%Y%m%d")).replace("-", "")
    raw = ak.stock_zdhtmx_em(start_date=sd, end_date=ed)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_MAJOR_CONTRACT_COLUMNS)
    date_col = "公告日期" if "公告日期" in raw.columns else "签署日期"
    col_map = {
        "股票代码": "symbol", "合同类型": "contract_type",
        "合同名称": "contract_name", "合同金额": "contract_amount",
        "占上年度营业收入比例": "revenue_ratio", "其他签署方": "counterpart",
        date_col: "announce_date",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if date_col == "签署日期" and "公告日期" in raw.columns:
        df["announce_date"] = df["announce_date"].fillna(raw["公告日期"])
    df["symbol"] = df["symbol"].astype(str).apply(
        lambda code: f"{code}.{_guess_exchange_suffix(code)}"
    )
    df["announce_date"] = pd.to_datetime(
        df["announce_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["announce_date"])
    for col in ("contract_amount", "revenue_ratio"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    df["_source"] = "akshare"
    for col in _MAJOR_CONTRACT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_MAJOR_CONTRACT_COLUMNS]


def _guess_exchange_suffix(code: str) -> str:
    """6 位裸代码猜交易所后缀：6 开头沪市，其余深市（与
    `_akshare_index_industry.py::_guess_exchange_suffix` 同款写法）。"""
    return "SH" if code.startswith("6") else "SZ"


_STOCK_HOT_RANK_COLUMNS = ["date", "hot_rank", "symbol", "stock_name", "price", "change", "change_pct"]


def _fetch_stock_hot_rank(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,  # noqa: ARG001 - 实时快照接口，不支持历史区间
    end: str | None,  # noqa: ARG001 - 同上
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，人气榜没有复权概念
) -> pd.DataFrame:
    """真实调用验证（2026-08-05）：`stock_hot_rank_em()` 返回
    `当前排名/代码/股票名称/最新价/涨跌额/涨跌幅`，代码已经带 SZ/SH 前缀
    （"SZ300308" 这种形态，不是裸代码），与雪球 `_to_canonical_symbol` 处理
    的格式一样是"前缀在前"，复用同一个转换函数。这是实时快照，`date` 用
    取数当天日期。schema 本身没有 `_source` 字段（与本文件其它表不同），
    不加这一列。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_hot_rank_em()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_STOCK_HOT_RANK_COLUMNS)
    df = raw.rename(
        columns={
            "当前排名": "hot_rank", "代码": "symbol", "股票名称": "stock_name",
            "最新价": "price", "涨跌额": "change", "涨跌幅": "change_pct",
        }
    )
    df["symbol"] = df["symbol"].apply(_to_canonical_symbol)
    df = df.dropna(subset=["symbol"])
    df["date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    for col in ("hot_rank", "price", "change", "change_pct"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_STOCK_HOT_RANK_COLUMNS]


_STOCK_NEWS_COLUMNS = ["symbol", "pub_date", "title", "content", "url", "source", "source_id"]


def _fetch_stock_news(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，个股新闻没有复权概念
) -> pd.DataFrame:
    """真实调用验证（2026-08-05）：`stock_news_em(symbol=...)` 返回
    `关键词/新闻标题/新闻内容/发布时间/文章来源/新闻链接`。这个接口一次只
    认一个 symbol（旧 `akshare_adapter.py::get_stock_news` 同样逐 symbol
    调用），没有 symbols 时直接返回空表。

    `pd.option_context("future.infer_string", False)`：pandas 3.0 默认把
    字符串列存成 Arrow 后端，akshare 内部 `新闻内容.str.replace(r"\\u3000",
    "", regex=True)` 这行代码假设的是 Python `re` 的转义语义，Arrow 的正则
    引擎（RE2）不认 `\\u3000` 这种写法，会抛
    `pyarrow.lib.ArrowInvalid: Invalid regular expression`——这是 akshare
    自己代码和新版 pandas 的兼容性问题，不是我们这边的字段映射错误。用
    `option_context` 只在这一次调用里临时关掉 Arrow 字符串后端绕开，不改
    全局 pandas 配置，不修改 akshare 安装包本身。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame(columns=_STOCK_NEWS_COLUMNS)

    def _fetch_one(symbol: str) -> Any | None:
        code = symbol.split(".", maxsplit=1)[0]
        with pd.option_context("future.infer_string", False):  # noqa: FBT003
            raw = ak.stock_news_em(symbol=code)
        if raw is None or raw.empty:
            return None
        df = raw.rename(
            columns={
                "新闻标题": "title", "新闻内容": "content", "发布时间": "pub_date",
                "文章来源": "source", "新闻链接": "url",
            }
        )
        df["symbol"] = symbol
        df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
        df = df.dropna(subset=["pub_date"])
        if start:
            df = df[df["pub_date"] >= pd.Timestamp(start)]
        if end:
            df = df[df["pub_date"] <= pd.Timestamp(end)]
        if df.empty:
            return None
        df["pub_date"] = df["pub_date"].dt.strftime("%Y-%m-%d")
        df["source_id"] = "eastmoney"
        return df

    frames = collect_per_symbol(symbols, _fetch_one, table="stock_news")
    if not frames:
        return pd.DataFrame(columns=_STOCK_NEWS_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    for col in _STOCK_NEWS_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[_STOCK_NEWS_COLUMNS]


FETCHERS = {
    "insider_trade": _fetch_insider_trade,
    "news_flash": _fetch_news_flash,
    "major_contract": _fetch_major_contract,
    "stock_hot_rank": _fetch_stock_hot_rank,
    "stock_news": _fetch_stock_news,
}
