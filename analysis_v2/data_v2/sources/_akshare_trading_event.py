"""trading_event 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/akshare.py::AKShareSinaSource.fetch() 按表名分发到
这里的 FETCHERS 字典。

沙箱网络约束（2026-08-04 真实验证）：本域四张表全部走东方财富"数据中心"
`datacenter-web.eastmoney.com` 系列接口（stock_lhb_detail_em /
stock_lhb_stock_detail_em / stock_dzjy_sctj / stock_dzjy_mrmx）——这些**不是**
被拦截的 `push2his.eastmoney.com`（实时行情推送），真实调用全部成功，不是
"未知端点碰运气"，是逐个打过的：

- `ak.stock_lhb_detail_em(start_date="20260731", end_date="20260731")`
  → 83 行，真实。
- `ak.stock_lhb_stock_detail_em(symbol="000009", date="20260731",
  flag="买入")` → 5 行，真实。
- `ak.stock_dzjy_sctj()` → 4611 行（无参数，返回全部历史，本地按日期过滤），
  真实，但耗时较长（约 20-40 秒）。
- `ak.stock_dzjy_mrmx(symbol="A股", start_date="20260701",
  end_date="20260731")` → 2332 行，真实。

**这次验证顺带修了旧 adapter 的两处真实 bug**（不是猜测，是拿真实返回列对
出来的）：

1. `get_block_deal(symbol, ...)`（akshare_adapter.py:3175）把股票代码当
   `ak.stock_dzjy_mrmx(symbol=...)` 的参数传——但这个函数的 `symbol` 参数
   实际语义是证券**类别**（"A股"/"B股"/"基金"/"债券"，映射进
   `SECURITY_TYPE_WEB` 过滤条件），不是个股代码。传个股代码（如
   "000009"）会在 akshare 内部 `symbol_map[symbol]` 这行直接 `KeyError`
   （已用真实调用复现）。真实可用的调用方式是 `symbol="A股"` + 日期区间，
   一次拿全市场当天所有大宗交易，不支持按个股过滤——本文件按真实语义实现，
   `symbols` 参数在本地对结果做二次过滤（不是请求参数）。
2. `get_dragon_tiger_list`（akshare_adapter.py:2765）的 col_map 把
   `"代码"` 重命名为 `"code"`，但目标 schema 要求的字段名是 `"symbol"`——
   这里直接改名为 `symbol`，不引入 `code` 这个多余中间列。同时该函数从未
   处理日期列，真实返回里有 `"上榜日"`（本文件补上 `"上榜日" → "date"`）。

字段映射来自上面这几次真实调用返回的真实列名，不是旧 adapter 代码或公开
文档的猜测。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _ak_date(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date  # noqa: PLC0415, TID252

    return tushare_date(d)


def _to_full_symbol(code: str) -> str:
    """裸 6 位代码 -> "XXXXXX.SH"/"XXXXXX.SZ"（6 开头沪市，其余深市；东方
    财富数据中心这几个大宗交易/龙虎榜接口只覆盖沪深 A 股，不含北交所）。"""
    code = str(code).strip()
    return f"{code}.SH" if code.startswith("6") else f"{code}.SZ"


# ==================== dragon_tiger ====================

_DRAGON_TIGER_COLUMNS = [
    "date",
    "symbol",
    "reason",
    "buy_amount",
    "sell_amount",
    "net_amount",
    "_source",
]


def _fetch_dragon_tiger(
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04）。见文件头——`ak.stock_lhb_detail_em` 真实返回
    列：序号/代码/名称/上榜日/解读/收盘价/涨跌幅/龙虎榜净买额/龙虎榜买入额/
    龙虎榜卖出额/龙虎榜成交额/市场总成交额/净买额占总成交比/成交额占总成交
    比/换手率/流通市值/上榜原因/上榜后N日。旧 adapter 的 col_map（"买入额"/
    "卖出额"/"最新价"等）与真实列名不匹配，未沿用；这里按真实列名重写。
    rank 由该表的 TableDef.transform（_assign_rank_within_date）统一补。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    ak_date = _ak_date(start) or _ak_date(end)
    if not ak_date:
        return pd.DataFrame(columns=_DRAGON_TIGER_COLUMNS)
    raw = ak.stock_lhb_detail_em(start_date=ak_date, end_date=ak_date)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_DRAGON_TIGER_COLUMNS)
    df = raw.rename(
        columns={
            "代码": "symbol",
            "上榜日": "date",
            "龙虎榜净买额": "net_amount",
            "龙虎榜买入额": "buy_amount",
            "龙虎榜卖出额": "sell_amount",
            "上榜原因": "reason",
        }
    )
    df["symbol"] = df["symbol"].astype(str).map(_to_full_symbol)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["_source"] = "akshare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_DRAGON_TIGER_COLUMNS]


# ==================== dragon_tiger_detail（两段式） ====================

_DRAGON_TIGER_DETAIL_COLUMNS = [
    "date",
    "symbol",
    "broker",
    "buy_amount",
    "sell_amount",
    "net_amount",
    "type",
    "_source",
]


def _fetch_dragon_tiger_detail(
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04）。两段式取数（见
    docs/design/data_v2_and_data_download_v2_20260803.md §6.1、旧
    data_download/fetcher.py::_fetch_dragon_tiger_detail 的编排逻辑）：

    第一段：`ak.stock_lhb_detail_em(start_date, end_date)` 拿当天上榜的
    股票代码列表（真实列 "代码"）。
    第二段：对每个上榜股票代码，分别以 flag="买入"/"卖出" 调用
    `ak.stock_lhb_stock_detail_em(symbol=<裸代码>, date=<YYYYMMDD>,
    flag=...)`，真实返回列：序号/交易营业部名称/买入金额/
    买入金额-占总成交比例/卖出金额/卖出金额-占总成交比例/净额/类型
    （"类型"实际是上榜原因文本，不是买卖方向——买卖方向由请求时的 flag
    参数决定，不是响应里的字段，与旧 adapter 用 `df_det["type"] = flag`
    手工赋值的做法一致，真实验证过这个假设成立）。

    单次请求预算：只对第一段返回的上榜代码逐个发第二段请求，无内置数量
    上限（旧 adapter 为避免超时截断到前 20 只，本文件不做这个截断——
    编排层的超时/限流是 data_download_v2/engine.py 的职责，不是 Source
    该管的，见 docs/design/data_v2_and_data_download_v2_20260803.md §4）。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    ak_date = _ak_date(start) or _ak_date(end)
    if not ak_date:
        return pd.DataFrame(columns=_DRAGON_TIGER_DETAIL_COLUMNS)
    stage1 = ak.stock_lhb_detail_em(start_date=ak_date, end_date=ak_date)
    if stage1 is None or stage1.empty or "代码" not in stage1.columns:
        return pd.DataFrame(columns=_DRAGON_TIGER_DETAIL_COLUMNS)
    codes = stage1["代码"].astype(str).dropna().unique().tolist()
    if symbols:
        wanted_codes = {s.partition(".")[0] for s in symbols}
        codes = [c for c in codes if c in wanted_codes]
    date_str = pd.to_datetime(ak_date, format="%Y%m%d").strftime("%Y-%m-%d")
    frames = []
    for code in codes:
        full_symbol = _to_full_symbol(code)
        for flag in ("买入", "卖出"):
            raw = ak.stock_lhb_stock_detail_em(symbol=code, date=ak_date, flag=flag)
            if raw is None or raw.empty:
                continue
            df = raw.rename(
                columns={
                    "交易营业部名称": "broker",
                    "买入金额": "buy_amount",
                    "卖出金额": "sell_amount",
                    "净额": "net_amount",
                }
            )
            df["date"] = date_str
            df["symbol"] = full_symbol
            df["type"] = flag
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=_DRAGON_TIGER_DETAIL_COLUMNS)
    result = pd.concat(frames, ignore_index=True)
    result["_source"] = "akshare"
    return result[_DRAGON_TIGER_DETAIL_COLUMNS]


# ==================== block_deal_summary ====================

_BLOCK_DEAL_SUMMARY_COLUMNS = [
    "date",
    "index_close",
    "index_change_pct",
    "total_amount",
    "premium_amount",
    "premium_ratio",
    "discount_amount",
    "discount_ratio",
    "_source",
]


def _fetch_block_deal_summary(
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04）。`ak.stock_dzjy_sctj()` 不接受日期参数，一次
    返回全部历史（真实调用 4611 行，耗时约 20-40 秒），本地按 [start, end]
    过滤。真实列：序号/交易日期/上证指数/上证指数涨跌幅/大宗交易成交总额/
    溢价成交总额/溢价成交总额占比/折价成交总额/折价成交总额占比——与旧
    adapter 的 col_map（"上证涨跌幅"/"涨跌幅"/"成交总额"等候选键）不完全
    一致（真实列是"上证指数涨跌幅"/"大宗交易成交总额"，不在旧 col_map 的
    候选键里，旧代码这两个字段的 rename 从未生效过），本文件按真实列名
    重写。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_dzjy_sctj()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_BLOCK_DEAL_SUMMARY_COLUMNS)
    df = raw.rename(
        columns={
            "交易日期": "date",
            "上证指数": "index_close",
            "上证指数涨跌幅": "index_change_pct",
            "大宗交易成交总额": "total_amount",
            "溢价成交总额": "premium_amount",
            "溢价成交总额占比": "premium_ratio",
            "折价成交总额": "discount_amount",
            "折价成交总额占比": "discount_ratio",
        }
    )
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    df["_source"] = "akshare"
    return df[_BLOCK_DEAL_SUMMARY_COLUMNS]


# ==================== block_trade ====================

_BLOCK_TRADE_COLUMNS = [
    "date",
    "symbol",
    "name",
    "price",
    "close",
    "change_pct",
    "volume",
    "amount",
    "amount_to_float_ratio",
    "trade_count",
    "premium_rate",
    "buyer_broker",
    "seller_broker",
    "_source",
]


def _fetch_block_trade(
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04）。见文件头 bug 说明 1——`symbol` 参数固定传
    "A股"（证券类别，不是个股代码），`symbols` 入参改成本地过滤。真实列：
    序号/交易日期/证券代码/证券简称/涨跌幅/收盘价/成交价/折溢率/成交量/
    成交额/成交额\\u2215流通市值/买方营业部/卖方营业部。trade_count 该接口
    不提供，留空（已知缺口）。rank 由该表的 TableDef.transform
    （_assign_rank_within_date）统一补。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    ak_start, ak_end = _ak_date(start), _ak_date(end)
    if not ak_start or not ak_end:
        return pd.DataFrame(columns=_BLOCK_TRADE_COLUMNS)
    raw = ak.stock_dzjy_mrmx(symbol="A股", start_date=ak_start, end_date=ak_end)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_BLOCK_TRADE_COLUMNS)
    df = raw.rename(
        columns={
            "交易日期": "date",
            "证券代码": "symbol",
            "证券简称": "name",
            "涨跌幅": "change_pct",
            "收盘价": "close",
            "成交价": "price",
            "折溢率": "premium_rate",
            "成交量": "volume",
            "成交额": "amount",
            "成交额/流通市值": "amount_to_float_ratio",
            "买方营业部": "buyer_broker",
            "卖方营业部": "seller_broker",
        }
    )
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["symbol"] = df["symbol"].astype(str).map(_to_full_symbol)
    df["trade_count"] = pd.NA
    df["_source"] = "akshare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_BLOCK_TRADE_COLUMNS]


FETCHERS: dict[str, Any] = {
    "dragon_tiger": _fetch_dragon_tiger,
    "dragon_tiger_detail": _fetch_dragon_tiger_detail,
    "block_deal_summary": _fetch_block_deal_summary,
    "block_trade": _fetch_block_trade,
}
