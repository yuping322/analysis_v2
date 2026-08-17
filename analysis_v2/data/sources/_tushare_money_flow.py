"""money_flow 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射/单位换算的研究依据是 data/tushare_adapter.py 里对应
方法（get_money_flow/get_north_money/get_north_money_holdings）的真实实现，
其中 money_flow 一张表旧 adapter 本身就写得完整、有真实生产验证过的注释
（含单位换算依据），本文件基本照抄；north_money 一张表旧 adapter 的 col_map
是死代码（下面详细说明），本文件按真实调用验证到的列名重写。

真实 API 验证（本会话，2026-08-04）：
- money_flow（pro.moneyflow()）：真实调用验证，ts_code=000001.SZ 一段区间，
  返回列 buy_sm_amount/sell_sm_amount/buy_md_amount/sell_md_amount/
  buy_lg_amount/sell_lg_amount/buy_elg_amount/sell_elg_amount/net_mf_amount
  与旧 adapter 假设的列名完全一致，映射正确。
- north_money（pro.moneyflow_hsgt()）：真实调用验证。**旧 adapter 的
  get_north_money() 有 bug**——它的 col_map 找 "hgt_netbuy"/"sgt_netbuy"/
  "north_netbuy"/"south_netbuy" 这几个 key，真实返回列是
  "hgt"/"sgt"/"north_money"/"south_money"（没有任何 "_netbuy" 后缀的列），
  旧代码里这四个映射全部落空、从未生效，只有 "trade_date"→"date" 和
  "north_money"→"north_net_inflow" 两条真的执行了；sh_north_net_inflow/
  sz_north_net_inflow/net_inflow 三列在旧代码路径下从未被正确赋值过（不是
  一直是 NaN，是被没重命名的原始 hgt/sgt/north_money 列名"顶替"，写库时会因
  列名不匹配 schema 而被丢弃）。本文件用真实验证到的列名重新映射：
  hgt→sh_north_net_inflow，sgt→sz_north_net_inflow，north_money 同时写入
  net_inflow 和 north_net_inflow（schema 两列语义重复，均来自同一个官方口径
  的北向合计），south_money→south_net_inflow。真实抽样验证
  hgt+sgt==north_money 精确成立（197704.64+251575.7=449280.34），内部自洽。
  单位换算：与 moneyflow() 同属 tushare 资金流系列接口，官方文档口径同样是
  "万元"，按同一约定乘 1e4（未找到 moneyflow_hsgt 专门的单位说明文档，这里
  依据同系列接口的一致性 + 数量级合理性判断，不是从数值大小反推的猜测——
  见下方函数注释里的合理性核对）。
- north_holdings（pro.hk_hold()）：**未做真实调用验证**（IP 配额限制）。
  字段映射来自旧 adapter 代码本身就有的 rename（vol→hold_shares、
  ratio→hold_ratio、amount→hold_amount），但这几个目标名不是本表 schema
  要求的最终列名——schema 要求 holding_shares/holding_ratio（多一个
  "ing"），这里在旧 adapter 的基础上再做一次 rename 对齐 schema。
  change_ratio 一列 hk_hold() 端点真实返回列（据旧 adapter 注释：
  code/trade_date/ts_code/name/vol/ratio/exchange）里没有对应字段，不生造，
  留空。旧 adapter 对 symbol 做了 ".HK" 后缀特判（直接使用 vs
  _normalize_symbol），但 north_holdings 语义是"北向资金持有的 A 股"，symbol
  应该是 A 股代码（如 000001.SZ），不应该是港股代码——这个特判分支本文件
  不保留，直接把调用方传入的 A 股 symbol 当 ts_code 用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _ts_date(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date

    return tushare_date(d)


# ==================== money_flow ====================

_MONEY_FLOW_COLUMNS = [
    "symbol",
    "date",
    "net_inflow",
    "super_large_net_inflow",
    "large_net_inflow",
    "medium_net_inflow",
    "small_net_inflow",
    "net_inflow_pct",
    "super_large_net_inflow_pct",
    "large_net_inflow_pct",
    "medium_net_inflow_pct",
    "small_net_inflow_pct",
    "_source",
]
_TIER_SPECS = (
    ("elg", "super_large_net_inflow"),
    ("lg", "large_net_inflow"),
    ("md", "medium_net_inflow"),
    ("sm", "small_net_inflow"),
)


def _fetch_money_flow(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04，ts_code=000001.SZ）。走 pro.moneyflow()，逐
    symbol 请求（该端点不支持逗号拼接批量 ts_code，与旧 adapter 一致的单
    symbol 调用方式）。

    金额单位换算：tushare moneyflow 官方文档固定单位是"万元"（buy_*_amount/
    sell_*_amount/net_mf_amount 均是），无条件乘 1e4 转成元——不按数值量级
    猜测（超大盘股单日资金流可能就超过 50 亿元，用量级判断会误判成"已经是
    元"而漏乘），与旧 adapter get_money_flow() 里的换算依据一致。

    net_inflow_pct 系列 5 列（占比）：tushare moneyflow 端点不提供任何"净占
    比"字段（这是东财资金流接口特有的衍生指标，需要用净额 / 当日成交额算，
    moneyflow() 本身不返回成交额分母），不生造，留空。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_MONEY_FLOW_COLUMNS)
    ts_start = _ts_date(start)
    ts_end = _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.moneyflow(ts_code=symbol, start_date=ts_start, end_date=ts_end)
        if raw is None or raw.empty:
            return None
        raw = raw.copy()
        raw["symbol"] = symbol
        return raw

    frames = collect_per_symbol(symbols, _fetch_one, table="money_flow")
    if not frames:
        return pd.DataFrame(columns=_MONEY_FLOW_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"trade_date": "date"})

    for tag, dst in _TIER_SPECS:
        bcol, scol = f"buy_{tag}_amount", f"sell_{tag}_amount"
        if bcol in df.columns and scol in df.columns:
            df[dst] = pd.to_numeric(df[bcol], errors="coerce") - pd.to_numeric(
                df[scol], errors="coerce"
            )
        else:
            df[dst] = pd.NA

    if "net_mf_amount" in df.columns:
        df["net_inflow"] = pd.to_numeric(df["net_mf_amount"], errors="coerce")
    else:
        tier_cols = [d for _, d in _TIER_SPECS]
        df["net_inflow"] = df[tier_cols].fillna(0).sum(axis=1)

    money_cols = ["net_inflow", *[d for _, d in _TIER_SPECS]]
    for c in money_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce") * 1e4

    for c in (
        "net_inflow_pct",
        "super_large_net_inflow_pct",
        "large_net_inflow_pct",
        "medium_net_inflow_pct",
        "small_net_inflow_pct",
    ):
        df[c] = pd.NA

    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df[_MONEY_FLOW_COLUMNS]


# ==================== north_holdings ====================

_NORTH_HOLDINGS_COLUMNS = [
    "symbol",
    "date",
    "holding_shares",
    "holding_ratio",
    "hold_amount",
    "change_ratio",
    "_source",
]


def _fetch_north_holdings(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未做真实调用验证**（IP 配额限制）。走 pro.hk_hold()，逐 symbol
    请求。字段映射依据旧 adapter 代码里已经写出的 rename（vol→hold_shares、
    ratio→hold_ratio、amount→hold_amount，注释里给出的真实返回列是
    code/trade_date/ts_code/name/vol/ratio/exchange），这里在此基础上再
    rename 一次对齐本表 schema 的 holding_shares/holding_ratio（旧 adapter
    目标名少了"ing"，不是同一套列名）。change_ratio 该端点没有对应字段，
    不生造，留空。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_NORTH_HOLDINGS_COLUMNS)
    ts_start = _ts_date(start)
    ts_end = _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.hk_hold(ts_code=symbol, start_date=ts_start, end_date=ts_end)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="north_holdings")
    if not frames:
        return pd.DataFrame(columns=_NORTH_HOLDINGS_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "trade_date": "date",
            "vol": "holding_shares",
            "ratio": "holding_ratio",
            "amount": "hold_amount",
        }
    )
    if "symbol" not in df.columns and "ts_code" in df.columns:
        df = df.rename(columns={"ts_code": "symbol"})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["change_ratio"] = pd.NA
    df["_source"] = "tushare"
    keep = [c for c in _NORTH_HOLDINGS_COLUMNS if c in df.columns]
    return df[keep]


# ==================== north_money ====================

_NORTH_MONEY_COLUMNS = [
    "date",
    "net_inflow",
    "sh_north_net_inflow",
    "sz_north_net_inflow",
    "north_net_inflow",
    "south_net_inflow",
    "_source",
]


def _fetch_north_money(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 pro.moneyflow_hsgt()，真实返回列：
    trade_date, ggt_ss, ggt_sz, hgt, sgt, north_money, south_money（没有任何
    "_netbuy" 后缀列，旧 adapter 的 col_map 全部落空，见文件头注释）。

    hgt=沪股通北向净买额，sgt=深股通北向净买额，north_money=hgt+sgt（真实
    抽样验证恒等），south_money=南向（沪+深港股通）净买额合计。ggt_ss/ggt_sz
    是南向分沪深两腿，schema 只要合计（south_net_inflow），不单独拆分。

    单位换算：与 moneyflow() 同属 tushare 资金流系列接口，按同一官方文档
    口径（万元）乘 1e4。数量级核对：north_money 真实样本值 449280.34，
    按万元理解即单日北向净流入 44.9 亿元，处于北向资金历史单日净流入的
    合理区间（不是从数值反推单位，是拿已知的"资金流系列接口统一用万元"
    文档约定去核对数量级是否合理，核对通过）。
    """
    import pandas as pd

    ts_start = _ts_date(start)
    ts_end = _ts_date(end)
    raw = pro.moneyflow_hsgt(start_date=ts_start, end_date=ts_end)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_NORTH_MONEY_COLUMNS)

    df = raw.rename(columns={"trade_date": "date"})
    df["sh_north_net_inflow"] = pd.to_numeric(df.get("hgt"), errors="coerce")
    df["sz_north_net_inflow"] = pd.to_numeric(df.get("sgt"), errors="coerce")
    north_total = pd.to_numeric(df.get("north_money"), errors="coerce")
    df["net_inflow"] = north_total
    df["north_net_inflow"] = north_total
    df["south_net_inflow"] = pd.to_numeric(df.get("south_money"), errors="coerce")

    money_cols = [
        "sh_north_net_inflow",
        "sz_north_net_inflow",
        "net_inflow",
        "north_net_inflow",
        "south_net_inflow",
    ]
    for c in money_cols:
        df[c] = df[c] * 1e4

    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df[_NORTH_MONEY_COLUMNS]


FETCHERS = {
    "money_flow": _fetch_money_flow,
    "north_holdings": _fetch_north_holdings,
    "north_money": _fetch_north_money,
}
