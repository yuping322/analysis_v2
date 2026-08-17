"""macro 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。

沙箱网络约束（2026-08-04 真实验证）：AKShare 的宏观数据接口
（`macro_china_*`）底层走的是 `datacenter-web.eastmoney.com`，`bond_zh_us_rate`
走 `data.eastmoney.com` / `datacenter.eastmoney.com`——这些域名**没有**被出口
代理拦截（真实调用全部成功）。被拦截的只有 `push2his.eastmoney.com` 这一个
子域名（K 线/资金流明细接口）。这与 `data/sources/akshare.py` 头部注释
"这个沙箱的出口代理不放行东方财富" 的表述范围不一致——准确说法是只拦
push2his，东财的其它数据接口（含本文件全部用到的这些）是通的。**这是本次
macro + money_flow 域研究中的一个重要发现，供后续集成参考。**

`_source` 用 "akshare_eastmoney"（东财数据接口，datacenter-web/eastmoney.com）
或 "akshare_sina"（新浪/上期所直连的几张表：currency_exchange_rate/
gold_price/crude_oil），按真实上游如实标注，不套用统一字符串。

逐表真实验证（本会话，2026-08-04，全部为真实网络调用，非模拟）：
- bond_yield（ak.bond_zh_us_rate）：真实调用验证，返回列与旧 adapter 的
  col_map 完全匹配（无"中国国债收益率1年"列，schema 本来也不需要）。
- cpi_data（ak.macro_china_cpi）：真实调用验证，返回列与旧 adapter 的
  get_macro_indicator("cpi") 分支 col_map 完全匹配。
- ppi_data（ak.macro_china_ppi）：真实调用验证。**发现旧 adapter 的 bug**：
  真实返回列是 月份/当月/当月同比增长/累计，"当月"是 PPI 指数点位
  （真实样本值 ~100-103），不是环比增长率；旧 adapter 的
  col_map 把 "当月"→"ppi_mom" 是错误映射（把指数点位当成了环比百分比）。
  真实数据里没有任何"环比"列，ppi_mom 无法从这个端点取得，本文件只映射
  ppi_yoy（当月同比增长），ppi_mom 不生造，留空。
- pmi_index（ak.macro_china_pmi）：真实调用验证。**发现旧 adapter的 bug**：
  旧 adapter/get_macro_indicator("pmi") 的 col_map 找的是 "统计数据"这个
  列，真实返回列根本没有这一列（真实列是 月份/制造业-指数/制造业-同比增长/
  非制造业-指数/非制造业-同比增长），旧代码的 rename 从未生效过。本文件
  用真实列名重新映射制造业/非制造业两个指数；综合 PMI（pmi_composite）
  这个端点不提供，不生造，留空。
- gdp_data（ak.macro_china_gdp）：真实调用验证，返回列（季度/
  国内生产总值-绝对值/国内生产总值-同比增长）与旧 adapter
  get_gdp() 假设的列名一致，累积值→单季值的推算逻辑照抄旧 adapter。
- m2_supply（ak.macro_china_money_supply）：真实调用验证，返回列与旧
  adapter 的 col_map 完全匹配。
- gold_price（ak.futures_foreign_hist(GC) + ak.spot_golden_benchmark_sge）：
  真实调用验证，两个端点返回列都与旧 adapter 的假设一致。
- crude_oil（ak.futures_foreign_hist(CL)）：真实调用验证。
- currency_exchange_rate（ak.currency_boc_sina）：真实调用验证。**修复旧
  adapter 的一个问题**：旧 adapter 把 start_date/end_date 硬编码成
  "20200101"/"20260511"，忽略了调用方传入的 start_date/end_date 参数
  （日期写死会随时间推移逐渐过期）；本文件改用调用方传入的真实区间
  （转成 YYYYMMDD，真实验证过这个格式能用，旧代码用的 "2020-01-01" 这种
  带横线格式反而拿不到数据——已用真实调用交叉验证过两种格式的差异）。
- shibor_rate（ak.macro_china_shibor_all）：真实调用验证，返回列（含
  "-定价"/"-涨跌幅"成对列）与 core/store/normalize.py::CHINESE_TO_ENGLISH
  里已经登记的别名完全对应，只取"-定价"这一档。
- social_financing（ak.macro_china_new_financial_credit +
  ak.macro_china_shrzgm）：两个端点各自单独真实调用验证过（分别用于
  total_amount/total_yoy 和 new_rmb_loans），双 API 合并逻辑照抄旧 adapter
  的 get_social_financing()。
- foreign_trade（ak.macro_china_hgjck）：真实调用验证，返回列与旧 adapter
  的 col_map 完全匹配。

跳过的表：
- commodity_futures_daily：旧 adapter 走 ak.futures_hist_em()，真实源码
  确认域名是 push2his.eastmoney.com（被拦截），不实现。
- macro_series：schema 没有 _source 列，与 macro_indicator 共用同一套
  melt 逻辑，见文件末尾。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_SRC_EM = "akshare_eastmoney"
_SRC_SINA = "akshare_sina"


def _filter_range(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    return df


def _parse_year_month_label(series: pd.Series) -> pd.Series:
    """ "2026年04月份"/"2026年4月" -> "2026-04-01"（akshare 月度宏观接口
    统一用的中文月份标签格式）。"""
    import pandas as pd

    cleaned = (
        series.astype(str)
        .str.replace("年", "-", regex=False)
        .str.replace("月份", "", regex=False)
        .str.replace("月", "", regex=False)
        .str.strip()
    )
    return pd.to_datetime(cleaned + "-01", errors="coerce")


# ==================== bond_yield ====================

_BOND_YIELD_COLUMNS = [
    "date",
    "yield_cn_2y",
    "yield_cn_5y",
    "yield_cn_10y",
    "yield_cn_30y",
    "yield_cn_spread_10_2",
    "cn_gdp_yoy",
    "yield_us_2y",
    "yield_us_5y",
    "yield_us_10y",
    "yield_us_30y",
    "yield_us_spread_10_2",
    "us_gdp_yoy",
    "_source",
]
_BOND_YIELD_COL_MAP = {
    "日期": "date",
    "中国国债收益率2年": "yield_cn_2y",
    "中国国债收益率5年": "yield_cn_5y",
    "中国国债收益率10年": "yield_cn_10y",
    "中国国债收益率30年": "yield_cn_30y",
    "中国国债收益率10年-2年": "yield_cn_spread_10_2",
    "中国GDP年增率": "cn_gdp_yoy",
    "美国国债收益率2年": "yield_us_2y",
    "美国国债收益率5年": "yield_us_5y",
    "美国国债收益率10年": "yield_us_10y",
    "美国国债收益率30年": "yield_us_30y",
    "美国国债收益率10年-2年": "yield_us_spread_10_2",
    "美国GDP年增率": "us_gdp_yoy",
}


def _fetch_bond_yield(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.bond_zh_us_rate()，全量返回（该接口
    不支持按日期区间查询，取回后本地过滤）。"""
    import akshare as ak
    import pandas as pd

    raw = ak.bond_zh_us_rate()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_BOND_YIELD_COLUMNS)
    df = raw.rename(
        columns={k: v for k, v in _BOND_YIELD_COL_MAP.items() if k in raw.columns}
    )
    if "date" not in df.columns:
        return pd.DataFrame(columns=_BOND_YIELD_COLUMNS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in _BOND_YIELD_COL_MAP.values():
        if c != "date" and c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _BOND_YIELD_COLUMNS if c in df.columns]
    return df[keep]


# ==================== cpi_data ====================

_CPI_COLUMNS = ["date", "cpi_yoy", "cpi_mom", "cpi_level", "_source"]
_CPI_COL_MAP = {
    "月份": "date",
    "全国-当月": "cpi_level",
    "全国-同比增长": "cpi_yoy",
    "全国-环比增长": "cpi_mom",
}


def _fetch_cpi_data(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_cpi()。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_cpi()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_CPI_COLUMNS)
    df = raw.rename(columns={k: v for k, v in _CPI_COL_MAP.items() if k in raw.columns})
    if "date" not in df.columns:
        return pd.DataFrame(columns=_CPI_COLUMNS)
    df["date"] = _parse_year_month_label(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("cpi_yoy", "cpi_mom", "cpi_level"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _CPI_COLUMNS if c in df.columns]
    return df[keep]


# ==================== ppi_data ====================

_PPI_COLUMNS = ["date", "ppi_yoy", "ppi_mom", "_source"]


def _fetch_ppi_data(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_ppi()，真实返回列
    月份/当月/当月同比增长/累计。只映射 ppi_yoy（当月同比增长）——"当月"是
    指数点位不是环比，ppi_mom 该端点不提供，见文件头注释。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_ppi()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_PPI_COLUMNS)
    df = raw.rename(columns={"月份": "date", "当月同比增长": "ppi_yoy"})
    if "date" not in df.columns:
        return pd.DataFrame(columns=_PPI_COLUMNS)
    df["date"] = _parse_year_month_label(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    if "ppi_yoy" in df.columns:
        df["ppi_yoy"] = pd.to_numeric(df["ppi_yoy"], errors="coerce")
    df["ppi_mom"] = pd.NA
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _PPI_COLUMNS if c in df.columns]
    return df[keep]


# ==================== pmi_index ====================

_PMI_COLUMNS = [
    "date",
    "pmi_manufacturing",
    "pmi_non_manufacturing",
    "pmi_composite",
    "_source",
]


def _fetch_pmi_index(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_pmi()，真实返回列
    月份/制造业-指数/制造业-同比增长/非制造业-指数/非制造业-同比增长。
    综合 PMI（pmi_composite）不提供，留空——见文件头注释。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_pmi()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_PMI_COLUMNS)
    df = raw.rename(
        columns={
            "月份": "date",
            "制造业-指数": "pmi_manufacturing",
            "非制造业-指数": "pmi_non_manufacturing",
        }
    )
    if "date" not in df.columns:
        return pd.DataFrame(columns=_PMI_COLUMNS)
    df["date"] = _parse_year_month_label(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("pmi_manufacturing", "pmi_non_manufacturing"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["pmi_composite"] = pd.NA
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _PMI_COLUMNS if c in df.columns]
    return df[keep]


# ==================== gdp_data ====================

_GDP_COLUMNS = ["date", "gdp", "gdp_yoy", "gdp_qoq", "_source"]


def _fetch_gdp_data(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_gdp()，从累积值推算单季
    GDP 及环比——逻辑照抄旧 adapter get_gdp()（data/akshare_adapter.py:3878），
    该逻辑本身经过真实列名核对（季度/国内生产总值-绝对值/
    国内生产总值-同比增长 均真实存在）。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_gdp()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_GDP_COLUMNS)

    gdp_col = "国内生产总值-绝对值"
    yoy_col = "国内生产总值-同比增长"
    if "季度" not in raw.columns or gdp_col not in raw.columns:
        return pd.DataFrame(columns=_GDP_COLUMNS)

    def _parse_q(q_str: object) -> tuple[int, int] | None:
        m = re.match(r"(\d{4})年第1(?:-(\d))?季度", str(q_str))
        if not m:
            return None
        year = int(m.group(1))
        q_end = int(m.group(2)) if m.group(2) else 1
        return year, q_end

    df = raw.copy()
    df["_parsed"] = df["季度"].apply(_parse_q)
    df = df[df["_parsed"].notna()].copy()
    df["year"] = df["_parsed"].apply(lambda x: x[0])
    df["q_end"] = df["_parsed"].apply(lambda x: x[1])
    df = df.sort_values(["year", "q_end"])

    df["cumulative_gdp"] = pd.to_numeric(df[gdp_col], errors="coerce")
    df["prev_cumulative"] = df.groupby("year")["cumulative_gdp"].shift(1)
    df["gdp"] = df.apply(
        lambda r: (
            r["cumulative_gdp"]
            if r["q_end"] == 1
            else r["cumulative_gdp"] - (r["prev_cumulative"] or 0)
        ),
        axis=1,
    )
    df["gdp_yoy"] = pd.to_numeric(df[yoy_col], errors="coerce")
    df["gdp_qoq"] = df["gdp"].pct_change() * 100

    month_map = {1: 3, 2: 6, 3: 9, 4: 12}
    df["date"] = df.apply(
        lambda r: (
            pd.Timestamp(year=r["year"], month=month_map[r["q_end"]], day=1)
            + pd.offsets.MonthEnd(0)
        ),
        axis=1,
    )
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    return df[_GDP_COLUMNS]


# ==================== m2_supply ====================

_M2_COLUMNS = ["date", "m2", "m2_yoy", "m1", "m1_yoy", "m0", "_source"]
_M2_COL_MAP = {
    "月份": "date",
    "货币和准货币(M2)-数量(亿元)": "m2",
    "货币和准货币(M2)-同比增长": "m2_yoy",
    "货币(M1)-数量(亿元)": "m1",
    "货币(M1)-同比增长": "m1_yoy",
    "流通中的现金(M0)-数量(亿元)": "m0",
}


def _fetch_m2_supply(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_money_supply()，返回列与
    旧 adapter 的 col_map 完全匹配。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_money_supply()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_M2_COLUMNS)
    df = raw.rename(columns={k: v for k, v in _M2_COL_MAP.items() if k in raw.columns})
    if "date" not in df.columns:
        return pd.DataFrame(columns=_M2_COLUMNS)
    df["date"] = _parse_year_month_label(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("m2", "m2_yoy", "m1", "m1_yoy", "m0"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _M2_COLUMNS if c in df.columns]
    return df[keep]


# ==================== gold_price ====================

_GOLD_COLUMNS = [
    "date",
    "gold_price_usd",
    "gold_price_cny",
    "gold_change_pct",
    "_source",
]


def _fetch_gold_price(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。COMEX 黄金期货（ak.futures_foreign_hist("GC")，
    新浪期货源）给 gold_price_usd + gold_change_pct；上海金交所基准价
    （ak.spot_golden_benchmark_sge()，sge.com.cn 官网）给 gold_price_cny。"""
    import akshare as ak
    import pandas as pd

    df_us = ak.futures_foreign_hist(symbol="GC")
    if df_us is None or df_us.empty:
        return pd.DataFrame(columns=_GOLD_COLUMNS)
    df_us = df_us.rename(columns={"close": "gold_price_usd"})
    df_us["date"] = pd.to_datetime(df_us["date"], errors="coerce")
    df_us = df_us.dropna(subset=["date"]).set_index("date").sort_index()
    df_us["gold_price_usd"] = pd.to_numeric(df_us["gold_price_usd"], errors="coerce")
    df_us["gold_change_pct"] = df_us["gold_price_usd"].pct_change() * 100

    result = df_us[["gold_price_usd", "gold_change_pct"]].copy()
    try:
        df_cn = ak.spot_golden_benchmark_sge()
    except Exception:
        df_cn = None
    if df_cn is not None and not df_cn.empty:
        df_cn = df_cn.rename(
            columns={
                "交易时间": "date",
                "晚盘价": "evening_price",
                "早盘价": "morning_price",
            }
        )
        df_cn["date"] = pd.to_datetime(df_cn["date"], errors="coerce")
        df_cn = df_cn.dropna(subset=["date"]).set_index("date").sort_index()
        for c in ("evening_price", "morning_price"):
            df_cn[c] = pd.to_numeric(df_cn[c], errors="coerce")
        df_cn["gold_price_cny"] = df_cn[["morning_price", "evening_price"]].mean(axis=1)
        result = result.join(df_cn[["gold_price_cny"]], how="left")
    else:
        result["gold_price_cny"] = pd.NA

    result = result.reset_index()
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result = _filter_range(result, start, end)
    result["_source"] = _SRC_SINA
    return result[_GOLD_COLUMNS]


# ==================== crude_oil ====================

_CRUDE_OIL_COLUMNS = ["date", "crude_oil_price", "crude_oil_change_pct", "_source"]


def _fetch_crude_oil(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.futures_foreign_hist("CL")（WTI 原油
    期货，新浪期货源），美元/桶。"""
    import akshare as ak
    import pandas as pd

    raw = ak.futures_foreign_hist(symbol="CL")
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_CRUDE_OIL_COLUMNS)
    df = raw.rename(columns={"close": "crude_oil_price"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    df["crude_oil_price"] = pd.to_numeric(df["crude_oil_price"], errors="coerce")
    df["crude_oil_change_pct"] = df["crude_oil_price"].pct_change() * 100
    result = df[["crude_oil_price", "crude_oil_change_pct"]].reset_index()
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result = _filter_range(result, start, end)
    result["_source"] = _SRC_SINA
    return result[_CRUDE_OIL_COLUMNS]


# ==================== currency_exchange_rate ====================

_CURRENCY_COLUMNS = [
    "date",
    "usd_cny",
    "eur_cny",
    "gbp_cny",
    "jpy_cny",
    "hkd_cny",
    "_source",
]
_CURRENCY_MAP = {
    "美元": "usd_cny",
    "欧元": "eur_cny",
    "英镑": "gbp_cny",
    "日元": "jpy_cny",
    "港币": "hkd_cny",
}


def _fetch_currency_exchange_rate(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.currency_boc_sina(symbol=货币中文名)，
    "央行中间价"是 100 外币兑人民币，除以 100 得到 1 外币兑人民币。修复旧
    adapter 硬编码 start_date="20200101"/end_date="20260511" 的问题——改用
    调用方传入的真实区间（真实验证过 YYYYMMDD 格式能正常返回数据）。
    """
    import akshare as ak
    import pandas as pd

    from ...core.date_utils import tushare_date

    ts_start = tushare_date(start) if start else "20180101"
    ts_end = tushare_date(end) if end else "20500101"

    result = pd.DataFrame()
    for cur_name, col_name in _CURRENCY_MAP.items():
        try:
            df_cur = ak.currency_boc_sina(
                symbol=cur_name, start_date=ts_start, end_date=ts_end
            )
        except Exception:
            continue
        if df_cur is None or df_cur.empty or "央行中间价" not in df_cur.columns:
            continue
        df_cur["date"] = pd.to_datetime(df_cur["日期"], errors="coerce")
        df_cur = df_cur.dropna(subset=["date"]).set_index("date")
        df_cur[col_name] = pd.to_numeric(df_cur["央行中间价"], errors="coerce") / 100.0
        if result.empty:
            result = df_cur[[col_name]].copy()
        else:
            result = result.join(df_cur[[col_name]], how="outer")
    if result.empty:
        return pd.DataFrame(columns=_CURRENCY_COLUMNS)
    result = result.sort_index().reset_index()
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")
    result = _filter_range(result, start, end)
    result["_source"] = _SRC_SINA
    keep = [c for c in _CURRENCY_COLUMNS if c in result.columns]
    return result[keep]


# ==================== shibor_rate ====================

_SHIBOR_COLUMNS = [
    "date",
    "shibor_overnight",
    "shibor_1w",
    "shibor_2w",
    "shibor_1m",
    "shibor_3m",
    "shibor_6m",
    "shibor_9m",
    "shibor_1y",
    "_source",
]
_SHIBOR_COL_MAP = {
    "日期": "date",
    "O/N-定价": "shibor_overnight",
    "1W-定价": "shibor_1w",
    "2W-定价": "shibor_2w",
    "1M-定价": "shibor_1m",
    "3M-定价": "shibor_3m",
    "6M-定价": "shibor_6m",
    "9M-定价": "shibor_9m",
    "1Y-定价": "shibor_1y",
}


def _fetch_shibor_rate(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_shibor_all()，返回列（成对
    的 "-定价"/"-涨跌幅"）与 core/store/normalize.py::CHINESE_TO_ENGLISH 里
    登记的别名一致，只取"-定价"这一档，"-涨跌幅"不在 schema 里。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_shibor_all()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_SHIBOR_COLUMNS)
    df = raw.rename(
        columns={k: v for k, v in _SHIBOR_COL_MAP.items() if k in raw.columns}
    )
    if "date" not in df.columns:
        return pd.DataFrame(columns=_SHIBOR_COLUMNS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in _SHIBOR_COL_MAP.values():
        if c != "date" and c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _SHIBOR_COLUMNS if c in df.columns]
    return df[keep]


# ==================== social_financing ====================

_SOCIAL_FINANCING_COLUMNS = [
    "date",
    "total_amount",
    "total_yoy",
    "new_rmb_loans",
    "_source",
]


def _fetch_social_financing(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04，两个端点分别验证）。优先用
    ak.macro_china_new_financial_credit()（数据更新较新）取 total_amount/
    total_yoy，用 ak.macro_china_shrzgm()（有人民币贷款细分，但更新较慢）
    补 new_rmb_loans——双 API 合并逻辑照抄旧 adapter get_social_financing()
    （data/akshare_adapter.py:4171）。
    """
    import akshare as ak
    import pandas as pd

    try:
        df = ak.macro_china_new_financial_credit()
    except Exception:
        df = None

    if df is not None and not df.empty:
        df = df.rename(
            columns={
                "月份": "date",
                "当月": "total_amount",
                "当月-同比增长": "total_yoy",
            }
        )
        if "date" in df.columns:
            df["date"] = _parse_year_month_label(df["date"])
            df = df.dropna(subset=["date"])
        for c in ("total_amount", "total_yoy"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.sort_values("date")
        try:
            df_old = ak.macro_china_shrzgm()
        except Exception:
            df_old = None
        if (
            df_old is not None
            and not df_old.empty
            and "其中-人民币贷款" in df_old.columns
        ):
            df_old = df_old.rename(
                columns={"月份": "date", "其中-人民币贷款": "new_rmb_loans"}
            )
            df_old["date"] = pd.to_datetime(
                df_old["date"], format="%Y%m", errors="coerce"
            )
            df_old = df_old.dropna(subset=["date"])
            df_old["new_rmb_loans"] = pd.to_numeric(
                df_old["new_rmb_loans"], errors="coerce"
            )
            df = df.merge(df_old[["date", "new_rmb_loans"]], on="date", how="left")
    else:
        try:
            df = ak.macro_china_shrzgm()
        except Exception:
            df = None
        if df is None or df.empty:
            return pd.DataFrame(columns=_SOCIAL_FINANCING_COLUMNS)
        df = df.rename(
            columns={
                "月份": "date",
                "社会融资规模增量": "total_amount",
                "其中-人民币贷款": "new_rmb_loans",
            }
        )
        df["date"] = pd.to_datetime(df["date"], format="%Y%m", errors="coerce")
        df = df.dropna(subset=["date"])
        for c in ("total_amount", "new_rmb_loans"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "total_amount" in df.columns:
            df["total_yoy"] = df["total_amount"].pct_change(periods=12) * 100

    for c in _SOCIAL_FINANCING_COLUMNS:
        if c not in df.columns and c != "_source":
            df[c] = pd.NA
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    return df[_SOCIAL_FINANCING_COLUMNS]


# ==================== foreign_trade ====================

_FOREIGN_TRADE_COLUMNS = [
    "date",
    "export_amount",
    "export_yoy",
    "import_amount",
    "import_yoy",
    "trade_balance",
    "_source",
]
_FOREIGN_TRADE_COL_MAP = {
    "月份": "date",
    "当月出口额-金额": "export_amount",
    "当月出口额-同比增长": "export_yoy",
    "当月进口额-金额": "import_amount",
    "当月进口额-同比增长": "import_yoy",
}


def _fetch_foreign_trade(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.macro_china_hgjck()，返回列与旧
    adapter 的 col_map 完全匹配。trade_balance = export_amount -
    import_amount（本地派生，旧 adapter 同样这么算）。"""
    import akshare as ak
    import pandas as pd

    raw = ak.macro_china_hgjck()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_FOREIGN_TRADE_COLUMNS)
    df = raw.rename(
        columns={k: v for k, v in _FOREIGN_TRADE_COL_MAP.items() if k in raw.columns}
    )
    if "date" not in df.columns:
        return pd.DataFrame(columns=_FOREIGN_TRADE_COLUMNS)
    df["date"] = _parse_year_month_label(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("export_amount", "export_yoy", "import_amount", "import_yoy"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "export_amount" in df.columns and "import_amount" in df.columns:
        df["trade_balance"] = df["export_amount"] - df["import_amount"]
    df = _filter_range(df, start, end)
    df["_source"] = _SRC_EM
    keep = [c for c in _FOREIGN_TRADE_COLUMNS if c in df.columns]
    return df[keep]


# ==================== macro_indicator / macro_series（长表 melt） ====================

_MELT_SOURCES: dict[str, tuple[Any, list[str]]] = {
    "cpi": (_fetch_cpi_data, ["cpi_yoy", "cpi_mom", "cpi_level"]),
    "ppi": (_fetch_ppi_data, ["ppi_yoy"]),
    "pmi": (_fetch_pmi_index, ["pmi_manufacturing", "pmi_non_manufacturing"]),
    "m2": (_fetch_m2_supply, ["m2", "m2_yoy", "m1", "m1_yoy", "m0"]),
    "shibor": (_fetch_shibor_rate, list(_SHIBOR_COL_MAP.values())[1:]),
    "gdp": (_fetch_gdp_data, ["gdp", "gdp_yoy"]),
    "gold": (_fetch_gold_price, ["gold_price_usd", "gold_price_cny"]),
    "crude_oil": (_fetch_crude_oil, ["crude_oil_price"]),
    "foreign_trade": (
        _fetch_foreign_trade,
        ["export_amount", "import_amount", "trade_balance"],
    ),
    "social_financing": (_fetch_social_financing, ["total_amount"]),
}


def _melt_macro(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
    *,
    with_source: bool,
) -> pd.DataFrame:
    import pandas as pd

    frames = []
    for fn, cols in _MELT_SOURCES.values():
        df = fn(source, start, end, symbols, adjust)
        if df.empty:
            continue
        for col in cols:
            if col not in df.columns:
                continue
            sub = df[["date", col]].dropna(subset=[col]).rename(columns={col: "value"})
            if sub.empty:
                continue
            sub["indicator"] = col
            frames.append(sub[["date", "indicator", "value"]])
    if not frames:
        cols = (
            ["date", "indicator", "value", "_source"]
            if with_source
            else ["date", "indicator", "value"]
        )
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)
    if with_source:
        out["_source"] = _SRC_EM
    return out


def _fetch_macro_indicator(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """长表 melt，字段级粒度（如 "cpi_yoy"、"shibor_1w"），不复刻旧
    fetcher.py::_fetch_macro 的有损单列启发式，见 `_tushare_macro.py` 同名
    函数的注释（两侧逻辑一致）。"""
    return _melt_macro(source, start, end, symbols, adjust, with_source=True)


def _fetch_macro_series(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """同 macro_indicator，但 schema 没有 _source 列。"""
    return _melt_macro(source, start, end, symbols, adjust, with_source=False)


FETCHERS = {
    "bond_yield": _fetch_bond_yield,
    "cpi_data": _fetch_cpi_data,
    "ppi_data": _fetch_ppi_data,
    "pmi_index": _fetch_pmi_index,
    "gdp_data": _fetch_gdp_data,
    "m2_supply": _fetch_m2_supply,
    "gold_price": _fetch_gold_price,
    "crude_oil": _fetch_crude_oil,
    "currency_exchange_rate": _fetch_currency_exchange_rate,
    "shibor_rate": _fetch_shibor_rate,
    "social_financing": _fetch_social_financing,
    "foreign_trade": _fetch_foreign_trade,
    "macro_indicator": _fetch_macro_indicator,
    "macro_series": _fetch_macro_series,
}
