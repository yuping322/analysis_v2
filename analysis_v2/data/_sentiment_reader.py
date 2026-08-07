"""三张情感聚合表（news_sentiment_daily/industry_news_sentiment/
concept_sentiment）的只读辅助——直接读本地已落盘 parquet 缓存，不是远程
调用。P6-B1（2026-08-07）从 `storage.py::StorageDataSource` 对应的三个
方法搬来（那几个方法本来就是"读缓存再转手返回"，不需要完整的
`StorageDataSource` 包装类），供 `akshare_adapter.py`/`tushare_adapter.py`
共用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

_TABLE_NAMES = {
    "news_sentiment_daily",
    "industry_news_sentiment",
    "concept_sentiment",
}


def _norm_symbol(sym: str | None) -> str | None:
    """搬自 storage.py（原样保留，未简化）：把代码归一化成 6 位数字。"""
    if sym is None:
        return None
    sym = str(sym).strip()
    if sym.startswith(("sz", "sh", "bj")):
        return sym[2:].zfill(6)
    if sym.startswith(("sz.", "sh.")):
        return sym.replace(".", "")
    if "." in sym:
        code, _ = sym.split(".", maxsplit=1)
        return code.zfill(6)
    return sym.zfill(6) if sym.isdigit() else sym


def _symbol_variants(sym: str) -> list[str]:
    """搬自 storage.py（原样保留）：枚举代码在落盘数据里可能出现的全部格式
    （sz000001/000001.SZ/000001/SZ000001 等），供 WHERE IN 匹配用——落盘时
    不同来源/年代写入的 symbol 列格式并不统一。
    """
    norm = _norm_symbol(sym)
    variants = [sym, norm]
    if "." in sym:
        code, suffix = sym.split(".", maxsplit=1)
        suffix_upper = suffix.upper()
        suffix_lower = suffix.lower()
        variants.extend([f"sz{code}", f"sh{code}", code])
        variants.extend([f"SZ{code}", f"SH{code}", f"{code}.{suffix_upper}"])
        variants.extend([f"{code}.{suffix_lower}"])
    elif sym.isdigit() and len(sym) == 6:
        variants.extend([f"sz{sym}", f"sh{sym}", f"SZ{sym}", f"SH{sym}"])
        variants.extend([f"{sym}.SZ", f"{sym}.SH", f"{sym}.sz", f"{sym}.sh"])
    seen = set()
    result = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            result.append(v)
    return result


def _infer_exchange_suffix(code: str) -> str:
    """搬自 storage.py（原样保留）：给纯 6 位代码补交易所后缀。"""
    code = str(code).strip().upper()
    if "." in code:
        return code
    if code.startswith(("8", "4")) or code.startswith("92"):
        return f"{code}.BJ"
    if code.startswith(("6", "9")):
        return f"{code}.SH"
    if code.startswith(("0", "3")):
        return f"{code}.SZ"
    return code


def _set_date_index(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """搬自 storage.py（原样保留）：按 (symbol,)date[,adjust][,indicator]
    [,index_code] 去重后把 date 设为 DatetimeIndex。"""
    import pandas as pd  # noqa: PLC0415

    if df.empty or col not in df.columns:
        return df
    dedup_cols = [col]
    if "symbol" in df.columns:
        dedup_cols = ["symbol", col]
    if "adjust" in df.columns:
        dedup_cols.append("adjust")
    if "indicator" in df.columns:
        dedup_cols.append("indicator")
    if "index_code" in df.columns:
        dedup_cols.append("index_code")
    df = df.drop_duplicates(subset=dedup_cols, keep="last")
    return df.set_index(pd.to_datetime(df[col]))


def _read_sentiment_table(
    table: str,
    *,
    symbol_col_value: str | None = None,
    industry: str | None = None,
    concept: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    import pandas as pd  # noqa: PLC0415

    from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: PLC0415
    from analysis_v2.core.store import StoreManager  # noqa: PLC0415
    from analysis_v2.schemas import TABLES  # noqa: PLC0415

    assert table in _TABLE_NAMES  # noqa: S101

    where: dict = {}
    if symbol_col_value is not None:
        variants = _symbol_variants(symbol_col_value)
        if variants:
            where["symbol"] = variants
    if industry is not None:
        where["industry"] = industry
    if concept is not None:
        where["concept"] = concept
    if end_date:
        where["date"] = (None, end_date)
    if start_date:
        where["date"] = (start_date, end_date) if end_date else (start_date, None)

    manager = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)
    try:
        df = manager.read(table, where=where, order_by=["date DESC"])
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    if table == "news_sentiment_daily" and "symbol" in df.columns:
        df["symbol"] = df["symbol"].apply(_infer_exchange_suffix)
    if "date" in df.columns:
        return _set_date_index(df, "date")
    return df
