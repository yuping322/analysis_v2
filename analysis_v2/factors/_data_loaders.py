"""Pure-function ndarray loaders aligned to a daily_ref grid.

Each function takes a ``daily_ref`` DataFrame (OHLCV long-format with [date, symbol])
and returns ``dict[str, np.ndarray]`` where each array has ``len(daily_ref)`` rows.
"""


from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from analysis_v2.data._error import API_EXCEPTIONS

FinancialTable = Literal["income", "balance", "cashflow"]
ReportPeriod = Literal["quarterly", "annual", "ttm"]
IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3", "zhongxin_l1"]


def _standardize_daily_frame(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or getattr(df, "empty", True):
        return None
    if isinstance(df.index, pd.DatetimeIndex):
        out = df.drop(columns=["date"], errors="ignore")
        idx_name = out.index.name
        if idx_name and idx_name in out.columns:
            out = out.drop(columns=[idx_name])
        out = out.reset_index()
        if len(out.columns) > 0 and out.columns[0] != "date":
            out = out.rename(columns={out.columns[0]: "date"})
    elif "date" in df.columns:
        out = df.copy()
    elif "trade_date" in df.columns:
        out = df.rename(columns={"trade_date": "date"}).copy()
    elif "monthend" in df.columns:
        out = df.rename(columns={"monthend": "date"}).copy()
    else:
        return None
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out.sort_values("date")


def _financial_frame_with_pub(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or getattr(df, "empty", True):
        return None
    if "pub_date" in df.columns:
        out = df.copy()
        pub = pd.to_datetime(out["pub_date"], errors="coerce")
        if pub.notna().any():  # pub_date may be all NaT (data quality)
            out["pub_date"] = pub
            return out
        # pub_date all NaT, fall through to reset_index path
        df = out.drop(columns=["pub_date"])
    idx_name = df.index.name
    if idx_name is not None and idx_name in df.columns:
        df = df.rename_axis(index="_idx_renamed")
    work = df.reset_index(drop=False)
    if "pub_date" in work.columns:
        dt = pd.to_datetime(work["pub_date"], errors="coerce")
    elif "notice_date" in work.columns:
        dt = pd.to_datetime(work["notice_date"], errors="coerce")
    elif "date" in work.columns:
        dt = pd.to_datetime(work["date"], errors="coerce")
    elif "report_date" in work.columns:
        dt = pd.to_datetime(work["report_date"], errors="coerce")
    else:
        cand = work.iloc[:, 0]
        dt = pd.to_datetime(cand, errors="coerce")
    bad = getattr(dt, "isna", lambda: ())()
    try:
        n_bad = int(bad.sum())  # type: ignore[union-attr]
    except TypeError:
        n_bad = int(pd.Series(dt).isna().sum())
    if n_bad == len(dt):
        return None
    out = work.copy()
    out["pub_date"] = dt
    return out


def _merge_financial_tables(
    sym_data: dict[FinancialTable, pd.DataFrame],
    fields: set[str] | None,
) -> pd.DataFrame | None:
    prefix_map: dict[FinancialTable, str] = {
        "income": "income_",
        "balance": "",
        "cashflow": "cf_",
    }
    all_parts: dict[str, pd.Series] = {}
    for table_name, df in sym_data.items():
        framed = _financial_frame_with_pub(df)
        if framed is None or framed.empty:
            continue
        # 同一 symbol 同一 pub_date 多行（季度财报多次更新/不同口径），
        # 每列首个非 NaN 合并成一行；否则下游构造 DataFrame 时
        # 同 index 会触发 "cannot reindex on an axis with duplicate labels"。
        if framed["pub_date"].duplicated().any():
            framed = _coalesce_duplicate_pub_dates(framed)
        prefix = prefix_map.get(table_name, f"{table_name}_")
        idx = pd.to_datetime(framed["pub_date"], errors="coerce")
        for col in framed.columns:
            if col == "pub_date":
                continue
            prefixed = prefix + col
            if fields is not None and col not in fields and prefixed not in fields:
                continue
            key = prefixed
            all_parts[key] = pd.Series(framed[col].to_numpy(), index=idx)
    if not all_parts:
        return None
    frame = pd.DataFrame(all_parts).sort_index()
    # 跨 table 同一 pub_date 也可能产生重复 index（income/balance/cashflow
    # 共享报告期但 column 不同）。groupby(level=0).first() 取每列首个非 NaN。
    if frame.index.duplicated().any():
        frame = frame.groupby(level=0).first()
    return frame


def _coalesce_duplicate_pub_dates(framed):
    """把同一 pub_date 多行合并为单行：每列取首个非 NaN。"""
    import numpy as np

    def _first_non_null(s):
        dropped = s.dropna()
        if not dropped.empty:
            return dropped.iloc[0]
        return s.iloc[0] if not s.empty else np.nan

    grouped = framed.groupby("pub_date", sort=False, as_index=False).agg(
        _first_non_null
    )
    return grouped.reindex(columns=framed.columns)


if TYPE_CHECKING:
    from analysis_v2.core.types import DataSourceLike as AbstractDataSource

logger = logging.getLogger(__name__)


def _date_str(dt: pd.Timestamp | None) -> str | None:
    if dt is None:
        return None
    return str(dt.date())


def _align_to_ref(
    df: pd.DataFrame,
    sym: str,
    daily_ref: pd.DataFrame,
    ref_idx: pd.MultiIndex,
) -> tuple[pd.DataFrame, pd.MultiIndex]:
    """Align a date-indexed DataFrame to the daily_ref grid for one symbol.

    Symbol comparison is case-insensitive — daily_ref may carry either case
    depending on which loader populated it, so we lowercase both sides.
    """
    sym_mask = daily_ref["symbol"].str.lower() == str(sym).lower()
    sym_dates = pd.DatetimeIndex(daily_ref.loc[sym_mask, "date"].to_numpy())
    sym_ref_idx = ref_idx[sym_mask.values]
    union_idx = df.index.union(sym_dates).sort_values()
    aligned = df.reindex(union_idx).ffill().reindex(sym_dates)
    return aligned, sym_ref_idx


def _broadcast_to_ref(
    daily_data: pd.DataFrame,
    daily_ref: pd.DataFrame,
    prefix: str = "",
) -> dict[str, np.ndarray]:
    """Broadcast date-indexed daily data to the daily_ref grid."""
    std = _standardize_daily_frame(daily_data)
    if std is None:
        return {}
    numeric_cols = [
        c for c in std.columns if c != "date" and pd.api.types.is_numeric_dtype(std[c])
    ]
    if not numeric_cols:
        return {}
    ref_dates = pd.DatetimeIndex(
        sorted(pd.to_datetime(daily_ref["date"].unique(), format="mixed"))
    )
    feat = (
        std.drop_duplicates(subset=["date"])
        .set_index("date")[numeric_cols]
        .sort_index()
    )
    feat = feat.reindex(ref_dates.union(feat.index)).ffill().reindex(ref_dates)
    daily_ref_dt = pd.to_datetime(daily_ref["date"].to_numpy(), format="mixed")
    result: dict[str, np.ndarray] = {}
    for col in numeric_cols:
        prefixed = f"{prefix}{col}"
        lookup = dict(zip(feat.index, feat[col].to_numpy(), strict=False))
        vals = np.array([lookup.get(d, np.nan) for d in daily_ref_dt], dtype=float)
        result[prefixed] = vals
    return result


def load_financial_columns(
    symbols: list[str],
    start_dt: pd.Timestamp | None,
    end_dt: pd.Timestamp | None,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
    fields: set[str] | None = None,
    period: ReportPeriod = "quarterly",
    normalize_tables: bool = False,
) -> dict[str, np.ndarray]:
    """Load financial data (income/balance/cashflow), align to daily_ref grid.

    Per symbol: fetch three tables, merge via ``_merge_financial_tables``,
    align by pub_date → trading dates with forward fill.

    Includes ``_report_month`` key with report-period month (3/6/9/12).
    """
    if daily_ref.empty:
        return {}

    income_map = data_source.get_financial_batch(symbols, "income", period=period)
    balance_map = data_source.get_financial_batch(symbols, "balance", period=period)
    cash_map = data_source.get_financial_batch(symbols, "cashflow", period=period)

    traders: dict[FinancialTable, Any] | None = None
    if normalize_tables:
        from analysis_v2.factors import financials as fin

        traders = {
            "income": fin._normalize_income,
            "balance": fin._normalize_balance,
            "cashflow": fin._normalize_cashflow,
        }

    ref_idx = pd.MultiIndex.from_frame(daily_ref[["date", "symbol"]])
    all_series: dict[str, list[pd.Series]] = {}
    all_rm: list[pd.Series] = []

    for sym in symbols:
        sym_data: dict[FinancialTable, pd.DataFrame] = {}
        if sym in income_map:
            sym_data["income"] = income_map[sym]
        if sym in balance_map:
            sym_data["balance"] = balance_map[sym]
        if sym in cash_map:
            sym_data["cashflow"] = cash_map[sym]
        if not sym_data:
            continue

        # Extract report_month from raw data (before normalization)
        rm_series: pd.Series | None = None
        for tbl in sym_data.values():
            framed = _financial_frame_with_pub(tbl)
            if framed is None:
                continue
            pub = pd.to_datetime(framed["pub_date"], errors="coerce")
            if "report_date" in framed.columns:
                # 有独立的报告期字段（公告日 pub_date 跟报告期 report_date
                # 不是同一天）——用它算 report_month（3/6/9/12），这才是真实的
                # 报告期，不是公告日期。
                rd = pd.to_datetime(framed["report_date"], errors="coerce")
            else:
                # 没有独立 report_date 列的数据源（如 MockDataSource，报告期
                # 直接就是原始索引，_financial_frame_with_pub 已经把它当
                # pub_date 用了）——退化成用 pub_date 本身推 report_month，
                # 好过整个 _report_months 数组全 NaN（会让下游所有
                # TTM/YoY/QoQ 向量化计算直接失效）。
                rd = pub
            rm = pd.Series(rd.dt.month.astype(float).values, index=pub).sort_index()
            rm_series = rm
            break

        if normalize_tables and traders is not None:
            for lbl in ("income", "balance", "cashflow"):
                raw_t = sym_data.get(lbl)
                if raw_t is None:
                    continue
                fn = traders[lbl]
                norm_df = fn(raw_t)
                if norm_df is not None and not getattr(norm_df, "empty", True):
                    sym_data[lbl] = norm_df

        combined = _merge_financial_tables(sym_data, fields)
        if combined is None or combined.empty:
            continue

        if start_dt is not None:
            combined = combined.loc[combined.index >= start_dt]
        if end_dt is not None:
            combined = combined.loc[combined.index <= end_dt]
        if combined.empty:
            continue

        aligned, sym_ref_idx = _align_to_ref(combined, sym, daily_ref, ref_idx)

        for col in aligned.columns:
            if col not in all_series:
                all_series[col] = []
            all_series[col].append(
                pd.Series(aligned[col].to_numpy(), index=sym_ref_idx),
            )

        if rm_series is not None:
            rm_df = rm_series.to_frame()
            # 同 symbol 同一 pub_date 多行（财报多次更新）必须先 de-dup
            if rm_df.index.duplicated().any():
                rm_df = rm_df.groupby(level=0).first()
            rm_aligned, _ = _align_to_ref(rm_df, sym, daily_ref, ref_idx)
            all_rm.append(pd.Series(rm_aligned.iloc[:, 0].to_numpy(), index=sym_ref_idx))

    result: dict[str, np.ndarray] = {}
    for col, series_list in all_series.items():
        combined_s = pd.concat(series_list)
        result[col] = combined_s.reindex(ref_idx).values

    if all_rm:
        combined_rm = pd.concat(all_rm)
        result["_report_month"] = combined_rm.reindex(ref_idx).values

    return result


def load_valuation_columns(
    symbols: list[str],
    start_dt: pd.Timestamp | None,
    end_dt: pd.Timestamp | None,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
    fields: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load valuation data, align to daily_ref grid."""
    if daily_ref.empty:
        return {}

    ref_idx = pd.MultiIndex.from_frame(daily_ref[["date", "symbol"]])
    all_series: dict[str, list[pd.Series]] = {}
    start_str = _date_str(start_dt)
    end_str = _date_str(end_dt)

    # Try batch path for SessionDataSource
    from analysis_v2.data.session_cache import SessionDataSource

    if isinstance(data_source, SessionDataSource) and end_str:
        batch = data_source.get_valuation_batch(
            symbols,
            end_str,
            lookback_months=24,
        )
        if batch:
            for sym in symbols:
                sym_l = str(sym).lower()
                raw = batch.get(sym_l)
                if raw is None or getattr(raw, "empty", True):
                    continue
                aligned, sym_ref_idx = _align_to_ref(raw, sym, daily_ref, ref_idx)
                if fields is not None:
                    keep = [c for c in aligned.columns if c in fields]
                    aligned = aligned[keep]
                    if aligned.empty:
                        continue
                for col in aligned.columns:
                    if col not in all_series:
                        all_series[col] = []
                    all_series[col].append(
                        pd.Series(aligned[col].to_numpy(), index=sym_ref_idx),
                    )
            result: dict[str, np.ndarray] = {}
            for col, series_list in all_series.items():
                combined_s = pd.concat(series_list)
                result[col] = combined_s.reindex(ref_idx).values
            return result

    for sym in symbols:
        try:
            raw = data_source.get_valuation(
                sym,
                start_date=start_str,
                end_date=end_str,
            )
        except API_EXCEPTIONS:
            continue
        if raw is None or getattr(raw, "empty", True):
            continue
        if not isinstance(raw, pd.DataFrame):
            continue
        if isinstance(raw.index, pd.DatetimeIndex):
            df = raw.sort_index()
        elif "date" in raw.columns:
            dt_idx = pd.to_datetime(raw["date"], errors="coerce")
            df = raw.set_index(dt_idx).sort_index()
        else:
            continue

        aligned, sym_ref_idx = _align_to_ref(df, sym, daily_ref, ref_idx)

        if fields is not None:
            keep = [c for c in aligned.columns if c in fields]
            aligned = aligned[keep]
            if aligned.empty:
                continue

        for col in aligned.columns:
            if col not in all_series:
                all_series[col] = []
            all_series[col].append(
                pd.Series(aligned[col].to_numpy(), index=sym_ref_idx),
            )

    result: dict[str, np.ndarray] = {}
    for col, series_list in all_series.items():
        combined_s = pd.concat(series_list)
        result[col] = combined_s.reindex(ref_idx).values
    return result


def load_broadcast_columns(
    _symbols: list[str],
    start_dt: pd.Timestamp | None,
    end_dt: pd.Timestamp | None,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
    include_macro: bool = False,
    include_sentiment: bool = False,
    include_news: bool = False,
    include_index: bool = False,
) -> dict[str, np.ndarray]:
    """Load broadcast data (macro/sentiment/news/index), broadcast to all symbols."""
    if daily_ref.empty:
        return {}

    result: dict[str, np.ndarray] = {}
    start_str = _date_str(start_dt)
    end_str = _date_str(end_dt)

    if include_macro:
        try:
            macro = data_source.get_macro_series(
                ["cpi", "ppi", "m2", "shibor"],
                start_date=start_str,
                end_date=end_str,
            )
        except API_EXCEPTIONS:
            macro = None
        if macro is not None and not getattr(macro, "empty", True):
            result.update(_broadcast_to_ref(macro, daily_ref, "macro_"))

    if include_sentiment:
        try:
            nm = data_source.get_north_money(
                start_date=start_str,
                end_date=end_str,
            )
        except API_EXCEPTIONS:
            nm = None
        if nm is not None and not getattr(nm, "empty", True):
            result.update(_broadcast_to_ref(nm, daily_ref, "sentiment_"))

    if include_news:
        try:
            news = data_source.get_news_sentiment_daily(
                symbol=None,
                start_date=start_str,
                end_date=end_str,
            )
        except API_EXCEPTIONS:
            news = None
        if news is not None and not getattr(news, "empty", True):
            result.update(_broadcast_to_ref(news, daily_ref, "news_"))

    if include_index:
        # Include the warmup rows of the price panel for rolling exposures.
        index_start = _date_str(pd.Timestamp(daily_ref["date"].min())) if not daily_ref.empty else start_str
        index_codes = ["000300.SH", "000001.SH"]
        frames: list[pd.DataFrame] = []
        for code in index_codes:
            try:
                idf = data_source.get_index_daily(
                    code,
                    start_date=index_start,
                    end_date=end_str,
                )
            except API_EXCEPTIONS:
                continue
            if idf is None or getattr(idf, "empty", True):
                continue
            idf = _standardize_daily_frame(idf)
            if idf is None:
                continue
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in idf.columns:
                    idf = idf.rename(columns={col: f"index_{col}"})
            frames.append(idf)
        if frames:
            combined = frames[0].drop_duplicates(subset=["date"]).set_index("date")
            for f in frames[1:]:
                combined = combined.combine_first(
                    f.drop_duplicates(subset=["date"]).set_index("date")
                )
            combined = combined.reset_index()
            result.update(_broadcast_to_ref(combined, daily_ref, ""))

    return result


def load_events_columns(
    symbols: list[str],
    _start_dt: pd.Timestamp | None,
    end_dt: pd.Timestamp | None,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Load event data, align to daily_ref grid.

    Fetches shareholder, equity_pledge, restricted_release, performance_forecast,
    repurchase, audit_opinion, and dividend data.  Each column gets an
    ``events_{type}_`` prefix to prevent collisions.
    """
    if daily_ref.empty:
        return {}

    ref_idx = pd.MultiIndex.from_frame(daily_ref[["date", "symbol"]])
    trading_dates_set = set(pd.to_datetime(daily_ref["date"].unique(), format="mixed"))
    all_series: dict[str, pd.Series] = {}

    def _process(
        prefix: str,
        sym: str,
        df: pd.DataFrame,
    ) -> None:
        std = _standardize_daily_frame(df)
        if std is None:
            return
        dt = pd.to_datetime(std["date"].to_numpy())
        mask = np.array([d in trading_dates_set for d in dt])
        if not mask.any():
            return
        dt = dt[mask]
        std = std.iloc[mask]
        for col in std.columns:
            if col in ("date", "symbol"):
                continue
            key = f"events_{prefix}_{col}"
            idx = pd.MultiIndex.from_arrays([dt, [sym] * len(std)])
            s = pd.Series(std[col].to_numpy(), index=idx)
            if key in all_series:
                all_series[key] = pd.concat([all_series[key], s])
            else:
                all_series[key] = s

    end_str = _date_str(end_dt)

    # Shareholder
    for sym in symbols:
        try:
            df = data_source.get_shareholder_data(sym, end_date=end_str)
        except API_EXCEPTIONS:
            continue
        if df is not None and not getattr(df, "empty", True):
            _process("shareholder", sym, df)

    # Equity pledge
    for sym in symbols:
        try:
            df = data_source.get_equity_pledge(sym)
        except API_EXCEPTIONS:
            continue
        if df is not None and not getattr(df, "empty", True):
            _process("pledge", sym, df)

    # Restricted release (global query, filter by symbol)
    try:
        rr_df = data_source.get_restricted_release(symbol=None)
    except API_EXCEPTIONS:
        pass
    else:
        if rr_df is not None and not getattr(rr_df, "empty", True):
            if "symbol" in rr_df.columns:
                rr_df = rr_df[rr_df["symbol"].isin(symbols)]
                for sym in symbols:
                    sym_rr = rr_df[rr_df["symbol"] == sym]
                    if not sym_rr.empty:
                        _process("restricted", sym, sym_rr)

    # Performance forecast
    for sym in symbols:
        try:
            df = data_source.get_performance_forecast(sym)
        except API_EXCEPTIONS:
            continue
        if df is not None and not getattr(df, "empty", True):
            _process("forecast", sym, df)

    # Repurchase
    for sym in symbols:
        try:
            df = data_source.get_repurchase_data(sym)
        except API_EXCEPTIONS:
            continue
        if df is not None and not getattr(df, "empty", True):
            _process("repurchase", sym, df)

    # Audit opinion
    for sym in symbols:
        try:
            df = data_source.get_audit_opinion(sym)
        except API_EXCEPTIONS:
            continue
        if df is not None and not getattr(df, "empty", True):
            _process("audit", sym, df)

    # Dividend
    for sym in symbols:
        try:
            df = data_source.get_dividend(sym)
        except API_EXCEPTIONS:
            continue
        if df is not None and not getattr(df, "empty", True):
            _process("dividend", sym, df)

    result: dict[str, np.ndarray] = {}
    for key, s in all_series.items():
        result[key] = s.reindex(ref_idx).values
    return result


def load_industry_columns(
    symbols: list[str],
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
    level: IndustryLevel = "sw_l1",
) -> dict[str, np.ndarray]:
    """Load industry classification, one-hot encode, align to daily_ref grid."""
    if daily_ref.empty:
        return {}

    try:
        raw = data_source.get_industry_classification(symbols, level=level)
    except API_EXCEPTIONS:
        return {}
    if raw is None or getattr(raw, "empty", True) or "symbol" not in raw.columns:
        return {}

    if "industry" not in raw.columns and len(raw.columns) >= 2:
        sym_col = "symbol" if "symbol" in raw.columns else raw.columns[0]
        ind_cols = [c for c in raw.columns if "industry" in str(c).lower()]
        if ind_cols:
            raw = raw[[sym_col, ind_cols[0]]].copy()
            raw.columns = ["symbol", "industry"]
        elif raw.shape[1] == 2:
            tmp = raw.copy()
            tmp.columns = ["symbol", "industry"]
            raw = tmp
        else:
            return {}

    industry_map = dict(
        zip(raw["symbol"].astype(str), raw["industry"].astype(str), strict=False),
    )

    if level == "sw_l1":
        from analysis_v2.factors.industry import (
            SHENWAN_L1_INDUSTRIES,
            normalize_industry_name,
        )

        norm_map = {s: normalize_industry_name(v) for s, v in industry_map.items()}
        industry_keys = SHENWAN_L1_INDUSTRIES
    else:
        norm_map = industry_map
        unique_industries = sorted(set(norm_map.values()) - {"Unknown", ""})
        industry_keys = {k: k for k in unique_industries}

    sym_str = daily_ref["symbol"].astype(str).values
    ind_names = np.array([norm_map.get(s, "") for s in sym_str], dtype=object)

    result: dict[str, np.ndarray] = {
        "industry_name": ind_names,
    }
    for cn in industry_keys:
        result[f"industry_{cn}"] = np.where(ind_names == cn, 1.0, 0.0)

    return result


def load_analyst_columns(
    symbols: list[str],
    start_dt: pd.Timestamp | None,
    end_dt: pd.Timestamp | None,
    data_source: AbstractDataSource,
    daily_ref: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Load analyst forecast data, align to daily_ref grid.

    Fetches analyst consensus forecasts and aligns columns like
    ``analyst_eps_mean``, ``analyst_revenue_mean`` etc. to
    the ``daily_ref`` (date, symbol) grid.
    """
    if daily_ref.empty:
        return {}

    ref_idx = pd.MultiIndex.from_frame(daily_ref[["date", "symbol"]])
    all_series: dict[str, list[pd.Series]] = {}

    _start_str = _date_str(start_dt)
    _end_str = _date_str(end_dt)

    for sym in symbols:
        try:
            raw = data_source.get_analyst_forecast(
                sym,
                start_date=_start_str,
                end_date=_end_str,
            )
        except API_EXCEPTIONS:
            continue
        if raw is None or getattr(raw, "empty", True):
            continue
        std = _standardize_daily_frame(raw)
        if std is None or std.empty:
            continue

        aligned, sym_ref_idx = _align_to_ref(
            std.set_index("date"), sym, daily_ref, ref_idx
        )

        for col in aligned.columns:
            if col == "symbol":
                continue
            key = f"analyst_{col}"
            if key not in all_series:
                all_series[key] = []
            all_series[key].append(
                pd.Series(aligned[col].to_numpy(), index=sym_ref_idx),
            )

    result: dict[str, np.ndarray] = {}
    for col, series_list in all_series.items():
        combined_s = pd.concat(series_list)
        result[col] = combined_s.reindex(ref_idx).values
    return result
