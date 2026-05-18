"""
DataLoader — 因子面板和大盘数据加载

从 data_cache 读取 parquet 文件，构建评估所需的 date×symbol 面板格式。
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.evaluation.data import align_panels as _data_align

logger = logging.getLogger(__name__)

META_COLUMNS = frozenset({"date", "symbol"})


class DataLoader:
    """
    数据加载器。

    从 data_cache 加载因子面板和收盘价面板，
    统一输出为 date×symbol 格式的 DataFrame。
    """

    def __init__(self, factor_dir: str | Path, market_dir: str | Path):
        self.factor_dir = Path(factor_dir)
        self.market_dir = Path(market_dir)
        self._schema_cache: dict[str, set[str]] = {}

    # ── 收盘价面板 ─────────────────────────────────────────────

    def load_close_panel(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        加载收盘价面板 (date × symbol)。

        从 market_data/daily/stock_daily/date=YYYY-MM-DD/data.parquet 读取。

        Args:
            start_date: 起始日期 (含)，格式 YYYY-MM-DD
            end_date: 截止日期 (含)，格式 YYYY-MM-DD

        Returns:
            pd.DataFrame: index=date, columns=symbols, values=close
        """
        pattern = str(self.market_dir / "date=*" / "data*.parquet")
        date_dirs = sorted(glob.glob(pattern))

        close_series: dict[str, pd.Series] = {}
        for fp in date_dirs:
            date_str = self._extract_hive_date(fp)
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue

            try:
                df = pd.read_parquet(fp)
                if "close" not in df.columns or df.empty:
                    continue
                close_series[date_str] = df.drop_duplicates(subset="symbol").set_index("symbol")["close"]
            except Exception as e:
                logger.debug("Failed to read %s: %s", fp, e)
                continue

        if not close_series:
            logger.warning("No close data loaded from %s", self.market_dir)
            return pd.DataFrame()

        panel = pd.DataFrame(close_series).T
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        panel.columns = panel.columns.astype(str)
        panel = panel.sort_index().sort_index(axis=1)
        logger.info(
            "Close panel loaded: %s (dates=%d, stocks=%d)",
            panel.shape,
            panel.shape[0],
            panel.shape[1],
        )
        return panel

    def load_extended_panel(
        self,
        columns: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Load multi-column panel for expression evaluation.

        Loads all standard market columns (close, open, high, low, volume, etc.)
        and pivots them into a date x symbol x field panel. Expressions can reference
        any column by name.

        Args:
            columns: List of columns to load (default: all standard columns).
                Supported: close, open, high, low, volume, amount, turnover_rate.
            start_date: Start date (YYYY-MM-DD, inclusive)
            end_date: End date (YYYY-MM-DD, inclusive)

        Returns:
            pd.DataFrame: index=date, columns=symbol, values=close (main panel for eval)
            Side-effect: sets self._raw_columns dict for eval_on_panel access
        """
        default_cols = ["close", "open", "high", "low", "volume", "amount", "turnover_rate"]
        columns = columns or default_cols

        pattern = str(self.market_dir / "date=*" / "data*.parquet")
        date_dirs = sorted(glob.glob(pattern))

        # Read all columns per date in one pass
        per_date: dict[str, pd.DataFrame] = {}
        for fp in date_dirs:
            date_str = self._extract_hive_date(fp)
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue

            try:
                df = pd.read_parquet(fp)
                df = df[["symbol"] + [c for c in columns if c in df.columns]].copy()
                df = df.drop_duplicates(subset=["symbol"], keep="first")
                df = df.set_index("symbol")
                per_date[date_str] = df
            except Exception as e:
                logger.debug("Failed to read %s: %s", fp, e)
                continue

        if not per_date:
            logger.warning("No data loaded from %s", self.market_dir)
            self._raw_columns = {}
            return pd.DataFrame()

        # Build multi-index columns panel: each column becomes a sub-column
        # For backwards compatibility with eval_on_panel, keep the primary close panel
        # and store additional columns in _raw_columns dict for eval_on_panel lookup
        first_date = sorted(per_date.keys())[0]
        all_symbols = set()
        for df in per_date.values():
            all_symbols.update(df.index)
        all_symbols = sorted(all_symbols)

        # Primary panel: close prices
        close_data: dict[str, pd.Series] = {}
        vol_data: dict[str, pd.Series] = {}
        for date_str, df in per_date.items():
            close_data[date_str] = df["close"] if "close" in df.columns else pd.Series(dtype=float)
            if "volume" in df.columns:
                vol_data[date_str] = df["volume"]

        panel = pd.DataFrame(close_data).T
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        panel.columns = panel.columns.astype(str)
        panel = panel.sort_index().sort_index(axis=1)

        # Store all columns for expression evaluation
        self._raw_columns = {}
        for col in columns:
            col_data: dict[str, pd.Series] = {}
            for date_str, df in per_date.items():
                if col in df.columns:
                    col_data[date_str] = df[col]
                else:
                    col_data[date_str] = pd.Series(dtype=float)
            self._raw_columns[col] = pd.DataFrame(col_data).T
            self._raw_columns[col].index = pd.to_datetime(self._raw_columns[col].index)
            self._raw_columns[col] = self._raw_columns[col].sort_index().sort_index(axis=1)

        logger.info(
            "Extended panel loaded: %s (dates=%d, stocks=%d, cols=%s)",
            panel.shape,
            panel.shape[0],
            panel.shape[1],
            list(self._raw_columns.keys()),
        )
        return panel

    # ── 因子面板 ───────────────────────────────────────────────

    def load_factor_panels(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """
        加载指定因子的面板数据。

        Args:
            factor_names: 要加载的因子名列表
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)

        Returns:
            {factor_name: pd.DataFrame(date × symbol)}
        """
        if not factor_names:
            return {}

        import pyarrow.parquet as pq

        # 收集需要读取的 parquet 文件
        parquet_files = sorted(
            glob.glob(str(self.factor_dir / "*" / "*" / "factors.parquet"))
        )

        # 按日期过滤
        filtered_files = self._filter_by_date(parquet_files, start_date, end_date)

        # 分批读取，每批只读需要的列
        raw: dict[str, dict[str, pd.Series]] = {}

        for fp in filtered_files:
            try:
                date_str = self._extract_date_from_path(fp)
                if fp not in self._schema_cache:
                    self._schema_cache[fp] = set(pq.read_schema(fp).names)
                existing = self._schema_cache[fp]
                cols_to_read = ["date", "symbol"] + [
                    f for f in factor_names if f in existing
                ]

                if len(cols_to_read) <= 2:
                    continue  # 没有任何需要的因子在这个文件中

                df = pd.read_parquet(fp, columns=cols_to_read)
                if df.empty:
                    continue

                df = df.drop_duplicates(subset=["symbol"], keep="first")
                idx = df.set_index("symbol")
                raw[date_str] = {
                    f: idx[f].dropna() for f in factor_names if f in idx.columns
                }
            except Exception as e:
                logger.debug("Failed to read %s: %s", fp, e)
                continue

        # 转置为 date×symbol 面板
        panels: dict[str, pd.DataFrame] = {}
        for fname in factor_names:
            data = {
                d: ser
                for d, ser_dict in raw.items()
                for ser in [ser_dict.get(fname)]
                if ser is not None
            }
            if not data:
                continue
            clean = {}
            for d, ser in data.items():
                if ser.index.duplicated().any():
                    ser = ser[~ser.index.duplicated(keep="first")]
                ser = ser.dropna()
                clean[d] = ser
            if not clean:
                continue
            panel = pd.DataFrame(
                dict(
                    (
                        k,
                        v.reindex(
                            sorted(set().union(*[v.index for v in clean.values()]))
                        ),
                    )
                    for k, v in clean.items()
                )
            ).T
            panel = panel.dropna(how="all", axis=1)
            panel.index = pd.to_datetime(panel.index)
            panel.index.name = "date"
            panel = panel.sort_index().sort_index(axis=1)
            panels[fname] = panel

        logger.info(
            "Loaded %d factor panels (%d requested)", len(panels), len(factor_names)
        )
        return panels

    # ── 对齐 ───────────────────────────────────────────────────

    @staticmethod
    def align_panels(
        factor_panel: pd.DataFrame,
        close_panel: pd.DataFrame,
        min_dates: int = 30,
        min_stocks: int = 10,
    ) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
        """
        对齐因子面板和收益面板，只保留共有的日期和股票。

        Args:
            factor_panel: 因子面板
            close_panel: 收盘价面板（从中计算收益率）
            min_dates: 最少交易日数
            min_stocks: 最少股票数

        Returns:
            (aligned_factor, aligned_close) 或 (None, None) 如果数据不足
        """
        if factor_panel.empty or close_panel.empty:
            return None, None

        # 计算收益率并委托 data.align_panels 实现
        returns = close_panel.pct_change(fill_method=None).shift(-1).dropna(how="all")
        result = _data_align(
            factor_panel, returns, min_stocks=min_stocks, min_dates=min_dates
        )
        if result[0] is None:
            return None, None
        fp, rp = result
        if isinstance(rp, pd.DataFrame):
            cp = close_panel.loc[rp.index, rp.columns].copy()
        else:
            cp = close_panel.loc[fp.index, fp.columns].copy()
        return fp, cp

    # ── 辅助 ───────────────────────────────────────────────────

    @staticmethod
    def _extract_hive_date(filepath: str) -> str:
        """从 Hive 分区路径提取日期: .../date=YYYY-MM-DD/..."""
        parts = filepath.split("date=")
        if len(parts) >= 2:
            return parts[1].split("/")[0]
        raise ValueError(f"Cannot extract Hive date from: {filepath}")

    @staticmethod
    def _extract_date_from_path(filepath: str) -> str:
        """从 parquet 路径提取日期: .../YYYY/YYYY-MM-DD/factors.parquet"""
        parts = Path(filepath).parts
        for p in parts:
            if len(p) == 10 and p[4] == "-" and p[7] == "-":
                return p
        raise ValueError(f"Cannot extract date from: {filepath}")

    @staticmethod
    def _filter_by_date(
        files: list[str],
        start_date: str | None,
        end_date: str | None,
    ) -> list[str]:
        """按日期范围过滤文件列表"""
        if not start_date and not end_date:
            return files

        result = []
        for fp in files:
            try:
                date_str = DataLoader._extract_date_from_path(fp)
            except ValueError:
                continue
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue
            result.append(fp)
        return result
