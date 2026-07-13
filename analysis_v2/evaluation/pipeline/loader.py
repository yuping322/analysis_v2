"""
DataLoader — 因子面板和大盘数据加载

从 data_cache 读取 parquet 文件，构建评估所需的 date×symbol 面板格式。
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation._constants import (  # noqa: F401
    CSV_NON_FACTOR_COLUMNS,
    META_COLUMNS,
)
from analysis_v2.evaluation.panel_utils import align_panels as _data_align

logger = logging.getLogger(__name__)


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
        self._raw_columns: dict[str, pd.DataFrame] = {}
        self._fc: FactorCache | None = None

    @property
    def _factor_cache(self) -> FactorCache:
        if self._fc is None:
            self._fc = FactorCache()
        return self._fc

    # ── 收盘价面板 ─────────────────────────────────────────────

    def load_close_panel(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """加载收盘价面板 (date × symbol)。

        优先使用 FactorCache，无缓存时 fallback 到手动读 parquet。
        """
        try:
            ohlcv = self._factor_cache.load_market_panel(
                start_date or "2000-01-01",
                end_date or "2030-12-31",
            )
            close = ohlcv.get("close")
            if close is not None and not close.empty:
                close.index = pd.to_datetime(close.index)
                close.index.name = "date"
                close.columns = close.columns.astype(str)
                close = close.sort_index().sort_index(axis=1)
                logger.info("Close panel loaded via FactorCache: %s", close.shape)
                return close
        except Exception as e:
            logger.debug("FactorCache failed, falling back: %s", e)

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
                df["symbol"] = df["symbol"].str.upper()
                close_series[date_str] = df.drop_duplicates(subset="symbol").set_index(
                    "symbol"
                )["close"]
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
        加载多列面板，供表达式求值使用。

        优先使用 FactorCache，无缓存时 fallback 到手动读 parquet。
        """
        default_cols = [
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "turnover_rate",
        ]
        columns = columns or default_cols

        try:
            ohlcv = self._factor_cache.load_market_panel(
                start_date or "2000-01-01",
                end_date or "2030-12-31",
            )
            if ohlcv and "close" in ohlcv:
                close = ohlcv["close"].sort_index().sort_index(axis=1)
                close.index = pd.to_datetime(close.index)
                close.index.name = "date"
                close.columns = close.columns.astype(str)
                self._raw_columns = ohlcv
                logger.info("Extended panel loaded via FactorCache: %s", close.shape)
                return close
        except Exception as e:
            logger.debug("FactorCache failed, falling back: %s", e)

        pattern = str(self.market_dir / "date=*" / "data*.parquet")
        date_dirs = sorted(glob.glob(pattern))

        def _norm_date(d: str) -> str:
            """Normalize YYYYMMDD to YYYY-MM-DD for correct lexicographic comparison."""
            d = d.strip()
            if len(d) == 8 and d.isdigit():
                return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            return d
        start_norm = _norm_date(start_date) if start_date else None
        end_norm = _norm_date(end_date) if end_date else None

        # Read all columns per date in one pass
        per_date: dict[str, pd.DataFrame] = {}
        for fp in date_dirs:
            date_str = self._extract_hive_date(fp)
            if start_norm and date_str < start_norm:
                continue
            if end_norm and date_str > end_norm:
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
        sorted(per_date.keys())[0]
        symbol_set: set[str] = set()
        for df in per_date.values():
            symbol_set.update(df.index)
        sorted(symbol_set)

        # Primary panel: close prices
        close_data: dict[str, pd.Series] = {}
        vol_data: dict[str, pd.Series] = {}
        for date_str, df in per_date.items():
            close_data[date_str] = (
                df["close"] if "close" in df.columns else pd.Series(dtype=float)
            )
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
            self._raw_columns[col] = (
                self._raw_columns[col].sort_index().sort_index(axis=1)
            )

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

        支持两种数据源:
        1. Parquet: {factor_dir}/{category}/{date}/factors.parquet
        2. CSV: {factor_dir}/**/factors_YYYYMMDD.csv (回退)

        Args:
            factor_names: 要加载的因子名列表
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)

        Returns:
            {factor_name: pd.DataFrame(date × symbol)}
        """
        if not factor_names:
            return {}

        # ── 优先尝试 parquet ──
        panels = self._load_factor_panels_from_parquet(
            factor_names, start_date, end_date
        )
        if panels:
            missing = [f for f in factor_names if f not in panels]
            if missing:
                logger.warning(
                    "Factors not found in parquet cache for %s..%s: %s. "
                    "Run 'analysis-v2 factor pool' or 'analysis-v2 factor factor-batch' to compute.",
                    start_date or "all", end_date or "all", missing,
                )
            return panels

        # ── 回退到 CSV ──
        panels = self._load_factor_panels_from_csv(factor_names, start_date, end_date)
        missing = [f for f in factor_names if f not in panels]
        if missing:
            logger.warning(
                "Factors not found in CSV cache for %s..%s: %s. "
                "Run 'analysis-v2 factor pool' or 'analysis-v2 factor factor-batch' to compute.",
                start_date or "all", end_date or "all", missing,
            )
        if panels:
            logger.info(
                "Loaded %d factor panels from CSV (%d requested)",
                len(panels),
                len(factor_names),
            )
        return panels

    # ── 日期分块 ─────────────────────────────────────────────

    @staticmethod
    def _get_date_windows(
        files: list[str],
        chunk_days: int,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> Generator[list[str], None, None]:
        """将文件列表按日期排序后分成 chunk_days 一组。"""
        filtered: list[tuple[str, str]] = []
        for fp in files:
            try:
                date_str = DataLoader._extract_hive_date(fp)
            except (ValueError, IndexError):
                try:
                    date_str = DataLoader._extract_date_from_path(fp)
                except Exception:
                    logger.debug("Cannot extract date from %s, skipping", fp)
                    continue
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue
            filtered.append((date_str, fp))

        filtered.sort(key=lambda x: x[0])
        for i in range(0, len(filtered), chunk_days):
            yield [fp for _, fp in filtered[i : i + chunk_days]]

    # ── 收盘价面板（分块版）──────────────────────────────────

    def load_close_panel_chunked(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        chunk_days: int = 100,
    ) -> Generator[pd.DataFrame, None, None]:
        """分块加载收盘价面板，每块 yield 一个 date×symbol 的 DataFrame。

        Args:
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)
            chunk_days: 每块最多包含的天数，默认 100

        Yields:
            每块一个 date×symbol 的收盘价 DataFrame
        """
        pattern = str(self.market_dir / "date=*" / "data*.parquet")
        all_files = sorted(glob.glob(pattern))

        for file_window in self._get_date_windows(
            all_files, chunk_days, start_date, end_date
        ):
            if not file_window:
                continue
            panel = self._build_close_panel(file_window)
            if panel is not None:
                yield panel

    def _build_close_panel(self, file_window: list[str]) -> pd.DataFrame | None:
        """从一组 parquet 文件构建收盘价面板。"""
        close_series: dict[str, pd.Series] = {}
        for fp in file_window:
            try:
                df = pd.read_parquet(fp)
                if "close" not in df.columns or df.empty:
                    continue
                df["symbol"] = df["symbol"].str.upper()
                date_str = self._extract_hive_date(fp)
                close_series[date_str] = df.drop_duplicates(subset="symbol").set_index(
                    "symbol"
                )["close"]
            except Exception as e:
                logger.debug("Failed to read %s: %s", fp, e)
                continue

        if not close_series:
            return None
        panel = pd.DataFrame(close_series).T
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        panel.columns = panel.columns.astype(str)
        return panel.sort_index().sort_index(axis=1)

    # ── 扩展面板（分块版）────────────────────────────────────

    def load_extended_panel_chunked(
        self,
        columns: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        chunk_days: int = 100,
    ) -> Generator[tuple[pd.DataFrame, dict[str, pd.DataFrame]], None, None]:
        """分块加载扩展面板，每块 yield (close_chunk, raw_columns_chunk)。

        Args:
            columns: 要加载的列列表
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)
            chunk_days: 每块最多包含的天数，默认 100

        Yields:
            (close_chunk, raw_columns_chunk) 元组
        """
        default_cols = [
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "turnover_rate",
        ]
        columns = columns or default_cols

        pattern = str(self.market_dir / "date=*" / "data*.parquet")
        all_files = sorted(glob.glob(pattern))

        for file_window in self._get_date_windows(
            all_files, chunk_days, start_date, end_date
        ):
            if not file_window:
                continue
            result = self._build_extended_panel(file_window, columns)
            if result is not None:
                yield result

    def _build_extended_panel(
        self, file_window: list[str], columns: list[str]
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]] | None:
        """从一组 parquet 文件构建扩展面板。"""
        per_date: dict[str, pd.DataFrame] = {}
        for fp in file_window:
            try:
                df = pd.read_parquet(fp)
                date_str = self._extract_hive_date(fp)
                cols = ["symbol"] + [c for c in columns if c in df.columns]
                if len(cols) <= 1:
                    continue
                chunk = df[cols].drop_duplicates(subset=["symbol"], keep="first")
                per_date[date_str] = chunk.set_index("symbol")
            except Exception as e:
                logger.debug("Failed to read %s: %s", fp, e)
                continue

        if not per_date:
            return None

        close_data = {
            d: df["close"] if "close" in df.columns else pd.Series(dtype=float)
            for d, df in per_date.items()
        }
        panel = pd.DataFrame(close_data).T
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        panel.columns = panel.columns.astype(str)
        panel = panel.sort_index().sort_index(axis=1)

        raw_columns: dict[str, pd.DataFrame] = {}
        for col in columns:
            col_data = {
                d: df[col] if col in df.columns else pd.Series(dtype=float)
                for d, df in per_date.items()
            }
            rc = pd.DataFrame(col_data).T
            rc.index = pd.to_datetime(rc.index)
            raw_columns[col] = rc.sort_index().sort_index(axis=1)

        return panel, raw_columns

    # ── 因子面板（分块版）────────────────────────────────────

    def load_factor_panels_chunked(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        chunk_days: int = 100,
    ) -> Generator[dict[str, pd.DataFrame], None, None]:
        """分块加载因子面板，每块 yield {factor_name: DataFrame(date×symbol)}。

        Args:
            factor_names: 要加载的因子名列表
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)
            chunk_days: 每块最多包含的天数，默认 100

        Yields:
            每块一个 dict，key=因子名，value=该块日期的 date×symbol 面板
        """

        parquet_files = sorted(
            glob.glob(str(self.factor_dir / "*" / "*" / "factors_*.parquet"))
        )
        if not parquet_files or not factor_names:
            return

        for file_window in self._get_date_windows(
            parquet_files, chunk_days, start_date, end_date
        ):
            if not file_window:
                continue
            result = self._build_factor_panels(file_window, factor_names)
            if result:
                yield result

    def _build_factor_panels(
        self, file_window: list[str], factor_names: list[str]
    ) -> dict[str, pd.DataFrame]:
        """从一组 parquet 文件构建因子面板 dict。"""
        import pyarrow.parquet as pq

        raw: dict[str, dict[str, pd.Series]] = {}
        for fp in file_window:
            try:
                date_str = self._extract_date_from_path(fp)
                if fp not in self._schema_cache:
                    self._schema_cache[fp] = set(pq.read_schema(fp).names)
                existing = self._schema_cache[fp]
                cols = ["symbol"] + [f for f in factor_names if f in existing]
                if len(cols) <= 1:
                    continue
                df = pd.read_parquet(fp, columns=cols)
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

        return self._build_panels_from_raw(raw, factor_names)

    def _load_factor_panels_from_parquet(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """从 parquet 文件加载因子面板。

        优先使用 FactorCache，无缓存时 fallback 到手动遍历文件夹。
        """
        if not factor_names:
            return {}

        try:
            panels = self._factor_cache.get_many(
                factor_names,
                start_date or "2000-01-01",
                end_date or "2030-12-31",
            )
            if panels:
                found = {n: p for n, p in panels.items() if p is not None and not p.empty}
                if found and all(n in found for n in factor_names):
                    logger.info("Factor panels loaded via FactorCache: %d factors", len(found))
                    return found
        except Exception as e:
            logger.debug("FactorCache.get_many failed, falling back: %s", e)

        import pyarrow.parquet as pq

        all_files = sorted(
            glob.glob(str(self.factor_dir / "*" / "*" / "factors_*.parquet"))
        )
        if not all_files:
            return {}

        # 1. 按日期范围过滤
        filtered_files = self._filter_by_date(all_files, start_date, end_date)
        if not filtered_files:
            return {}

        # 2. 按类别分组 (factors_momentum.parquet -> momentum)
        category_files: dict[str, list[str]] = {}
        for fp in filtered_files:
            stem = Path(fp).stem
            cat = stem[len("factors_"):] if stem.startswith("factors_") else stem
            category_files.setdefault(cat, []).append(fp)

        # 3. 探针已移除 — 数据循环体中按文件 schema 过滤，避免首尾文件列不完整导致类别被跳过
        relevant_categories = set(category_files.keys())

        # 4. 只读取相关类别文件的因子列
        raw: dict[str, dict[str, pd.Series]] = {}
        total_read = 0
        total_skipped = 0
        for fp in filtered_files:
            stem = Path(fp).stem
            cat = stem[len("factors_"):] if stem.startswith("factors_") else stem
            if cat not in relevant_categories:
                total_skipped += 1
                continue

            try:
                date_str = DataLoader._extract_date_from_path(fp)
                if fp not in self._schema_cache:
                    self._schema_cache[fp] = set(pq.read_schema(fp).names)
                existing = self._schema_cache[fp]
                cols_to_read = ["symbol"] + [
                    f for f in factor_names if f in existing
                ]
                if len(cols_to_read) <= 1:
                    continue
                df = pd.read_parquet(fp, columns=cols_to_read)
                if df.empty:
                    continue
                df = df.drop_duplicates(subset=["symbol"], keep="first")
                idx = df.set_index("symbol")
                # 合并而非覆盖：一个日期可能有多类别文件（如 momentum + financial）
                if date_str not in raw:
                    raw[date_str] = {}
                raw[date_str].update({
                    f: idx[f].dropna() for f in factor_names if f in idx.columns
                })
                total_read += 1
            except Exception as e:
                logger.debug("Failed to read %s: %s", fp, e)
                continue

        logger.debug(
            "Loaded parquet factors: read %d files, skipped %d files (categories: %s)",
            total_read,
            total_skipped,
            ",".join(sorted(relevant_categories)),
        )

        return self._build_panels_from_raw(raw, factor_names)

    @staticmethod
    def _csv_symbol_to_market(symbol: str) -> str:
        """600000.XSHG → sh600000, 000001.XSHE → sz000001"""
        if symbol.endswith(".XSHG"):
            return "sh" + symbol[: -len(".XSHG")]
        if symbol.endswith(".XSHE"):
            return "sz" + symbol[: -len(".XSHE")]
        return symbol

    def _load_factor_panels_from_csv(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """从 CSV 文件加载因子面板"""
        csv_files = sorted(
            glob.glob(str(self.factor_dir / "**" / "factors_*.csv"), recursive=True)
        )
        if not csv_files:
            return {}

        filtered_files = self._filter_csv_by_date(csv_files, start_date, end_date)
        raw: dict[str, dict[str, pd.Series]] = {}

        for fp in filtered_files:
            try:
                date_str = self._extract_date_from_csv(fp)
                # 只读取需要的列
                usecols_set = {"instrument", "trade_date"}.union(factor_names)
                df = pd.read_csv(fp, usecols=usecols_set)
                df = df.rename(columns={"instrument": "symbol", "trade_date": "date"})
                # 转换符号格式: 600000.XSHG → sh600000
                df["symbol"] = df["symbol"].astype(str).map(self._csv_symbol_to_market)
                df = df.drop_duplicates(subset=["symbol"], keep="first")
                present = [c for c in factor_names if c in df.columns]
                if not present:
                    continue
                idx = df.set_index("symbol")
                raw[date_str] = {f: idx[f].dropna() for f in present}
            except Exception as e:
                logger.debug("Failed to read CSV %s: %s", fp, e)
                continue

        return self._build_panels_from_raw(raw, factor_names)

    @staticmethod
    def _build_panels_from_raw(
        raw: dict[str, dict[str, pd.Series]],
        factor_names: list[str],
    ) -> dict[str, pd.DataFrame]:
        """从原始数据构建 date×symbol 面板"""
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
                if not isinstance(ser, pd.Series):
                    logger.debug("Skipping scalar value for date=%s factor=%s: %s", d, fname, type(ser))
                    continue
                if ser.index.duplicated().any():
                    ser = ser[~ser.index.duplicated(keep="first")]
                ser = ser.dropna()
                clean[d] = ser
            if not clean:
                continue
            # pd.DataFrame(clean) 自动对齐所有 symbol index
            panel = pd.DataFrame(clean).T
            panel.columns = panel.columns.str.upper().str.strip()
            panel = panel.loc[:, ~panel.columns.duplicated(keep="first")]
            panel = panel.dropna(how="all", axis=1)
            panel.index = pd.to_datetime(panel.index)
            panel.index.name = "date"
            panel = panel.sort_index().sort_index(axis=1)
            panels[fname] = panel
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
        msg = f"Cannot extract Hive date from: {filepath}"
        raise ValueError(msg)

    @staticmethod
    def _extract_date_from_path(filepath: str) -> str:
        """从 parquet 路径提取日期: .../YYYY/YYYY-MM-DD/factors.parquet"""
        parts = Path(filepath).parts
        for p in parts:
            if len(p) == 10 and p[4] == "-" and p[7] == "-":
                return p
        # 2. Fallback for YYYYMMDD in filename (consolidated format)
        stem = Path(filepath).stem
        if stem.startswith("factors_"):
            date_part = stem[len("factors_"):]
            if len(date_part) == 8 and date_part.isdigit():
                return f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:]}"
        if len(stem) == 8 and stem.isdigit():
            return f"{stem[:4]}-{stem[4:6]}-{stem[6:]}"
        msg = f"Cannot extract date from: {filepath}"
        raise ValueError(msg)

    @staticmethod
    def _filter_by_date(
        files: list[str],
        start_date: str | None,
        end_date: str | None,
    ) -> list[str]:
        """按日期范围过滤 parquet 文件列表"""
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

    @staticmethod
    def _extract_date_from_csv(filepath: str) -> str:
        """从 CSV 文件名提取日期: factors_YYYYMMDD.csv → YYYY-MM-DD"""
        name = Path(filepath).stem
        date_part = name.split("_")[-1]
        return f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"

    @staticmethod
    def _filter_csv_by_date(
        files: list[str],
        start_date: str | None,
        end_date: str | None,
    ) -> list[str]:
        """按日期范围过滤 CSV 文件列表"""
        if not start_date and not end_date:
            return files

        result = []
        for fp in files:
            try:
                date_str = DataLoader._extract_date_from_csv(fp)
            except Exception:
                continue
            if start_date and date_str < start_date:
                continue
            if end_date and date_str > end_date:
                continue
            result.append(fp)
        return result
