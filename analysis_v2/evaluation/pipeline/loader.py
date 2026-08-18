"""
DataLoader — 因子面板和大盘数据加载

从 data_cache 读取 parquet 文件，构建评估所需的 date×symbol 面板格式。
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path

import pandas as pd

from analysis_v2.core import FactorCache

logger = logging.getLogger(__name__)


class DataLoader:
    """
    数据加载器。

    从 data_cache 加载因子面板和收盘价面板，
    统一输出为 date×symbol 格式的 DataFrame。
    """

    def __init__(
        self,
        factor_dir: str | Path,
        market_dir: str | Path,
        min_symbols: int = 500,
    ):
        self.factor_dir = Path(factor_dir)
        self.market_dir = Path(market_dir)
        # FactorCache.load_market_panel 按 min_symbols 丢弃股票数不足的日期
        # （质量门槛，防止早期/稀疏数据污染面板）。生产用真实全市场数据默认
        # 500 足够；小规模测试/合成数据需要调低，否则任何一天都过不了门槛。
        self.min_symbols = min_symbols
        self._schema_cache: dict[str, set[str]] = {}
        self._raw_columns: dict[str, pd.DataFrame] = {}
        self._fc: FactorCache | None = None

    @property
    def _factor_cache(self) -> FactorCache:
        if self._fc is None:
            # factor_dir 约定为 <cache_dir>/factors（所有生产调用点都这么传，
            # 见 cli_commands/），FactorCache 自己内部拼 "factors"/"market_data"
            # 子路径，所以这里要剥掉 "factors" 才是它要的 cache_dir 根。
            # 测试用 tmp_path 直接当 factor_dir 传（即 tmp_path 本身就是
            # cache_dir 根，不带 "factors" 后缀）时原样使用。
            cache_dir = (
                self.factor_dir.parent
                if self.factor_dir.name == "factors"
                else self.factor_dir
            )
            self._fc = FactorCache(cache_dir=str(cache_dir))
        return self._fc

    # ── 收盘价面板 ─────────────────────────────────────────────

    def load_close_panel(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """加载收盘价面板 (date × symbol)。

        通过 FactorCache.load_market_panel 统一入口读取。
        """
        ohlcv = self._factor_cache.load_market_panel(
            start_date or "2000-01-01",
            end_date or "2030-12-31",
            min_symbols=self.min_symbols,
        )
        close = ohlcv.get("close")
        if close is None or close.empty:
            logger.warning("FactorCache returned empty close panel")
            return pd.DataFrame()
        close.index = pd.to_datetime(close.index)
        close.index.name = "date"
        close.columns = close.columns.astype(str)
        close = close.sort_index().sort_index(axis=1)
        logger.info("Close panel loaded via FactorCache: %s", close.shape)
        return close

    def load_extended_panel(
        self,
        columns: list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        加载多列面板，供表达式求值使用。

        通过 FactorCache.load_market_panel 统一入口读取；返回 close 面板，其余列存入 _raw_columns。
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
        cols = list(columns) if columns else default_cols
        ohlcv = self._factor_cache.load_market_panel(
            start_date or "2000-01-01",
            end_date or "2030-12-31",
            min_symbols=self.min_symbols,
        )
        if "close" not in ohlcv:
            logger.warning("FactorCache returned no close column")
            self._raw_columns = {}
            return pd.DataFrame()

        close = ohlcv["close"].sort_index().sort_index(axis=1)
        close.index = pd.to_datetime(close.index)
        close.index.name = "date"
        close.columns = close.columns.astype(str)
        self._raw_columns = {
            c: ohlcv[c].sort_index().sort_index(axis=1) for c in cols if c in ohlcv
        }
        for key in self._raw_columns:
            self._raw_columns[key].index = pd.to_datetime(self._raw_columns[key].index)
            self._raw_columns[key].index.name = "date"
        logger.info(
            "Extended panel loaded via FactorCache: %s (cols=%s)",
            close.shape,
            list(self._raw_columns.keys()),
        )
        return close

    # ── 因子面板 ───────────────────────────────────────────────

    def load_factor_panels(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """
        加载指定因子的面板数据。

        通过 FactorCache.get_many 统一入口读取。

        Args:
            factor_names: 要加载的因子名列表
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)

        Returns:
            {factor_name: pd.DataFrame(date × symbol)}
        """
        if not factor_names:
            return {}

        panels = self._load_factor_panels_from_parquet(
            factor_names, start_date, end_date
        )
        if panels:
            logger.info(
                "Loaded %d factor panels via FactorCache",
                len(panels),
            )
        else:
            missing = [f for f in factor_names if f not in panels]
            if missing:
                logger.warning(
                    "Factors not found in FactorCache for %s..%s: %s. "
                    "Run 'analysis-v2 factor pool' or 'analysis-v2 factor factor-batch' to compute.",
                    start_date or "all",
                    end_date or "all",
                    missing,
                )
        return panels

    # ── 收盘价面板（分块版）──────────────────────────────────

    def load_close_panel_chunked(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        chunk_days: int = 100,
    ) -> Generator[pd.DataFrame, None, None]:
        """分块加载收盘价面板，每块 yield 一个 date×symbol 的 DataFrame。

        通过 FactorCache 一次性加载完整面板，再按 chunk_days 切片。

        Args:
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)
            chunk_days: 每块最多包含的天数，默认 100

        Yields:
            每块一个 date×symbol 的收盘价 DataFrame
        """
        close = self.load_close_panel(start_date, end_date)
        for i in range(0, len(close.index), chunk_days):
            yield close.iloc[i : i + chunk_days]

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

        close = self.load_extended_panel(columns, start_date, end_date)
        for i in range(0, len(close.index), chunk_days):
            chunk = close.iloc[i : i + chunk_days]
            raw = {
                c: rc.loc[chunk.index]
                for c, rc in self._raw_columns.items()
                if c in columns
            }
            yield chunk, raw

    # ── 因子面板（分块版）────────────────────────────────────

    def load_factor_panels_chunked(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        chunk_days: int = 100,
    ) -> Generator[dict[str, pd.DataFrame], None, None]:
        """分块加载因子面板，每块 yield {factor_name: DataFrame(date×symbol)}。

        通过 FactorCache 一次性加载完整面板，再按 chunk_days 切片。

        Args:
            factor_names: 要加载的因子名列表
            start_date: 起始日期 (含)
            end_date: 截止日期 (含)
            chunk_days: 每块最多包含的天数，默认 100

        Yields:
            每块一个 dict，key=因子名，value=该块日期的 date×symbol 面板
        """
        panels = self.load_factor_panels(factor_names, start_date, end_date)
        if not panels:
            return
        sample = next(iter(panels.values()))
        date_index = sample.index
        for i in range(0, len(date_index), chunk_days):
            dates = date_index[i : i + chunk_days]
            yield {name: panel.loc[dates] for name, panel in panels.items()}

    def _load_factor_panels_from_parquet(
        self,
        factor_names: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """通过 FactorCache.get_many 加载因子面板（统一入口）。"""
        if not factor_names:
            return {}
        panels = self._factor_cache.get_many(
            factor_names,
            start_date or "2000-01-01",
            end_date or "2030-12-31",
        )
        found: dict[str, pd.DataFrame] = {}
        for name in factor_names:
            p = panels.get(name) if panels else None
            if p is None or p.empty:
                continue
            p = p.sort_index()
            p.columns = p.columns.astype(str)
            # 与原 loader 行为一致：列名大写、去重、去空列
            p.columns = p.columns.str.upper().str.strip()
            p = p.loc[:, ~p.columns.duplicated(keep="first")]
            p = p.dropna(how="all", axis=1)
            found[name] = p
        return found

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

        from analysis_v2.evaluation.panel_utils import align_panels as _data_align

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
