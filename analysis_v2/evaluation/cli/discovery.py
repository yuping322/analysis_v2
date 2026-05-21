"""
FactorDiscovery — 因子发现与元数据管理

扫描 data_cache/factors/ 下所有 parquet 文件，
自动发现全部因子名及其时间分布、类别信息。
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# 已知的元数据列（非因子列）
META_COLUMNS = frozenset({"date", "symbol"})

# CSV 文件中非因子列（含元数据、行情、标志位）
CSV_NON_FACTOR_COLUMNS = frozenset({
    "instrument", "trade_date", "close", "open", "high", "low", "volume", "amount",
    "is_suspended", "is_st", "risk_flag", "is_limit", "future_return_1d", "price_no_fq",
})


class FactorDiscovery:
    """
    因子发现器。

    扫描 parquet 文件列名来发现所有因子，构建因子索引。
    核心能力：
    - 识别"同一因子名出现在哪些日期"的时间线
    - 按因子名 / 类别筛选
    """

    def __init__(self, factor_dir: str | Path, sample_step: int = 10):
        """
        Args:
            factor_dir: data_cache/factors 目录路径
            sample_step: 扫描时每隔多少个文件采样一次 (默认10)
        """
        self.factor_dir = Path(factor_dir)
        self.sample_step = sample_step
        self._index: pd.DataFrame | None = None

    # ── 扫描 ──────────────────────────────────────────────────────

    def build_factor_index(self) -> pd.DataFrame:
        """
        扫描 parquet 或 CSV 文件，构建因子索引表。

        Returns:
            pd.DataFrame: columns = [
                "factor_name", "first_date", "last_date",
                "n_dates", "n_stocks_avg", "category"
            ]
        """
        records: dict[str, dict[str, Any]] = {}

        # ── 尝试 parquet ──
        parquet_files = sorted(
            glob.glob(str(self.factor_dir / "*" / "*" / "factors.parquet"))
        )
        if parquet_files:
            records.update(self._discover_from_parquet(parquet_files))

        # ── 尝试 CSV ──
        if not records:
            csv_records = self._discover_from_csv()
            if csv_records:
                records = csv_records

        if not records:
            logger.warning("No factors discovered in %s", self.factor_dir)
            self._index = pd.DataFrame(
                columns=[
                    "factor_name", "first_date", "last_date",
                    "n_dates", "category",
                ]
            )
            return self._index

        self._index = pd.DataFrame(list(records.values()))
        self._index = self._index.sort_values("factor_name").reset_index(drop=True)
        logger.info(
            "Factor index built: %d factors found in %d categories",
            len(self._index),
            self._index["category"].nunique(),
        )
        return self._index

    def _discover_from_parquet(
        self, parquet_files: list[str]
    ) -> dict[str, dict[str, any]]:
        """从 parquet 文件扫描因子名"""
        import pyarrow.parquet as pq

        records: dict[str, dict[str, Any]] = {}
        sampled = parquet_files[:: self.sample_step]

        for fp in sampled:
            try:
                date_str = self._extract_date(fp)
                cols = pq.read_schema(fp).names
                cols = [c for c in cols if c not in META_COLUMNS]
            except Exception:
                continue

            for col in cols:
                if col not in records:
                    records[col] = {
                        "factor_name": col,
                        "first_date": date_str,
                        "last_date": date_str,
                        "n_dates": 1,
                        "category": self._infer_category(col),
                    }
                else:
                    rec = records[col]
                    rec["first_date"] = min(rec["first_date"], date_str)
                    rec["last_date"] = max(rec["last_date"], date_str)
                    rec["n_dates"] += 1

        tail_files = parquet_files[-self.sample_step :]
        for fp in tail_files:
            try:
                date_str = self._extract_date(fp)
                cols = pq.read_schema(fp).names
                cols = [c for c in cols if c not in META_COLUMNS]
            except Exception:
                continue
            for col in cols:
                if col not in records:
                    records[col] = {
                        "factor_name": col,
                        "first_date": date_str,
                        "last_date": date_str,
                        "n_dates": 1,
                        "category": self._infer_category(col),
                    }
                else:
                    records[col]["last_date"] = date_str

        return records

    def _discover_from_csv(self) -> dict[str, dict[str, any]]:
        """从 CSV 文件扫描因子名"""
        csv_files = sorted(
            glob.glob(str(self.factor_dir / "**" / "factors_*.csv"), recursive=True)
        )
        if not csv_files:
            return {}

        records: dict[str, dict[str, Any]] = {}
        for fp in csv_files:
            try:
                date_str = self._extract_date_from_csv(fp)
                df = pd.read_csv(fp, nrows=0)  # only header
                cols = [c for c in df.columns if c not in CSV_NON_FACTOR_COLUMNS]
            except Exception:
                continue

            for col in cols:
                if col not in records:
                    records[col] = {
                        "factor_name": col,
                        "first_date": date_str,
                        "last_date": date_str,
                        "n_dates": 1,
                        "category": self._infer_category(col),
                    }
                else:
                    rec = records[col]
                    rec["first_date"] = min(rec["first_date"], date_str)
                    rec["last_date"] = max(rec["last_date"], date_str)
                    rec["n_dates"] += 1

        return records

    @staticmethod
    def _extract_date_from_csv(filepath: str) -> str:
        """从 CSV 文件名提取日期: factors_YYYYMMDD.csv → YYYY-MM-DD"""
        name = Path(filepath).stem  # factors_20260506
        date_part = name.split("_")[-1]  # 20260506
        return f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"

    # ── 查询 ──────────────────────────────────────────────────────

    def get_all_factor_names(self) -> list[str]:
        """获取全部因子名"""
        if self._index is None:
            self.build_factor_index()
        return self._index["factor_name"].tolist()

    def filter_by_name(self, names: list[str] | None = None) -> list[str]:
        """
        按因子名筛选。支持模糊匹配（子串匹配）。

        Args:
            names: 要匹配的因子名列表。None 返回全部。

        Returns:
            匹配的因子名列表
        """
        if names is None:
            return self.get_all_factor_names()
        all_names = self.get_all_factor_names()
        matched: set[str] = set()
        for n in names:
            n_stripped = n.strip().lower()
            # 精确匹配优先
            if n_stripped in [x.lower() for x in all_names]:
                matched.update(x for x in all_names if x.lower() == n_stripped)
            else:
                # 子串匹配
                matched.update(x for x in all_names if n_stripped in x.lower())
        return sorted(matched)

    def filter_by_category(self, category: str) -> list[str]:
        """
        按类别筛选。

        Args:
            category: 类别名 (如 "tech", "alpha", "raw", "fundamental")

        Returns:
            匹配的因子名列表
        """
        if self._index is None:
            self.build_factor_index()
        matched = self._index[self._index["category"] == category]
        return matched["factor_name"].tolist()

    def get_date_range(self, factor_name: str) -> tuple[str | None, str | None]:
        """获取某个因子的起止日期范围"""
        if self._index is None:
            self.build_factor_index()
        row = self._index[self._index["factor_name"] == factor_name]
        if row.empty:
            return None, None
        r = row.iloc[0]
        return r["first_date"], r["last_date"]

    # ── 辅助 ──────────────────────────────────────────────────────

    @staticmethod
    def _extract_date(filepath: str) -> str:
        """
        从 parquet 文件路径提取日期。

        e.g. ".../2022/2022-06-23/factors.parquet" → "2022-06-23"
        """
        # 格式: .../YYYY/YYYY-MM-DD/factors.parquet
        parts = Path(filepath).parts
        for p in parts:
            # 匹配 YYYY-MM-DD 格式
            if len(p) == 10 and p[4] == "-" and p[7] == "-":
                return p
        msg = f"Cannot extract date from path: {filepath}"
        raise ValueError(msg)

    @staticmethod
    def _infer_category(factor_name: str) -> str:
        """
        根据因子命名前缀推断类别。
        """
        if factor_name.startswith("alpha101_"):
            return "alpha101"
        if factor_name.startswith("alpha191_"):
            return "alpha191"
        if factor_name.startswith("talib_"):
            return "talib"
        if factor_name.startswith("gs_"):
            return "general_stats"
        if factor_name.startswith("qlib_"):
            return "qlib_alpha"
        if factor_name.startswith("raw_"):
            return "raw"
        if factor_name in (
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "market_cap",
            "circulating_market_cap",
            "natural_log_of_market_cap",
            "cube_of_size",
            "cash_flow_to_price_ratio",
            "sales_to_price_ratio",
            "capitalization",
            "circulating_cap",
        ):
            return "fundamental"
        if any(
            factor_name.startswith(p)
            for p in (
                "ma_",
                "ema_",
                "macd_",
                "rsi_",
                "boll_",
                "vol_",
                "atr_",
                "kdj_",
                "aroon_",
                "vwap",
                "roc_",
                "bias_",
                "momentum_",
                "emac_",
                "macdc_",
                "cci_",
                "cr_",
                "trix_",
                "ar",
                "br",
                "psy",
                "vr_",
                "wvad",
                "vmacd",
                "mass",
                "bbic",
                "plrc_",
                "vpt_",
                "price_1",
                "price_3",
                "volume_1",
            )
        ):
            return "tech"
        if factor_name.startswith("north_"):
            return "north_flow"
        if any(
            factor_name.startswith(p)
            for p in (
                "sharpe_",
                "variance_",
                "skewness_",
                "kurtosis_",
                "downside_",
                "var_",
                "parkinson_",
                "garman_",
            )
        ):
            return "risk"
        if any(
            factor_name.startswith(p)
            for p in (
                "money_flow_",
                "davol_",
                "vstd_",
                "vroc_",
                "tvma_",
                "tvstd_",
            )
        ):
            return "technical"
        if factor_name.startswith("zscore") or factor_name in (
            "score",
            "combined_factor",
            "factor_momentum",
        ):
            return "composite"
        if factor_name in (
            "body_ratio",
            "close_location_value",
            "high_low_ratio",
            "close_open_ratio",
        ):
            return "pattern"
        if any(
            factor_name.startswith(p)
            for p in (
                "log_return_",
                "price_change_",
                "reversal_",
            )
        ):
            return "momentum"
        if factor_name in (
            "percentile_20",
            "percentile_60",
            "distance_to_high_20",
            "distance_to_low_20",
            "breakout_strength_20",
            "max_drawdown_20",
            "volume_zscore_20",
            "volume_ma_ratio",
            "efficiency_ratio_20",
            "kama_ratio_20",
            "ma_multi_align",
        ):
            return "tech"
        if (
            factor_name.startswith(("cmf_", "force_index", "obv_", "vwma_"))
        ):
            return "technical"
        if (
            factor_name.endswith(("_lag0", "_lag1", "_lag2"))
        ):
            # raw_* already caught above; these are in the raw category
            return "raw"
        return "other"

    def get_categories(self) -> list[str]:
        """获取所有类别"""
        if self._index is None:
            self.build_factor_index()
        return sorted(self._index["category"].unique().tolist())

    def summary(self) -> pd.DataFrame:
        """打印类别分布统计"""
        if self._index is None:
            self.build_factor_index()
        summary = (
            self._index.groupby("category")
            .agg(
                count=("factor_name", "count"),
                earliest=("first_date", "min"),
                latest=("last_date", "max"),
            )
            .reset_index()
        )
        return summary.sort_values("count", ascending=False)
