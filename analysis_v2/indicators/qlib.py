"""
Qlib Alpha158/360 因子提取器

封装 Qlib handler，从 OHLCV 数据动态提取 Alpha158/360 因子。
移植自源系统 factor/generator/qlib.py

设计原则:
1. 接收 OHLCV DataFrame，返回因子值
2. 支持 Alpha158, Alpha360, Alpha158vwap, Alpha360vwap 四种因子集
3. 依赖 pyqlib（可选依赖）

用法:
    from analysis_v2.indicators import qlib as qlib_ind

    # 提取单个因子
    factor = qlib_ind.QlibFactorExtractor.extract(
        ohlcv=df, factor_name='BETA10', factor_set='Alpha158'
    )

    # 提取全部因子
    all_factors = qlib_ind.QlibFactorExtractor.extract_all(
        ohlcv=df, factor_set='Alpha158'
    )
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# qlib only supports Python <= 3.12
_QLIB_PYTHON_SUPPORTED = sys.version_info < (3, 13)

if _QLIB_PYTHON_SUPPORTED:
    try:
        import qlib
        from qlib.utils import init_instance_by_config

        QLIB_AVAILABLE = True
    except ImportError:
        qlib = None
        init_instance_by_config = None
        QLIB_AVAILABLE = False
else:
    qlib = None
    init_instance_by_config = None
    QLIB_AVAILABLE = False

_QLIB_IMPORT_WARNED = False

if QLIB_AVAILABLE:
    # Monkey-patch Corr._load_internal to handle empty feature series.
    # qlib's Corr masks NaN where rolling stddev ≈ 0, but crashes when
    # one feature returns an empty series (broadcast error (N,) | (0,)).
    from qlib.data.ops import Corr

    _ORIG_CORR_LOAD = Corr._load_internal

    def _safe_corr_load(self, instrument, start_index, end_index, *args):
        res = super(Corr, self)._load_internal(
            instrument, start_index, end_index, *args
        )
        try:
            left = self.feature_left.load(instrument, start_index, end_index, *args)
            right = self.feature_right.load(instrument, start_index, end_index, *args)
            if len(left) > 0 and len(right) > 0:
                mask = np.isclose(
                    left.rolling(self.N, min_periods=1).std(), 0, atol=2e-05
                ) | np.isclose(
                    right.rolling(self.N, min_periods=1).std(), 0, atol=2e-05
                )
                res.loc[mask] = np.nan
        except Exception:
            logger.exception("Corr masking failed for %s", instrument)
        return res

    Corr._load_internal = _safe_corr_load


FIELDS = ["open", "high", "low", "close", "vwap", "volume"]


def _build_qlib_dataset(
    ohlcv: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    从 OHLCV DataFrame 构建 Qlib 二进制数据集

    Args:
        ohlcv: OHLCV 数据，必须包含 open/high/low/close/volume 列，
               索引为日期，如果有 code 列则按 code 分组
        output_dir: 输出目录

    Returns:
        数据集路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    df = ohlcv.copy()
    if "vwap" not in df.columns:
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3

    for field in FIELDS:
        if field not in df.columns:
            df[field] = np.nan

    if df["vwap"].isna().all():
        df["vwap"] = np.where(
            df[["high", "low", "close"]].notna().all(axis=1),
            (df["high"] + df["low"] + df["close"]) / 3,
            np.nan,
        )

    if "code" not in df.columns:
        df["code"] = "DEFAULT"

    df = df.dropna(subset=[col for col in df.columns if col != "code"], how="all")

    cal_dir = output_dir / "calendars"
    ins_dir = output_dir / "instruments"
    feat_root = output_dir / "features"
    cal_dir.mkdir(exist_ok=True)
    ins_dir.mkdir(exist_ok=True)
    feat_root.mkdir(exist_ok=True)

    all_days = sorted(df.index.unique())
    with (cal_dir / "day.txt").open("w") as f:
        for d in all_days:
            f.write(f"{pd.Timestamp(d).date()}\n")

    lines = []
    for sym, g in df.groupby("code"):
        lines.append(f"{sym}\t{g.index.min().date()}\t{g.index.max().date()}")
    with (ins_dir / "all.txt").open("w") as f:
        for line in lines:
            f.write(line + "\n")

    for sym, g in df.groupby("code"):
        sym_dir = feat_root / sym.lower()
        sym_dir.mkdir(exist_ok=True)
        g = g.drop_duplicates().sort_index()
        for field in FIELDS:
            arr = g[field].to_numpy(dtype="float32")
            out = arr
            with (sym_dir / f"{field}.day.bin").open("wb") as f:
                out.tofile(f)

    (output_dir / ".version").write_text("1")
    return output_dir


def _extract_factors(
    qlib_data_dir: Path,
    factor_set: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    从 Qlib 数据集中提取因子

    Args:
        qlib_data_dir: Qlib 数据集路径
        factor_set: 因子集名称 (Alpha158, Alpha360, Alpha158vwap, Alpha360vwap)
        start_date: 开始日期
        end_date: 结束日期

    Returns:
        因子 DataFrame
    """
    import multiprocessing

    warnings.filterwarnings("ignore", category=UserWarning, module="resource_tracker")
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module="joblib.externals.loky.backend.resource_tracker",
    )

    # 兼容 qlib 0.9.x: init 接受 provider_uri_region= 或 provider_uri=/region= kwargs
    # 不同版本下 qlib.init 可能触发 AttributeError 'module qlib has no attribute init'
    # 使用 getattr 安全调用，并优先尝试新版 API
    _init = getattr(qlib, "init", None) or getattr(qlib, "auto_init", None)
    if _init is None:
        msg = "qlib.init / auto_init 均不可用，请确认 pyqlib 已正确安装"
        raise RuntimeError(msg)
    try:
        _init(provider_uri=str(qlib_data_dir), region="cn")
    except TypeError:
        # 旧版 qlib 只接受 default_conf 参数
        _init(default_conf={"provider_uri": str(qlib_data_dir), "region": "cn"})

    handler_conf = {
        "class": factor_set,
        "module_path": "qlib.contrib.data.handler",
        "kwargs": {
            "start_time": start_date,
            "end_time": end_date,
            "fit_start_time": start_date,
            "fit_end_time": end_date,
            "instruments": "all",
        },
    }

    dataset_conf = {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": handler_conf,
            "segments": {"train": [start_date, end_date]},
        },
    }

    try:
        dataset = init_instance_by_config(dataset_conf)
        df = dataset.prepare("train", col_set="feature")
    except TypeError as exc:
        logger.error("Qlib 数据预处理失败: %s", exc)
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        factor_names = [col[1] for col in df.columns if col[0] == "feature"]
        factors_df = df.loc[:, ("feature", slice(None))].copy()
        factors_df.columns = factor_names
    else:
        factors_df = df.copy()

    dates = pd.to_datetime(factors_df.index.get_level_values(0))
    instruments = factors_df.index.get_level_values(1)

    codes_normalized = [
        str(code).replace(".XSHG", "").replace(".XSHE", "").zfill(6)
        for code in instruments
    ]

    factors_df.index = pd.MultiIndex.from_arrays(
        [dates, codes_normalized], names=["date", "code"]
    )

    try:
        if hasattr(multiprocessing, "_resource_tracker"):
            multiprocessing._resource_tracker._stop()
    except Exception as e:
        logger.debug("Qlib resource tracker cleanup failed: %s", e)

    for child in multiprocessing.active_children():
        try:
            child.terminate()
            child.join(timeout=3)
        except Exception:
            pass

    return factors_df


class QlibFactorExtractor:
    """
    Qlib 因子提取器

    支持四种因子集:
    - Alpha158: 标准 Alpha158 因子集 (~158 个因子)
    - Alpha360: 标准 Alpha360 因子集 (~360 个因子)
    - Alpha158vwap: 基于 VWAP 的 Alpha158 变体 (~158 个因子)
    - Alpha360vwap: 基于 VWAP 的 Alpha360 变体 (~360 个因子)
    """

    SUPPORTED_SETS = {
        "Alpha158": "qlib_alpha158_",
        "Alpha360": "qlib_alpha360_",
        "Alpha158vwap": "qlib_alpha158vwap_",
        "Alpha360vwap": "qlib_alpha360vwap_",
    }

    @classmethod
    def extract(
        cls,
        ohlcv: pd.DataFrame,
        factor_name: str,
        factor_set: str = "Alpha158",
    ) -> pd.Series:
        """
        从 OHLCV 数据提取单个 Qlib 因子

        Returns:
            因子值 Series，索引为日期
        """
        if not QLIB_AVAILABLE:
            global _QLIB_IMPORT_WARNED
            if not _QLIB_IMPORT_WARNED:
                import logging

                logging.getLogger(__name__).warning(
                    "pyqlib 未安装，因子计算跳过 (仅首次警告)"
                )
                _QLIB_IMPORT_WARNED = True
            return pd.Series(dtype=float)

        if factor_set not in cls.SUPPORTED_SETS:
            raise ValueError(
                f"不支持的因子集: {factor_set}，可选: {list(cls.SUPPORTED_SETS.keys())}"
            )

        tmpdir = tempfile.mkdtemp(
            prefix="qlib_extract_", dir=str(tempfile.gettempdir())
        )
        try:
            qlib_dir = Path(tmpdir) / "qlib_data"
            _build_qlib_dataset(ohlcv, qlib_dir)

            start_date = str(ohlcv.index.min().date())
            end_date = str(ohlcv.index.max().date())

            factors_df = _extract_factors(qlib_dir, factor_set, start_date, end_date)

            if factors_df.empty:
                return pd.Series(dtype=float)

            prefix = cls.SUPPORTED_SETS[factor_set]

            if "code" in ohlcv.columns:
                codes = ohlcv["code"].unique()
                if len(codes) == 1:
                    code = str(codes[0]).zfill(6)
                    single_stock = factors_df.xs(code, level="code", drop_level=False)
                    if single_stock.empty:
                        return pd.Series(dtype=float)
                    col_name = f"{prefix}{factor_name}"
                    if col_name in single_stock.columns:
                        return single_stock[col_name]
                    return pd.Series(dtype=float)

            col_name = f"{prefix}{factor_name}"
            if col_name in factors_df.columns:
                return factors_df[col_name].groupby(level="date").first()

            return pd.Series(dtype=float)

        finally:
            if os.path.exists(tmpdir):
                shutil.rmtree(tmpdir)

    @classmethod
    def extract_all(
        cls,
        ohlcv: pd.DataFrame,
        factor_set: str = "Alpha158",
    ) -> pd.DataFrame:
        """
        从 OHLCV 数据提取全部 Qlib 因子

        Args:
            ohlcv: OHLCV 数据
            factor_set: 因子集名称

        Returns:
            因子 DataFrame，列名为 qlib_{factor_set}_{factor_name}
        """
        if not QLIB_AVAILABLE:
            global _QLIB_IMPORT_WARNED
            if not _QLIB_IMPORT_WARNED:
                import logging

                logging.getLogger(__name__).warning(
                    "pyqlib 未安装，因子计算跳过 (仅首次警告)"
                )
                _QLIB_IMPORT_WARNED = True
            return pd.DataFrame()

        if factor_set not in cls.SUPPORTED_SETS:
            raise ValueError(
                f"不支持的因子集: {factor_set}，可选: {list(cls.SUPPORTED_SETS.keys())}"
            )

        tmpdir = tempfile.mkdtemp(
            prefix="qlib_extract_", dir=str(tempfile.gettempdir())
        )
        try:
            qlib_dir = Path(tmpdir) / "qlib_data"
            _build_qlib_dataset(ohlcv, qlib_dir)

            start_date = str(ohlcv.index.min().date())
            end_date = str(ohlcv.index.max().date())

            state = np.random.get_state()
            np.random.seed(42)
            try:
                factors_df = _extract_factors(
                    qlib_dir, factor_set, start_date, end_date
                )
            finally:
                np.random.set_state(state)

            if factors_df.empty:
                return pd.DataFrame()

            prefix = cls.SUPPORTED_SETS[factor_set]
            factors_df.columns = [f"{prefix}{col}" for col in factors_df.columns]

            if "code" in ohlcv.columns:
                codes = ohlcv["code"].unique()
                if len(codes) == 1:
                    code = str(codes[0]).zfill(6)
                    single_stock = factors_df.xs(code, level="code", drop_level=True)
                    return single_stock.sort_index()

            return factors_df.sort_index(level="date").groupby(level="date").first()

        finally:
            if os.path.exists(tmpdir):
                shutil.rmtree(tmpdir)

    @classmethod
    def get_factor_names(cls, factor_set: str = "Alpha158") -> list[str]:
        """
        获取指定因子集的因子名称列表

        注意: 此方法需要 Qlib 库可用，返回的是不带前缀的因子名

        Args:
            factor_set: 因子集名称

        Returns:
            因子名称列表
        """
        if not QLIB_AVAILABLE:
            return []

        prefix = cls.SUPPORTED_SETS.get(factor_set, "")

        try:
            handler_conf = {
                "class": factor_set,
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "instruments": "all",
                },
            }
            handler = init_instance_by_config(handler_conf)
            names = handler.get_feature_names()
            return [f"{prefix}{n}" for n in names]
        except Exception as e:
            logger.debug("get_factor_names: failed to get factor names: %s", e)
            return []
