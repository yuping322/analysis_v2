"""
.. module:: kalman_preprocessor
    :platform: Unix, Windows
    :synopsis: Kalman 滤波去噪预处理，逐股票对因子序列做 1D Kalman 平滑。

.. moduleauthor:: analysis_v2

该模块从 platform 底层预处理函数 `kalman_filter_factors` 复用逻辑，
进一步封装为可直接在 ML pipeline 中引用的独立预处理器。

核心用途
--------
- 对波动率类因子做 Kalman 滤波去噪
- 替代传统 EMA/MA 平滑方案
- 输出信号更平滑、IC 稳定性更高

用法
----
>>> from analysis_v2.ml.primitives.kalman_preprocessor import KalmanPreprocessor
>>> preproc = KalmanPreprocessor(observation_variance=1.0, transition_variance=0.01)
>>> filtered = preproc.transform(factor_df)

参考
----
- `analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor.kalman_filter_factors`
- `verify_kalman_hht.py` 验证报告：波动率类因子平均 ΔIC +0.0443
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 依赖检查（lazy, 仅在首次使用时 import）
# ---------------------------------------------------------------------------

_KALMAN_AVAILABLE: bool | None = None


def _check_kalman() -> bool:
    global _KALMAN_AVAILABLE
    if _KALMAN_AVAILABLE is None:
        try:
            import pykalman  # noqa: F401

            _KALMAN_AVAILABLE = True
        except ImportError:
            _KALMAN_AVAILABLE = False
    return _KALMAN_AVAILABLE


# ---------------------------------------------------------------------------
# KalmanPreprocessor 主类
# ---------------------------------------------------------------------------


class KalmanPreprocessor:
    """Kalman 滤波去噪预处理器。

    对每只股票的单因子序列做因果 1D Kalman filter（random-walk + observation noise model）。
    当 ``pykalman`` 不可用时回退到 EMA。

    Parameters
    ----------
    observation_variance : float
        观测噪声方差。越大 → 平滑越强（默认 1.0）。
    transition_variance : float
        状态转移噪声方差。越小 → 平滑越强（默认 0.01）。
        ``obs_var / trans_var`` 的比值决定了信噪比。
    ema_span : int
        EMA 回退时的 span 参数（默认 20）。
    use_ema_fallback : bool
        当 pykalman 不可用或处理失败时是否回退到 EMA（默认 True）。

    Example
    -------
    >>> preproc = KalmanPreprocessor()
    >>> filtered = preproc.transform(df)  # df 是 flat panel (date, stock_id, factor_cols)
    """

    def __init__(
        self,
        observation_variance: float = 1.0,
        transition_variance: float = 0.01,
        ema_span: int = 20,
        use_ema_fallback: bool = True,
    ):
        self.observation_variance = observation_variance
        self.transition_variance = transition_variance
        self.ema_span = ema_span
        self.use_ema_fallback = use_ema_fallback

    def transform(
        self,
        df: pd.DataFrame,
        factor_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        """对给定的因子 panel 执行 Kalman 滤波去噪。

        Parameters
        ----------
        df : pd.DataFrame
            包含 ``date``、``stock_id``（或 ``symbol``）及待去噪因子列的 flat panel。
            必须按 ``stock_id`` + ``date`` 排序或包含足够的时间序列信息。
        factor_cols : list[str] | None
            需要去噪的因子列名。若为 None，自动检测数值列中的因子列。

        Returns
        -------
        pd.DataFrame
            与输入结构相同的 DataFrame，因子列被替换为去噪版本。
        """
        # 统一 stock_id 列名
        df_in = df.copy()
        if "symbol" in df_in.columns and "stock_id" not in df_in.columns:
            df_in = df_in.rename(columns={"symbol": "stock_id"})

        # 自动检测因子列
        if factor_cols is None:
            exclude = {"date", "stock_id", "symbol", "trade_date", "instrument"}
            factor_cols = [
                c
                for c in df_in.columns
                if c not in exclude and pd.api.types.is_numeric_dtype(df_in[c])
            ]

        if not factor_cols:
            logger.warning("KalmanPreprocessor: no factor columns to process")
            return df_in

        # 如果已经是 MultiIndex(date, stock_id)，先 flatten
        if isinstance(df_in.index, pd.MultiIndex):
            df_flat = df_in.reset_index()
            if "symbol" in df_flat.columns and "stock_id" not in df_flat.columns:
                df_flat = df_flat.rename(columns={"symbol": "stock_id"})
        else:
            df_flat = df_in

        logger.info(
            "KalmanPreprocessor: processing %d factors, obs_var=%.2f, trans_var=%.4f",
            len(factor_cols),
            self.observation_variance,
            self.transition_variance,
        )

        use_kalman = _check_kalman()
        if not use_kalman and self.use_ema_fallback:
            logger.info(
                "pykalman not available, using EMA(span=%d) as fallback",
                self.ema_span,
            )
        elif not use_kalman:
            msg = (
                "pykalman is required for KalmanPreprocessor. "
                "Install with `pip install pykalman` or set use_ema_fallback=True."
            )
            raise ImportError(
                msg
            )

        for col in factor_cols:
            if col not in df_flat.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df_flat[col]):
                continue

            def _denoise_stock(s: pd.Series) -> pd.Series:
                if use_kalman:
                    return self._kalman_smooth(s)
                return s.ewm(span=self.ema_span, adjust=False).mean()

            df_flat[col] = df_flat.groupby("stock_id", sort=False)[col].transform(
                _denoise_stock
            )

        return df_flat

    def _kalman_smooth(self, s: pd.Series) -> pd.Series:
        """1D causal Kalman filter；保留旧方法名以兼容已有调用方。"""
        from pykalman import KalmanFilter

        first_val = s.dropna().iloc[0] if s.notna().any() else 0.0
        kf = KalmanFilter(
            initial_state_mean=first_val,
            initial_state_covariance=self.observation_variance,
            transition_matrices=[1.0],
            observation_matrices=[1.0],
            observation_covariance=self.observation_variance,
            transition_covariance=self.transition_variance,
        )
        filtered, _ = kf.filter(s.ffill().fillna(0.0).values)
        return pd.Series(filtered.flatten(), index=s.index)


__all__ = ["KalmanPreprocessor"]
