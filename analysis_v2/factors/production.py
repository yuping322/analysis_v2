"""Production 因子 — 从 OHLCV 计算的 prod_* 因子族（28个）。

源自 ml/platform/components/factors/baseline_factors.py 的迁移。
28 个 prod_* 因子按 production_strategies.py 中定义的数学表达式实现。
每个因子都注册为 FactorBase 子类，支持 compute（单股）和 compute_batch（面板）。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "PROD_FACTOR_NAMES",
    "ProdAmpVolStdFactor",
    "ProdAmtStdFactor",
    "ProdCloseRankStdFactor",
    "ProdCloseStdFactor",
    "ProdDeltaPvNegCorrFactor",
    "ProdFundFlowCorrFactor",
    "ProdIndneutPriceMomentumFactor",
    "ProdIndneutPvNegCorrFactor",
    "ProdIndneutRetAmtStdFactor",
    "ProdIndneutRetVolFactor",
    "ProdIntradayRetStdFactor",
    "ProdLowCloseVarFactor",
    "ProdLowTurnover20dFactor",
    "ProdLowVolumeVarFactor",
    "ProdMarketCapInvFactor",
    "ProdPbInvFactor",
    "ProdPvAnomalyStdFactor",
    "ProdPvNegCorr10dFactor",
    "ProdRelVolumeMomentumFactor",
    "ProdRetAmtStdFactor",
    "ProdRetVolComboFactor",
    "ProdReversal5dFactor",
    "ProdVolExchangeRatioFactor",
    "ProdVolMeanDeclineFactor",
    "ProdVolumeAmplitudeFactor",
    "ProdVwapDeviationDecayFactor",
    "ProdVwapPriceStdFactor",
    "ProdVwapVolComboFactor",
    "compute_production_factors",
]


# ── Cross-sectional helpers ──
def _rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True).fillna(0.5)


def _rolling_sum(df: pd.DataFrame, w: int) -> pd.DataFrame:
    return df.rolling(window=w, min_periods=1).sum()


def _rolling_mean(df: pd.DataFrame, w: int) -> pd.DataFrame:
    return df.rolling(window=w, min_periods=1).mean()


def _rolling_std(df: pd.DataFrame, w: int, ddof: int = 1) -> pd.DataFrame:
    return df.rolling(window=w, min_periods=1).std(ddof=ddof)


def _prod_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.subtract(mu, axis=0).div(sd, axis=0)


def _prod_ts_corr(a: pd.DataFrame, b: pd.DataFrame, w: int) -> pd.DataFrame:
    return a.rolling(w, min_periods=max(w // 2, 2)).corr(b)


def _prod_decay_linear(x: pd.DataFrame, w: int) -> pd.DataFrame:
    return x.ewm(span=w, adjust=False).mean()


def _prod_ts_av_diff(a: pd.DataFrame, b: int) -> pd.DataFrame:
    ma_s = _rolling_mean(a, b)
    ma_l = _rolling_mean(a, b * 2)
    return ma_s - ma_l


def _negate(x: pd.DataFrame) -> pd.DataFrame:
    return -x


def _to_wide(arr, ctx) -> pd.DataFrame:
    """Convert 1D long-form ndarray to wide DataFrame (date × symbol)."""
    daily = ctx.daily
    if arr is None or len(arr) == 0 or daily.empty:
        return pd.DataFrame()
    n = len(daily)
    a = np.asarray(arr, dtype=np.float64)
    if a.size != n:
        a = np.full(n, np.nan, dtype=np.float64)
    df = pd.DataFrame(
        {
            "date": daily["date"].values,
            "symbol": daily["symbol"].values,
            "v": a,
        }
    )
    return df.pivot_table(index="date", columns="symbol", values="v", aggfunc="first")


def _to_long(df_wide, ctx) -> np.ndarray:
    """Convert wide DataFrame back to 1D long-form ndarray aligned with ctx.daily."""
    n = len(ctx.daily)
    if df_wide is None or df_wide.empty:
        return np.full(n, np.nan, dtype=np.float32)
    long_df = ctx.daily[["date", "symbol"]].merge(
        df_wide.stack()
        .reset_index()
        .rename(columns={"level_0": "date", "level_1": "symbol", 0: "v"}),
        on=["date", "symbol"],
        how="left",
    )
    return long_df["v"].to_numpy(dtype=np.float32)


def _ctx_vwap_wide(ctx) -> pd.DataFrame:
    """Compute vwap as amount / volume (wide format); NaN where volume <= 0."""
    amt = _to_wide(ctx.amount, ctx)
    vol = _to_wide(ctx.volume, ctx)
    if amt.empty or vol.empty:
        return pd.DataFrame()
    return amt.where(vol > 0) / vol.where(vol > 0).replace(0, np.nan)


def _batch_ctx(symbols, end_date, start_date, self, **kwargs):
    from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

    ctx = get_or_create_ctx(
        kwargs.get("_ctx"),
        symbols,
        end_date,
        start_date,
        self.data_source,
        self.min_history,
        **kwargs,
    )
    return ctx, vec_to_wide


# ── 28 个 prod_* Factor 类 ──


@FactorRegistry.register("prod_amt_std", aliases=["PROD_AMT_STD"])
class ProdAmtStdFactor(FactorBase):
    name = "prod_amt_std"
    category = "production"
    description = "成交额Std: -1 * rank(ts_std(amount, 10))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(_rank_pct(_negate(_rolling_std(df["amount"], 10))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(amt_w, 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_pv_anomaly_std", aliases=["PROD_PV_ANOMALY_STD"])
class ProdPvAnomalyStdFactor(FactorBase):
    name = "prod_pv_anomaly_std"
    category = "production"
    description = (
        "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)"
    )
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        z1 = _prod_zscore(ret)
        z2 = _prod_zscore(df["close"])
        return _trim_result(
            _rank_pct(_negate(_rolling_std(_negate(z1 + z2), 15))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        ret_w = close_w.pct_change(fill_method=None)
        z1 = _prod_zscore(ret_w)
        z2 = _prod_zscore(close_w)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(_negate(z1 + z2), 15))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_vol_mean_decline", aliases=["PROD_VOL_MEAN_DECLINE"])
class ProdVolMeanDeclineFactor(FactorBase):
    name = "prod_vol_mean_decline"
    category = "production"
    description = "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))"
    min_history = 80

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 80, 80) if count else 80,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_prod_ts_av_diff(_rolling_mean(df["amount"], 60), 20))),
            count,
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        return v2w(
            _to_long(
                _rank_pct(_negate(_prod_ts_av_diff(_rolling_mean(amt_w, 60), 20))), ctx
            ),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_close_rank_std", aliases=["PROD_CLOSE_RANK_STD"])
class ProdCloseRankStdFactor(FactorBase):
    name = "prod_close_rank_std"
    category = "production"
    description = "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_rolling_std(_rank_pct(df["close"]), 15))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(_rank_pct(close_w), 15))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_amp_vol_std", aliases=["PROD_AMP_VOL_STD"])
class ProdAmpVolStdFactor(FactorBase):
    name = "prod_amp_vol_std"
    category = "production"
    description = "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        z1 = _prod_zscore(df["volume"])
        z2 = _prod_zscore(df["close"])
        return _trim_result(
            _rank_pct(_negate(_rolling_std(_negate(z1 + z2), 13))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        vol_w = _to_wide(ctx.volume, ctx)
        close_w = _to_wide(ctx.close, ctx)
        z1 = _prod_zscore(vol_w)
        z2 = _prod_zscore(close_w)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(_negate(z1 + z2), 13))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_indneut_ret_amt_std", aliases=["PROD_INDNEUT_RET_AMT_STD"]
)
class ProdIndneutRetAmtStdFactor(FactorBase):
    name = "prod_indneut_ret_amt_std"
    category = "production"
    description = (
        "IndNeut收益额Std: rank(indneutralize(-ts_std(ret*amount,10), industry))"
    )
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        return _trim_result(
            _rank_pct(_negate(_rolling_std(ret * df["amount"], 10))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        amt_w = _to_wide(ctx.amount, ctx)
        ret_w = close_w.pct_change(fill_method=None)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(ret_w * amt_w, 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_intraday_ret_std", aliases=["PROD_INTRADAY_RET_STD"])
class ProdIntradayRetStdFactor(FactorBase):
    name = "prod_intraday_ret_std"
    category = "production"
    description = "日内收益Std: -1 * rank(ts_std(close/open-1, 15))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        open_p = kwargs.get("open")
        if open_p is None:
            return pd.Series(np.nan, index=df.index)
        return _trim_result(
            _rank_pct(_negate(_rolling_std(df["close"] / open_p - 1, 15))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        open_w = _to_wide(ctx.open_, ctx)
        close_w = _to_wide(ctx.close, ctx)
        open_p = kwargs.get("open")
        if open_p is not None:
            open_w = pd.DataFrame(open_p, index=close_w.index, columns=close_w.columns)
        if open_w.empty:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(close_w / open_w - 1, 15))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_close_std", aliases=["PROD_CLOSE_STD"])
class ProdCloseStdFactor(FactorBase):
    name = "prod_close_std"
    category = "production"
    description = "收盘价Std: -1 * rank(ts_std(close, 15))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(_rank_pct(_negate(_rolling_std(df["close"], 15))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(close_w, 15))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_ret_amt_std", aliases=["PROD_RET_AMT_STD"])
class ProdRetAmtStdFactor(FactorBase):
    name = "prod_ret_amt_std"
    category = "production"
    description = "收益额Std: -1 * rank(ts_std(ret*amount, 10))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        return _trim_result(
            _rank_pct(_negate(_rolling_std(ret * df["amount"], 10))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        amt_w = _to_wide(ctx.amount, ctx)
        ret_w = close_w.pct_change(fill_method=None)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(ret_w * amt_w, 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_vwap_price_std", aliases=["PROD_VWAP_PRICE_STD"])
class ProdVwapPriceStdFactor(FactorBase):
    name = "prod_vwap_price_std"
    category = "production"
    description = "VWAP价Std: -1 * ts_std(rank(vwap*close), 15)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        v = _rank_pct(df["vwap"] * df["close"])
        return _trim_result(_rank_pct(_negate(_rolling_std(v, 15))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        vwap_w = _ctx_vwap_wide(ctx)
        close_w = _to_wide(ctx.close, ctx)
        if vwap_w.empty:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        v = _rank_pct(vwap_w * close_w)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(v, 15))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_vwap_vol_combo", aliases=["PROD_VWAP_VOL_COMBO"])
class ProdVwapVolComboFactor(FactorBase):
    name = "prod_vwap_vol_combo"
    category = "production"
    description = "VWAP量组合波动: -1 * ts_std(negate(zscore(vwap)+zscore(volume)), 13)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        z1 = _prod_zscore(df["vwap"])
        z2 = _prod_zscore(df["volume"])
        return _trim_result(
            _rank_pct(_negate(_rolling_std(_negate(z1 + z2), 13))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        vwap_w = _ctx_vwap_wide(ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        if vwap_w.empty:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        z1 = _prod_zscore(vwap_w)
        z2 = _prod_zscore(vol_w)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(_negate(z1 + z2), 13))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_pv_neg_corr_10d", aliases=["PROD_PV_NEG_CORR_10D"])
class ProdPvNegCorr10dFactor(FactorBase):
    name = "prod_pv_neg_corr_10d"
    category = "production"
    description = "价量负相关10d: rank(negate(ts_corr(close, volume, 10)))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_prod_ts_corr(df["close"], df["volume"], 10))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_prod_ts_corr(close_w, vol_w, 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_delta_pv_neg_corr", aliases=["PROD_DELTA_PV_NEG_CORR"])
class ProdDeltaPvNegCorrFactor(FactorBase):
    name = "prod_delta_pv_neg_corr"
    category = "production"
    description = "Delta价量负相关: rank(negate(ts_corr(ts_delta(close,5), ts_delta(volume,5), 15)))"
    min_history = 40

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 40, 40) if count else 40,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        d_c = df["close"].diff(5)
        d_v = df["volume"].diff(5)
        return _trim_result(_rank_pct(_negate(_prod_ts_corr(d_c, d_v, 15))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        d_c = close_w.diff(5)
        d_v = vol_w.diff(5)
        return v2w(
            _to_long(_rank_pct(_negate(_prod_ts_corr(d_c, d_v, 15))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_indneut_pv_neg_corr", aliases=["PROD_INDNEUT_PV_NEG_CORR"]
)
class ProdIndneutPvNegCorrFactor(FactorBase):
    name = "prod_indneut_pv_neg_corr"
    category = "production"
    description = "IndNeut价量负相关: rank(indneutralize(negate(ts_corr(close,volume,10)), industry))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_prod_ts_corr(df["close"], df["volume"], 10))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_prod_ts_corr(close_w, vol_w, 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_indneut_price_momentum", aliases=["PROD_INDNEUT_PRICE_MOMENTUM"]
)
class ProdIndneutPriceMomentumFactor(FactorBase):
    name = "prod_indneut_price_momentum"
    category = "production"
    description = (
        "IndNeut价格动量: -1 * rank(indneutralize(ts_delta(close,20), industry))"
    )
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(_rank_pct(_negate(df["close"].diff(20))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(close_w.diff(20))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_indneut_price_momentum_pos", aliases=["PROD_INDNEUT_PRICE_MOMENTUM_POS"]
)
class ProdIndneutPriceMomentumPosFactor(FactorBase):
    """P4_BestV5 口径：与 prod_indneut_price_momentum 同一子因子，但方向相反。

    P4/P5 的表达式文档从批量导入历史起就已互相矛盾（P4 为正号、P5 为负号），
    但两者共享同一份实现（负号）。这里拆出正号独立实现，让 P4 使用自己
    验证方向下挂名的历史业绩（OOS IC=0.043, Sharpe=1.92），不再受 P5 的
    因子改动影响；P5 继续使用原 prod_indneut_price_momentum（负号）。
    """

    name = "prod_indneut_price_momentum_pos"
    category = "production"
    description = (
        "IndNeut价格动量(P4口径): rank(indneutralize(ts_delta(close,20), industry))"
    )
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(_rank_pct(df["close"].diff(20)), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        return v2w(
            _to_long(_rank_pct(close_w.diff(20)), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_indneut_ret_vol", aliases=["PROD_INDNEUT_RET_VOL"])
class ProdIndneutRetVolFactor(FactorBase):
    name = "prod_indneut_ret_vol"
    category = "production"
    description = "IndNeut收益波动: rank(indneutralize(-ts_std(ret,10), industry))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        return _trim_result(_rank_pct(_negate(_rolling_std(ret, 10))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        ret_w = close_w.pct_change(fill_method=None)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(ret_w, 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_ret_vol_combo", aliases=["PROD_RET_VOL_COMBO"])
class ProdRetVolComboFactor(FactorBase):
    name = "prod_ret_vol_combo"
    category = "production"
    description = "收益量组合波动: -1 * ts_std(negate(zscore(ret)+zscore(volume)), 10)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        z1 = _prod_zscore(ret)
        z2 = _prod_zscore(df["volume"])
        return _trim_result(
            _rank_pct(_negate(_rolling_std(_negate(z1 + z2), 10))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        ret_w = close_w.pct_change(fill_method=None)
        z1 = _prod_zscore(ret_w)
        z2 = _prod_zscore(vol_w)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(_negate(z1 + z2), 10))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_rel_volume_momentum", aliases=["PROD_REL_VOLUME_MOMENTUM"]
)
class ProdRelVolumeMomentumFactor(FactorBase):
    name = "prod_rel_volume_momentum"
    category = "production"
    description = (
        "相对成交额动量: -1 * rank(decay_linear(amount/ts_mean(amount,20), 5))"
    )
    min_history = 40

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 40, 40) if count else 40,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        avg_amt = _rolling_mean(df["amount"], 20)
        ratio = df["amount"] / avg_amt.replace(0, np.nan)
        return _trim_result(_rank_pct(_negate(_prod_decay_linear(ratio, 5))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        avg_amt = _rolling_mean(amt_w, 20)
        ratio = amt_w / avg_amt.replace(0, np.nan)
        return v2w(
            _to_long(_rank_pct(_negate(_prod_decay_linear(ratio, 5))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_rel_volume_momentum_pos", aliases=["PROD_REL_VOLUME_MOMENTUM_POS"]
)
class ProdRelVolumeMomentumPosFactor(FactorBase):
    """P4_BestV5 口径 — 见 ProdIndneutPriceMomentumPosFactor 的说明。"""

    name = "prod_rel_volume_momentum_pos"
    category = "production"
    description = (
        "相对成交额动量(P4口径): rank(decay_linear(amount/ts_mean(amount,20), 5))"
    )
    min_history = 40

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 40, 40) if count else 40,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        avg_amt = _rolling_mean(df["amount"], 20)
        ratio = df["amount"] / avg_amt.replace(0, np.nan)
        return _trim_result(_rank_pct(_prod_decay_linear(ratio, 5)), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        avg_amt = _rolling_mean(amt_w, 20)
        ratio = amt_w / avg_amt.replace(0, np.nan)
        return v2w(
            _to_long(_rank_pct(_prod_decay_linear(ratio, 5)), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register(
    "prod_vwap_deviation_decay", aliases=["PROD_VWAP_DEVIATION_DECAY"]
)
class ProdVwapDeviationDecayFactor(FactorBase):
    name = "prod_vwap_deviation_decay"
    category = "production"
    description = "VWAP偏离衰减: rank(-1 * decay_linear(close/vwap, 5))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ratio = df["close"] / df["vwap"].replace(0, np.nan)
        return _trim_result(_rank_pct(_negate(_prod_decay_linear(ratio, 5))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        vwap_w = _ctx_vwap_wide(ctx)
        if vwap_w.empty:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        ratio = close_w / vwap_w.replace(0, np.nan)
        return v2w(
            _to_long(_rank_pct(_negate(_prod_decay_linear(ratio, 5))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_low_close_var", aliases=["PROD_LOW_CLOSE_VAR"])
class ProdLowCloseVarFactor(FactorBase):
    name = "prod_low_close_var"
    category = "production"
    description = "低收盘价方差: rank(-1 * Vari(close, 20))"
    min_history = 40

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 40, 40) if count else 40,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_rolling_std(df["close"], 20) ** 2)), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(close_w, 20) ** 2)), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_low_volume_var", aliases=["PROD_LOW_VOLUME_VAR"])
class ProdLowVolumeVarFactor(FactorBase):
    name = "prod_low_volume_var"
    category = "production"
    description = "低成交量方差: rank(-1 * Vari(volume, 20))"
    min_history = 40

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 40, 40) if count else 40,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_rolling_std(df["volume"], 20) ** 2)), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        vol_w = _to_wide(ctx.volume, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(vol_w, 20) ** 2)), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_volume_amplitude", aliases=["PROD_VOLUME_AMPLITUDE"])
class ProdVolumeAmplitudeFactor(FactorBase):
    name = "prod_volume_amplitude"
    category = "production"
    description = "成交额振幅: -1 * ts_std(negate(zscore(amount)+zscore(close)), 13)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        z1 = _prod_zscore(df["amount"])
        z2 = _prod_zscore(df["close"])
        return _trim_result(
            _rank_pct(_negate(_rolling_std(_negate(z1 + z2), 13))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        close_w = _to_wide(ctx.close, ctx)
        z1 = _prod_zscore(amt_w)
        z2 = _prod_zscore(close_w)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_std(_negate(z1 + z2), 13))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_vol_exchange_ratio", aliases=["PROD_VOL_EXCHANGE_RATIO"])
class ProdVolExchangeRatioFactor(FactorBase):
    name = "prod_vol_exchange_ratio"
    category = "production"
    description = "量换比率: rank(amount / ts_std(volume, 20))"
    min_history = 40

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 40, 40) if count else 40,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        v_std = _rolling_std(df["volume"], 20)
        ratio = df["amount"] / v_std.replace(0, np.nan)
        return _trim_result(_rank_pct(ratio), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        v_std = _rolling_std(vol_w, 20)
        ratio = amt_w / v_std.replace(0, np.nan)
        return v2w(
            _to_long(_rank_pct(ratio), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_fund_flow_corr", aliases=["PROD_FUND_FLOW_CORR"])
class ProdFundFlowCorrFactor(FactorBase):
    name = "prod_fund_flow_corr"
    category = "production"
    description = "资金流相关性: -1 * rank(ts_corr(close, amount, 60))"
    min_history = 80

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 80, 80) if count else 80,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_negate(_prod_ts_corr(df["close"], df["amount"], 60))), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        amt_w = _to_wide(ctx.amount, ctx)
        return v2w(
            _to_long(_rank_pct(_negate(_prod_ts_corr(close_w, amt_w, 60))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_fund_flow_corr_pos", aliases=["PROD_FUND_FLOW_CORR_POS"])
class ProdFundFlowCorrPosFactor(FactorBase):
    """P4_BestV5 口径 — 见 ProdIndneutPriceMomentumPosFactor 的说明。"""

    name = "prod_fund_flow_corr_pos"
    category = "production"
    description = "资金流相关性(P4口径): rank(ts_corr(close, amount, 60))"
    min_history = 80

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 80, 80) if count else 80,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(
            _rank_pct(_prod_ts_corr(df["close"], df["amount"], 60)), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        amt_w = _to_wide(ctx.amount, ctx)
        return v2w(
            _to_long(_rank_pct(_prod_ts_corr(close_w, amt_w, 60)), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_reversal_5d", aliases=["PROD_REVERSAL_5D"])
class ProdReversal5dFactor(FactorBase):
    name = "prod_reversal_5d"
    category = "production"
    description = "反转事件_5d: rank(-1 * ts_sum(returns, 5))"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None)
        return _trim_result(_rank_pct(_negate(_rolling_sum(ret, 5))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        close_w = _to_wide(ctx.close, ctx)
        ret_w = close_w.pct_change(fill_method=None)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_sum(ret_w, 5))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_low_turnover_20d", aliases=["PROD_LOW_TURNOVER_20D"])
class ProdLowTurnover20dFactor(FactorBase):
    name = "prod_low_turnover_20d"
    category = "production"
    description = "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))"
    min_history = 60

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 60, 60) if count else 60,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        adv20 = _rolling_mean(df["amount"], 20)
        ratio = df["volume"] / adv20.replace(0, np.nan)
        return _trim_result(_rank_pct(_negate(_rolling_mean(ratio, 20))), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        amt_w = _to_wide(ctx.amount, ctx)
        vol_w = _to_wide(ctx.volume, ctx)
        adv20 = _rolling_mean(amt_w, 20)
        ratio = vol_w / adv20.replace(0, np.nan)
        return v2w(
            _to_long(_rank_pct(_negate(_rolling_mean(ratio, 20))), ctx),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("prod_market_cap_inv", aliases=["PROD_MARKET_CAP_INV"])
class ProdMarketCapInvFactor(FactorBase):
    name = "prod_market_cap_inv"
    category = "production"
    description = "小市值因子: rank(-1 * circulating_market_cap)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        cap = kwargs.get("circ_mv") or kwargs.get("market_cap")
        if cap is None:
            return pd.Series(np.nan, index=df.index)
        return _trim_result(_rank_pct(_negate(cap)), count)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        cap = kwargs.get("circ_mv") or kwargs.get("market_cap")
        if cap is not None:
            return _rank_pct(_negate(cap))
        ctx, _ = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        sd = start_date or ctx.start_date
        ed = end_date or (ctx.daily["date"].max() if not ctx.daily.empty else None)
        if sd is None or ed is None:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        mcap_panel = cache.get("market_cap", str(sd), str(ed))
        if mcap_panel is None or mcap_panel.empty:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        return _rank_pct(_negate(mcap_panel))


@FactorRegistry.register("prod_pb_inv", aliases=["PROD_PB_INV"])
class ProdPbInvFactor(FactorBase):
    name = "prod_pb_inv"
    category = "production"
    description = "低PB筛选: rank(-1 * pb_ratio)"
    min_history = 30

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=max(count + 30, 30) if count else 30,
            adjust="none",
        )
        if df.empty:
            return pd.Series(dtype=float)
        pbr = kwargs.get("pb") or kwargs.get("pb_ratio")
        if pbr is not None:
            return _trim_result(_rank_pct(_negate(pbr)), count)
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        pbr = kwargs.get("pb") or kwargs.get("pb_ratio")
        if pbr is not None:
            return _rank_pct(_negate(pbr))
        ctx, _ = _batch_ctx(symbols, end_date, start_date, self, _ctx=_ctx, **kwargs)
        if ctx.daily.empty:
            return pd.DataFrame()
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        sd = start_date or ctx.start_date
        ed = end_date or (ctx.daily["date"].max() if not ctx.daily.empty else None)
        if sd is None or ed is None:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        pb_panel = cache.get("pb_ratio", str(sd), str(ed))
        if pb_panel is None or pb_panel.empty:
            return pd.DataFrame({s: pd.Series(dtype=float) for s in symbols})
        return _rank_pct(_negate(pb_panel))


# ── 便捷函数：从 panels dict 计算 production 因子 ──
def compute_production_factors(
    panels: dict[str, pd.DataFrame],
    factor_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute production factor panels from raw market data dict.

    Uses the FactorBase subclasses registered in this module to compute
    factor panels from a dict of raw market data panels.
    """
    from .base import FactorRegistry as _FR

    if factor_names is None:
        factor_names = [k for k in _FR._registry if k.startswith("prod_")]

    results: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        cls = _FR._registry.get(name)
        if cls is None:
            continue
        dep_names = {
            "close",
            "volume",
            "amount",
            "open",
            "high",
            "low",
            "vwap",
            "circ_mv",
            "market_cap",
            "pb",
            "pb_ratio",
            "f_score",
            "large_net_inflow",
        }
        kwargs = {k: panels[k] for k in dep_names if k in panels}
        try:
            result = cls().compute_batch(
                symbols=list(panels.get("close", pd.DataFrame()).columns),
                serial=False,
                **kwargs,
            )
            if result is not None and not result.empty:
                results[name] = result
        except Exception:
            pass
    return results


PROD_FACTOR_NAMES = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_vol_mean_decline",
    "prod_close_rank_std",
    "prod_amp_vol_std",
    "prod_indneut_ret_amt_std",
    "prod_intraday_ret_std",
    "prod_close_std",
    "prod_ret_amt_std",
    "prod_vwap_price_std",
    "prod_vwap_vol_combo",
    "prod_pv_neg_corr_10d",
    "prod_delta_pv_neg_corr",
    "prod_indneut_pv_neg_corr",
    "prod_indneut_price_momentum",
    "prod_indneut_price_momentum_pos",
    "prod_indneut_ret_vol",
    "prod_ret_vol_combo",
    "prod_rel_volume_momentum",
    "prod_rel_volume_momentum_pos",
    "prod_vwap_deviation_decay",
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_volume_amplitude",
    "prod_vol_exchange_ratio",
    "prod_fund_flow_corr",
    "prod_fund_flow_corr_pos",
    "prod_reversal_5d",
    "prod_low_turnover_20d",
    "prod_market_cap_inv",
    "prod_pb_inv",
]
