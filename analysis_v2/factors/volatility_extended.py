"""
高阶波动率因子 —— 波动率类因子扩展

Parkinson、Garman-Klass 等高效波动率估计，以及下行风险、VaR、多周期年化波动率。
涵盖高频波动率估计方法、尾部风险度量及不同时间窗口的历史波动率。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.field_mapping import require_columns
from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from ..indicators.indicators import volatility
from .base import FactorBase, FactorRegistry


@FactorRegistry.register("atr_norm", aliases=["ATR_NORM"])
class ATRNormFactor(FactorBase):
    name = "atr_norm"
    category = "volatility"
    description = "ATR标准化（ATR相对价格水平）"
    detail = (
        "数据来源：日线行情 (stock_daily: high, low, close)\n"
        "构造/计算方法：\n"
        "1. 计算True Range：TRₜ = max(Hₜ-Lₜ, |Hₜ-Cₜ₋₁|, |Lₜ-Cₜ₋₁|)\n"
        "2. 计算ATR：ATR₁₄ = (TR₁ + TR₂ + ... + TR₁₄) / 14（指数平滑方式）\n"
        "3. ATR_NORM = ATR₁₄ / Closeₜ\n"
        "4. 结果截断至[0, 1]区间，inf/-inf替换为NaN\n"
        "注：本实现调用 atr(high, low, close, 14)\n"
        "经济含义：平均真实波幅相对于价格的比率，衡量单位价格的日内波动剧烈程度\n"
        "符号处理/解读：值域[0, 1]，值越大表示相对波动越剧烈；接近0表示价格极度平稳\n"
        "缺失处理：至少需要前14+1笔数据计算首个ATR值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：跨股票波动率横向比较（消除了价格尺度差异）；适用于止损设定、仓位管理；极端低价股因分母小可能导致值偏高"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import atr

        atr_val = atr(df["high"], df["low"], df["close"], 14)
        result = (
            safe_divide(atr_val, df["close"])
            .clip(lower=0, upper=1)
            .replace([np.inf, -np.inf], np.nan)
        )
        return _trim_result(result, count)


@FactorRegistry.register("parkinson_vol_20", aliases=["PARKINSON_VOL_20"])
class ParkinsonVol20Factor(FactorBase):
    name = "parkinson_vol_20"
    category = "volatility"
    description = "Parkinson波动率（基于高低价的高效波动率估计）"
    detail = (
        "数据来源：日线行情 (stock_daily: high, low)\n"
        "构造/计算方法：\n"
        "1. 构造区间：Rangeᵢ = ln(Hᵢ / Lᵢ)\n"
        "2. 对每日 Rangeᵢ² 取20日均值：σ² = Σ(Rangeᵢ²) / 20\n"
        "3. Parkinson估计量：σ = √(σ² / (4 × ln2))\n"
        "4. 年化：annualized = σ × √252\n"
        "注：本实现使用 np.sqrt(log_hl.rolling(20).mean() / (4*np.log(2))) * np.sqrt(252)\n"
        "经济含义：利用日内高低价区间估计波动率，相比传统收盘价波动率信息效率更高（包含日内极值信息）\n"
        "符号处理/解读：输出为年化波动率（小数形式），值越大波动越剧烈\n"
        "缺失处理：至少需要前20笔数据，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：比收盘价波动率更高效，适用于包含日内极值信息的波动率估计；在趋势市中可能低估真实波动（因忽略跳空）"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(
            252
        )
        return _trim_result(result, count)


@FactorRegistry.register("garman_klass_vol_20", aliases=["GARMAN_KLASS_VOL_20"])
class GarmanKlassVol20Factor(FactorBase):
    name = "garman_klass_vol_20"
    category = "volatility"
    description = "Garman-Klass波动率（基于OHLC的高效波动率估计）"
    detail = (
        "数据来源：日线行情 (stock_daily: open, high, low, close)\n"
        "构造/计算方法：\n"
        "1. OHLC取对数：o=ln(Open), h=ln(High), l=ln(Low), c=ln(Close)\n"
        "2. 每日Garman-Klass估计量：\n"
        "   gkᵢ = 0.5×(hᵢ-lᵢ)² - (2ln2-1)×(cᵢ-oᵢ)²\n"
        "3. 20日滚动均值取正值：σ² = max(Σgkᵢ/20, 0)\n"
        "4. 开方年化：σ = √σ² × √252\n"
        "注：同时利用开盘价、收盘价、最高价、最低价信息，比Parkinson更高效\n"
        "经济含义：利用开盘价、最高价、最低价、收盘价联合估计波动率，信息效率优于Parkinson估计量\n"
        "符号处理/解读：输出为年化波动率（小数形式），值越大波动越剧烈\n"
        "缺失处理：至少需要前20笔数据，不足时返回NaN；滚动均值取max(0, ·)避免负方差；返回时截断至请求长度\n"
        "使用场景/局限：最有效的OHLC波动率估计量之一，适用于量化研究中的波动率建模；在开盘跳空较大时仍有偏差"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        co_ratio = safe_divide(df["close"], df["open"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=20).mean()
        gk_mean = np.maximum(gk_mean, 0)
        result = np.sqrt(gk_mean) * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register(
    "yang_zhang_vol_20", aliases=["YANG_ZHANG_VOL_20", "YZ_VOL_20"]
)
class YangZhangVol20Factor(FactorBase):
    name = "yang_zhang_vol_20"
    category = "volatility"
    description = "Yang-Zhang波动率（隔夜+日内+Rogers-Satchell三分量最优估计）"
    detail = (
        "数据来源：日线行情 (stock_daily: open, high, low, close)\n"
        "构造/计算方法（Yang & Zhang 2000）：\n"
        "1. 隔夜收益：o_i = ln(Open_i/Close_{i-1})；20日滚动方差 σ²_overnight\n"
        "2. 日内收益：c_i = ln(Close_i/Open_i)；20日滚动方差 σ²_oc\n"
        "3. Rogers-Satchell项：rs_i = ln(H_i/C_i)ln(H_i/O_i) + ln(L_i/C_i)ln(L_i/O_i)；"
        "20日滚动均值 σ²_rs\n"
        "4. k = 0.34/(1.34+(n+1)/(n-1))，n=20\n"
        "5. σ²_YZ = σ²_overnight + k×σ²_oc + (1-k)×σ²_rs；年化：σ = √max(σ²_YZ,0) × √252\n"
        "经济含义：同时利用隔夜跳空、日内收益与OHLC信息的最小方差波动率估计量，"
        "理论上比Parkinson/Garman-Klass更能应对隔夜跳空导致的低估\n"
        "符号处理/解读：输出为年化波动率（小数形式）\n"
        "缺失处理：不足21笔数据时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：跳空频繁（如A股涨跌停后开盘）的市场中比纯日内估计量更稳健；"
        "计算窗口固定20日，短期噪音仍可能影响估计"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        window = 20
        prev_close = df["close"].shift(1)
        overnight = np.log(safe_divide(df["open"], prev_close).clip(lower=1e-10))
        open_to_close = np.log(safe_divide(df["close"], df["open"]).clip(lower=1e-10))
        log_ho = np.log(safe_divide(df["high"], df["open"]).clip(lower=1e-10))
        log_hc = np.log(safe_divide(df["high"], df["close"]).clip(lower=1e-10))
        log_lo = np.log(safe_divide(df["low"], df["open"]).clip(lower=1e-10))
        log_lc = np.log(safe_divide(df["low"], df["close"]).clip(lower=1e-10))
        rs = log_hc * log_ho + log_lc * log_lo

        var_overnight = overnight.rolling(window=window).var()
        var_oc = open_to_close.rolling(window=window).var()
        var_rs = rs.rolling(window=window).mean()

        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        var_yz = var_overnight + k * var_oc + (1 - k) * var_rs
        result = np.sqrt(np.maximum(var_yz, 0)) * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register(
    "jump_risk_overnight_20", aliases=["JUMP_RISK_OVERNIGHT_20", "跳跃风险"]
)
class JumpRiskOvernightFactor(FactorBase):
    name = "jump_risk_overnight_20"
    category = "volatility"
    description = "跳跃风险（隔夜跳空日频代理，超过3倍日收益标准差的次数占比）"
    detail = (
        "数据来源：日线行情 (stock_daily: open, close)\n"
        "构造/计算方法：\n"
        "1. 隔夜跳空收益：gap_i = ln(Open_i/Close_{i-1})\n"
        "2. 20日滚动窗口内日收益率标准差 σ_ret\n"
        "3. 跳跃日计数：1{|gap_i| > 3×σ_ret}，窗口内求和\n"
        "4. 跳跃风险 = 跳跃日计数 / 20\n"
        "近似说明：用户清单原始定义基于分钟级日内收益的3σ跳跃次数占比"
        "（需要 stock_minute 数据，本地未同步）。本因子改用隔夜跳空收益"
        "（open/前收盘）作为日频可得的跳跃代理——隔夜跳空是A股最主要的"
        "跳跃来源之一（涨跌停/隔夜消息），但不捕捉日内分钟级跳跃\n"
        "经济含义：跳跃风险越高，价格路径越不连续，尾部风险越大\n"
        "缺失处理：不足21笔数据时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：日频代理，无法替代真正的高频已实现跳跃检测"
        "（需要 stock_minute 数据支持时可扩展为分钟级版本）"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        window = 20
        prev_close = df["close"].shift(1)
        gap = np.log(safe_divide(df["open"], prev_close).clip(lower=1e-10))
        daily_ret = safe_divide(df["close"] - prev_close, prev_close)
        rolling_std = daily_ret.rolling(window=window).std()
        is_jump = (gap.abs() > 3 * rolling_std).astype(float)
        result = is_jump.rolling(window=window).sum() / window
        return _trim_result(result, count)


@FactorRegistry.register("downside_risk", aliases=["DOWNSIDE_RISK"])
class DownsideRiskFactor(FactorBase):
    name = "downside_risk"
    category = "volatility"
    description = "下行风险（仅计算负收益的标准差）"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取20日滚动窗口内的负收益率序列 [rⱼ | rⱼ < 0]\n"
        "3. 下行标准差：σ_down = Std(rⱼ)，样本数≥2时有效\n"
        "4. 年化：σ_down_annual = σ_down × √252\n"
        "注：本实现使用 rolling(20).apply(_downside_std) * np.sqrt(252)\n"
        "经济含义：仅度量价格下跌一侧的波动风险，区分投资者关注的下行波动与上行波动，符合前景理论\n"
        "符号处理/解读：输出为正数（年化波动率），值越大表示下行风险越高；零表示窗口内无负收益\n"
        "缺失处理：窗口内负收益样本数<2时返回0；至少需要前20笔数据；返回时截断至请求长度\n"
        "使用场景/局限：风险预算、下行风险规避策略、Sortino比率计算组件；窗口较短时估计不稳定，建议结合较长周期使用"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        returns = safe_divide(df["close"], df["close"].shift(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.log(returns)
        returns = pd.Series(log_returns, index=df.index)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(
            252
        )
        return _trim_result(result, count)


@FactorRegistry.register("var_95_20", aliases=["VAR_95_20"])
class VaR95_20Factor(FactorBase):
    name = "var_95_20"
    category = "volatility"
    description = "20日95% VaR（在险价值）"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取20日滚动窗口收益率序列 [rₜ, rₜ₋₁, ..., rₜ₋₁₉]\n"
        "3. VaR₉₅ = Quantile(r, 0.05)，即5%分位数（历史模拟法）\n"
        "注：输出为负值表示最大损失\n"
        "经济含义：在95%置信水平下，未来20个交易日可能的最大损失；VaR是金融风险管理核心指标\n"
        "符号处理/解读：输出为负值（表示损失），数值越小（越负）表示尾部风险越大；如-0.05表示95%概率下最大日损失不超过5%\n"
        "缺失处理：窗口内有效值<2或唯一值≤1时返回NaN；需满20个min_periods才计算；返回时截断至请求长度\n"
        "使用场景/局限：风险限额设定、组合风险监控；历史模拟法假设历史分布可重复，极端行情下VaR可能低估尾部风险"
    )
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        returns = safe_divide(df["close"], df["close"].shift(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.log(returns)
        returns = pd.Series(log_returns, index=df.index)

        def _safe_quantile(x):
            valid = x[~pd.isna(x)]
            if len(valid) < 2:
                return np.nan
            if valid.nunique() <= 1:
                return np.nan
            return pd.Series(valid).quantile(0.05)

        result = returns.rolling(window=20, min_periods=20).apply(
            _safe_quantile, raw=False
        )
        return _trim_result(result, count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import rolling_quantile, shift

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )

        shifted = shift(ctx.close, ctx.gl, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.log(np.where(shifted != 0, ctx.close / shifted, np.nan))
        result = rolling_quantile(log_returns, ctx.gl, 20, 0.05)

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("volatility_20", aliases=["VOLATILITY_20"])
class Volatility20Factor(FactorBase):
    name = "volatility_20"
    category = "volatility"
    description = "20日年化波动率"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取20日滚动窗口 [rₜ, rₜ₋₁, ..., rₜ₋₁₉]\n"
        "3. 计算标准差：σ = √(Σ(rᵢ - r̄)² / 20)，其中 r̄ = Σrᵢ / 20\n"
        "4. 年化：σ_annual = σ × √252\n"
        "注：本实现调用 volatility(close, window=20, annualize=True)\n"
        "经济含义：20日历史波动率，衡量过去20个交易日价格的波动剧烈程度，是经典的风险度量指标\n"
        "符号处理/解读：输出为年化波动率（小数形式），值越大表示短期风险越高\n"
        "缺失处理：至少需要前20笔数据计算首个有效值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：短期波动率度量，用于风险评价、波动率择时；窗口较短，对突发事件反应灵敏但噪音较大"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = volatility(df["close"], window=20, annualize=True)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_60", aliases=["VOLATILITY_60"])
class Volatility60Factor(FactorBase):
    name = "volatility_60"
    category = "volatility"
    description = "60日年化波动率"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取60日滚动窗口 [rₜ, rₜ₋₁, ..., rₜ₋₅₉]\n"
        "3. 计算标准差：σ = √(Σ(rᵢ - r̄)² / 60)，其中 r̄ = Σrᵢ / 60\n"
        "4. 年化：σ_annual = σ × √252\n"
        "注：本实现调用 volatility(close, window=60, annualize=True)\n"
        "经济含义：中期历史波动率，衡量过去60个交易日（约一个季度）的价格波动程度\n"
        "符号处理/解读：输出为年化波动率（小数形式），值越大表示中期风险越高\n"
        "缺失处理：至少需要前60笔数据计算首个有效值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：中期波动率度量，用于组合风险预算、波动率趋势判断；相比20日更平滑，但滞后性更大"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = volatility(df["close"], window=60, annualize=True)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_120", aliases=["VOLATILITY_120"])
class Volatility120Factor(FactorBase):
    name = "volatility_120"
    category = "volatility"
    description = "120日年化波动率"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取120日滚动窗口 [rₜ, rₜ₋₁, ..., rₜ₋₁₁₉]\n"
        "3. 计算标准差：σ = √(Σ(rᵢ - r̄)² / 120)，其中 r̄ = Σrᵢ / 120\n"
        "4. 年化：σ_annual = σ × √252\n"
        "注：本实现调用 volatility(close, window=120, annualize=True)\n"
        "经济含义：中长期历史波动率，衡量过去120个交易日（约半年）的价格波动程度\n"
        "符号处理/解读：输出为年化波动率（小数形式），值越大表示中长期风险越高\n"
        "缺失处理：至少需要前120笔数据计算首个有效值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：中长期波动率度量，用于大类资产配置、波动率长期趋势研判；对短期突变反应迟钝"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = volatility(df["close"], window=120, annualize=True)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_250", aliases=["VOLATILITY_250"])
class Volatility250Factor(FactorBase):
    name = "volatility_250"
    category = "volatility"
    description = "250日年化波动率"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取250日滚动窗口 [rₜ, rₜ₋₁, ..., rₜ₋₂₄₉]\n"
        "3. 计算标准差：σ = √(Σ(rᵢ - r̄)² / 250)，其中 r̄ = Σrᵢ / 250\n"
        "4. 年化：σ_annual = σ × √252\n"
        "注：本实现调用 volatility(close, window=250, annualize=True)\n"
        "经济含义：长期历史波动率，衡量过去250个交易日（约一年）的价格波动程度，是标准年化波动率\n"
        "符号处理/解读：输出为年化波动率（小数形式），值越大表示长期风险越高\n"
        "缺失处理：至少需要前250笔数据计算首个有效值，不足时返回NaN；返回时截断至请求长度\n"
        "使用场景/局限：长期波动率度量，用于因子风险模型、长期资本成本估算、衍生品定价参考；对近期波动变化最不敏感"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = volatility(df["close"], window=250, annualize=True)
        return _trim_result(result, count)


@FactorRegistry.register("vol_expand_ratio", aliases=["VOL_EXPAND"])
class VolExpandRatioFactor(FactorBase):
    name = "vol_expand_ratio"
    category = "volatility"
    description = "波动率扩张比: min(vol(5)/vol(60)/2.0, 1.0)"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 计算每日对数收益率：rᵢ = ln(Closeᵢ / Closeᵢ₋₁)\n"
        "2. 取5日滚动标准差：vol_s = std(r, 5)\n"
        "3. 取60日滚动标准差：vol_l = std(r, 60)\n"
        "4. 扩张比 = min(vol_s / (vol_l + 1e-12) / 2.0, 1.0)\n"
        "注：除以2.0使典型扩张比落在(0,1)区间，clip至[0,1]\n"
        "经济含义：短期波动率相对长期波动率的比值，衡量波动率是否在剧烈放大。\n"
        "值越接近1表示短期波动相对长期波动在急剧扩张（通常伴随价格异动）\n"
        "符号处理/解读：取值[0,1]，>0.5表示短期波动已显著放大，<0.2表示波动率收缩\n"
        "缺失处理：至少需要前60笔数据计算首个有效值，不足时返回NaN\n"
        "使用场景/局限：用于检测波动率突变（volatility breakout），配合横盘因子\n"
        "使用效果更佳；在长期波动率极低时可能产生异常高值"
    )
    min_data_count = 60

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        ret = df["close"].pct_change(fill_method=None)
        vol_short = ret.rolling(5).std(ddof=0)
        vol_long = ret.rolling(60).std(ddof=0)
        result = (vol_short / (vol_long + 1e-12)) / 2.0
        return _trim_result(result.clip(upper=1.0), count)


__all__ = [
    "ATRNormFactor",
    "DownsideRiskFactor",
    "GarmanKlassVol20Factor",
    "ParkinsonVol20Factor",
    "VaR95_20Factor",
    "VolExpandRatioFactor",
    "Volatility20Factor",
    "Volatility60Factor",
    "Volatility120Factor",
    "Volatility250Factor",
]


@FactorRegistry.register("atr_6_norm", aliases=["ATR_6_NORM", "atr6_norm"])
class ATR6NormFactor(FactorBase):
    name = "atr_6_norm"
    category = "volatility"
    description = "6日 SMA-ATR / Close 标准化（QuantGPT v19）"
    detail = (
        "数据来源：日线行情 high, low, close（qfq 前复权）\n"
        "构造/计算方法：\n"
        "1. TR_i = max(H_i - L_i, |H_i - C_{i-1}|, |L_i - C_{i-1}|)\n"
        "2. ATR_6 = mean(TR[-6:])  （简单移动平均，非 Wilder EWM）\n"
        "3. score = ATR_6 / close[-1]  （越小越稳，用作低波因子）\n"
        "注：与 atr_norm (14日 Wilder EWM) 不同，本实现使用 6 日 SMA，\n"
        "与 QuantGPT v19 原始定义一致。\n"
        "经济含义：短期平均真实波幅相对价格比率，衡量近期日内波动烈度；\n"
        "值越小表示股票越平稳。\n"
        "符号处理/解读：反向排序（越小分越高）；输出为比率值\n"
        "缺失处理：数据不足 7 日返回空 Series\n"
        "使用场景/局限：用于选股的低波动因子，OOS SR=1.41；\n"
        "短期窗口对跳空敏感，极端低价股分母效应\n"
    )
    min_history = 7

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        # `require_columns(df, *required)` 收的是 varargs，不是列表——传列表会让
        # `col.lower()` 作用在 list 上，抛 'list' object has no attribute 'lower'。
        require_columns(df, "high", "low", "close")
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)
        close = df["close"].values.astype(float)
        n = len(close)
        if n < 7:
            return pd.Series(dtype=float)

        # SMA-style True Range (not Wilder EWM)
        tr = np.full(n, np.nan)
        for i in range(1, n):
            tr[i] = max(
                high[i] - low[i],
                abs(high[i] - close[i - 1]),
                abs(low[i] - close[i - 1]),
            )

        result = pd.Series(np.nan, index=df.index, dtype=float)
        for t in range(6, n):
            atr_sma = np.nanmean(tr[t - 5 : t + 1])
            if np.isnan(atr_sma) or atr_sma <= 1e-10 or close[t] <= 0:
                continue
            result.iloc[t] = atr_sma / close[t]

        if count:
            result = _trim_result(result, count)
        return _trim_result(result, count)
