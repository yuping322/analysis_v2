"""
CrowdingMetrics — 拥挤度五维度指标计算

五个维度:
1. 权重集中度 (HHI + CR_n)
2. 风格暴露集中度 (max style exposure)
3. 相关性膨胀 (R_avg / R_inflate)
4. 波动率膨胀 (VE)
5. 流动性拥挤 (持仓重叠度)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CrowdingMetrics:
    hhi: float
    cr3: float
    cr5: float
    max_style_exposure: float
    style_exposures: dict[str, float]
    r_avg: float
    r_inflate: float
    r_max: float
    ve: float
    overlap_ratio: float
    smallcap_adjusted_overlap: float | None = None

    def weight_concentration_score(self, config: object) -> float:
        cfg = config
        score = 0.0
        if self.hhi > cfg.hhi_yellow:
            score = 100.0
        elif self.hhi > cfg.hhi_green:
            score = (
                (self.hhi - cfg.hhi_green) / (cfg.hhi_yellow - cfg.hhi_green) * 100.0
            )
        return min(score, 100.0)

    def style_exposure_score(self, cfg: object) -> float:
        if self.max_style_exposure >= cfg.style_exposure_yellow:
            return 100.0
        if self.max_style_exposure <= cfg.style_exposure_green:
            return 0.0
        return (
            (self.max_style_exposure - cfg.style_exposure_green)
            / (cfg.style_exposure_yellow - cfg.style_exposure_green)
            * 100.0
        )

    def correlation_score(self, cfg: object) -> float:
        if self.r_inflate >= cfg.r_inflate_yellow or self.r_avg >= cfg.r_avg_yellow:
            return 100.0
        if self.r_inflate <= cfg.r_inflate_green and self.r_avg <= cfg.r_avg_green:
            return 0.0
        inflate_part = (
            max(
                0.0,
                (self.r_inflate - cfg.r_inflate_green)
                / (cfg.r_inflate_yellow - cfg.r_inflate_green),
            )
            * 0.5
        )
        avg_part = (
            max(
                0.0,
                (self.r_avg - cfg.r_avg_green) / (cfg.r_avg_yellow - cfg.r_avg_green),
            )
            * 0.5
        )
        return (inflate_part + avg_part) * 100.0

    def volatility_score(self, cfg: object) -> float:
        if self.ve >= cfg.ve_yellow:
            return 100.0
        if self.ve <= cfg.ve_green:
            return 0.0
        return (self.ve - cfg.ve_green) / (cfg.ve_yellow - cfg.ve_green) * 100.0

    def liquidity_score(self, cfg: object) -> float:
        threshold = (
            cfg.smallcap_liquidity_yellow
            if self.smallcap_adjusted_overlap is not None
            else cfg.liquidity_yellow
        )
        green = (
            cfg.smallcap_liquidity_green
            if self.smallcap_adjusted_overlap is not None
            else cfg.liquidity_green
        )
        val = (
            self.smallcap_adjusted_overlap
            if self.smallcap_adjusted_overlap is not None
            else self.overlap_ratio
        )
        if val >= threshold:
            return 100.0
        if val <= green:
            return 0.0
        return (val - green) / (threshold - green) * 100.0


def compute_weight_concentration(
    weights: dict[str, float],
) -> tuple[float, float, float]:
    names = list(weights.keys())
    w = np.array([weights[n] for n in names])
    w = w / w.sum()
    hhi = float(np.sum(w**2))
    idx = np.argsort(-w)
    cr3 = float(w[idx[:3]].sum())
    cr5 = float(w[idx[:5]].sum())
    return hhi, cr3, cr5


def compute_style_exposure_concentration(
    strategy_returns: dict[str, pd.Series],
    market_returns: pd.Series | None = None,
    style_factors: dict[str, pd.Series] | None = None,
    window: int = 60,
) -> tuple[float, dict[str, float]]:
    if style_factors is not None:
        total_exposure: dict[str, float] = {}
        for style_name, factor_ret in style_factors.items():
            exposures = []
            for _s_name, s_ret in strategy_returns.items():
                common = s_ret.dropna().index.intersection(factor_ret.dropna().index)
                if len(common) < window:
                    continue
                beta = np.cov(
                    s_ret.loc[common].values[-window:],
                    factor_ret.loc[common].values[-window:],
                )[0, 1] / (np.var(factor_ret.loc[common].values[-window:]) + 1e-10)
                exposures.append(abs(beta))
            total_exposure[style_name] = float(np.mean(exposures)) if exposures else 0.0

        max_exposure = max(total_exposure.values()) if total_exposure else 0.0
        return max_exposure, total_exposure

    if market_returns is not None:
        betas: list[float] = []
        for _s_name, s_ret in strategy_returns.items():
            common = s_ret.dropna().index.intersection(market_returns.dropna().index)
            if len(common) < window:
                continue
            beta = np.cov(
                s_ret.loc[common].values[-window:],
                market_returns.loc[common].values[-window:],
            )[0, 1] / (np.var(market_returns.loc[common].values[-window:]) + 1e-10)
            betas.append(abs(beta))
        avg_beta = float(np.mean(betas)) if betas else 0.0
        return avg_beta, {"market_beta": avg_beta}

    r_avg = compute_correlation_inflation(strategy_returns, window=window)[0]
    return r_avg, {"avg_pairwise_corr": r_avg}


def compute_correlation_inflation(
    strategy_returns: dict[str, pd.Series],
    window: int = 60,
    baseline_window: int = 252,
) -> tuple[float, float, float]:
    names = list(strategy_returns.keys())
    if len(names) < 2:
        return 0.0, 1.0, 0.0

    returns_df = pd.DataFrame(strategy_returns)
    recent = returns_df.iloc[-window:]
    baseline = (
        returns_df.iloc[-baseline_window:]
        if len(returns_df) >= baseline_window
        else returns_df
    )

    recent_corr = recent.corr().values
    baseline_corr = baseline.corr().values

    triu_idx = np.triu_indices(len(names), k=1)
    recent_vals = recent_corr[triu_idx]
    baseline_vals = baseline_corr[triu_idx]

    recent_vals = recent_vals[np.isfinite(recent_vals)]
    baseline_vals = baseline_vals[np.isfinite(baseline_vals)]

    r_avg = float(np.mean(np.abs(recent_vals))) if len(recent_vals) > 0 else 0.0
    r_max = float(np.max(np.abs(recent_vals))) if len(recent_vals) > 0 else 0.0
    baseline_avg = (
        float(np.mean(np.abs(baseline_vals))) if len(baseline_vals) > 0 else 0.0
    )
    r_inflate = r_avg / max(baseline_avg, 1e-10)

    return r_avg, r_inflate, r_max


def compute_volatility_expansion(
    strategy_returns: dict[str, pd.Series],
    weights: dict[str, float] | None = None,
    window: int = 60,
) -> float:
    names = list(strategy_returns.keys())
    returns_df = pd.DataFrame(strategy_returns).iloc[-window:]

    if weights is not None:
        w = np.array([weights.get(n, 0.0) for n in names])
        w = w / w.sum()
    else:
        w = np.ones(len(names)) / len(names)

    cov = returns_df.cov().values * 252
    port_vol = float(np.sqrt(w @ cov @ w)) if np.all(np.isfinite(cov)) else 0.0

    ind_vols = np.array([returns_df[c].std() * np.sqrt(252) for c in names])
    ind_vols = ind_vols[np.isfinite(ind_vols)]
    weighted_vol = float(w[: len(ind_vols)] @ ind_vols) if len(ind_vols) > 0 else 0.0

    if weighted_vol < 1e-10:
        return 1.0
    return port_vol / weighted_vol


def compute_liquidity_crowding(
    holdings_overlap: pd.DataFrame | None = None,
    strategy_holdings: dict[str, pd.Series] | None = None,
    smallcap_threshold: float | None = None,
) -> tuple[float, float | None]:
    if holdings_overlap is not None:
        overlaps = holdings_overlap.mean(axis=1)
        top_20 = overlaps.nlargest(max(1, int(len(overlaps) * 0.2)))
        avg_overlap = float(top_20.mean()) if len(top_20) > 0 else 0.0
        raw = float(overlaps.mean()) if len(overlaps) > 0 else 0.0
    elif strategy_holdings is not None:
        names = list(strategy_holdings.keys())
        dfs = []
        for n in names:
            s = strategy_holdings[n]
            dfs.append(s.to_frame(n))
        holdings_df = pd.concat(dfs, axis=1).fillna(0)
        holdings_binary = (holdings_df > 0).astype(float)
        overlap_matrix = holdings_binary.T @ holdings_binary
        np.fill_diagonal(overlap_matrix.values, 0)
        n = len(names)
        totals = overlap_matrix.sum(axis=1) / max(n - 1, 1)
        raw = float(totals.mean())
        top_vals = np.sort(totals.values)[-max(1, int(n * 0.2)) :]
        avg_overlap = float(top_vals.mean()) if len(top_vals) > 0 else 0.0
    else:
        return 0.0, None

    adjusted = (
        min(avg_overlap * (1.0 + smallcap_threshold), 1.0)
        if smallcap_threshold
        else None
    )
    return avg_overlap, adjusted


def compute_all_metrics(
    strategy_weights: dict[str, float],
    strategy_returns: dict[str, pd.Series],
    market_returns: pd.Series | None = None,
    style_factors: dict[str, pd.Series] | None = None,
    holdings_overlap: pd.DataFrame | None = None,
    strategy_holdings: dict[str, pd.Series] | None = None,
    is_smallcap_focused: bool = False,
    window: int = 60,
    baseline_window: int = 252,
) -> CrowdingMetrics:
    hhi, cr3, cr5 = compute_weight_concentration(strategy_weights)
    max_style, style_exposures = compute_style_exposure_concentration(
        strategy_returns, market_returns, style_factors, window
    )
    r_avg, r_inflate, r_max = compute_correlation_inflation(
        strategy_returns, window, baseline_window
    )
    ve = compute_volatility_expansion(strategy_returns, strategy_weights, window)
    overlap, adjusted = compute_liquidity_crowding(
        holdings_overlap,
        strategy_holdings,
        smallcap_threshold=0.1 if is_smallcap_focused else None,
    )

    return CrowdingMetrics(
        hhi=hhi,
        cr3=cr3,
        cr5=cr5,
        max_style_exposure=max_style,
        style_exposures=style_exposures,
        r_avg=r_avg,
        r_inflate=r_inflate,
        r_max=r_max,
        ve=ve,
        overlap_ratio=overlap,
        smallcap_adjusted_overlap=adjusted,
    )
