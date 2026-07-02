"""ETF 因子分析 — 用 etf_hist OHLCV 数据计算技术/动量/波动率因子并评估 IC

用法:
    uv run python scripts/debug/fund_factor_analysis.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("data_cache/market_data/daily/etf_hist")


def load_panels() -> dict[str, pd.DataFrame]:
    """读取 etf_hist parquet，构建 date×symbol 面板"""
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    panels = {}
    for col in ("open", "high", "low", "close", "volume", "amount"):
        panels[col] = raw.pivot_table(
            index="date", columns="etf_code", values=col, aggfunc="first"
        ).sort_index()
    return panels


def compute_technical_factors(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """技术因子"""
    c = p["close"]
    factors = {}

    # MA 偏离度: (close / MA - 1)
    for n in (5, 10, 20):
        factors[f"ma_{n}_pct"] = c / c.rolling(n).mean() - 1
    # 价格位置: (close - low_n) / (high_n - low_n)
    for n in (10, 20):
        hh = p["high"].rolling(n).max()
        ll = p["low"].rolling(n).min()
        factors[f"price_pos_{n}"] = (c - ll) / (hh - ll + 1e-10)
    # RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    factors["rsi_14"] = 100 - 100 / (1 + rs)
    # MACD
    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9).mean()
    factors["macd"] = macd
    factors["macd_signal"] = signal
    factors["macd_hist"] = macd - signal
    # Bollinger %B
    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    factors["boll_pct_b"] = (c - ma20) / (2 * std20 + 1e-10)
    # ATR ratio
    tr = pd.concat(
        [
            p["high"] - p["low"],
            (p["high"] - c.shift()).abs(),
            (p["low"] - c.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    factors["atr_ratio"] = atr14 / (c + 1e-10)

    return factors


def compute_momentum_factors(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """动量因子"""
    c = p["close"]
    factors = {}
    for n in (1, 5, 10, 20):
        factors[f"ret_{n}d"] = c.pct_change(n)
    # CCI
    tp = (p["high"] + p["low"] + c) / 3
    ma20 = tp.rolling(20).mean()
    md = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    factors["cci_20"] = (tp - ma20) / (0.015 * md + 1e-10)
    return factors


def compute_volatility_factors(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """波动率因子"""
    ret = p["close"].pct_change()
    factors = {}
    for n in (5, 10, 20):
        factors[f"volatility_{n}d"] = ret.rolling(n).std()
        # 下行波动率
        down = ret.where(ret < 0, 0)
        factors[f"down_vol_{n}d"] = down.rolling(n).std()
    # Parkinson 波动率
    hl = np.log(p["high"] / p["low"]) ** 2
    factors["parkinson_vol_20"] = np.sqrt(hl.rolling(20).mean() / (4 * np.log(2)))
    return factors


def compute_volume_factors(p: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """成交量因子"""
    v = p["volume"]
    factors = {}
    # 成交量比率
    factors["vol_ratio_5_20"] = v.rolling(5).mean() / (v.rolling(20).mean() + 1e-10)
    # 成交额比率
    a = p["amount"]
    factors["amt_ratio_5_20"] = a.rolling(5).mean() / (a.rolling(20).mean() + 1e-10)
    # Amihud 非流动性指标
    ret = p["close"].pct_change().abs()
    amt = p["amount"] + 1e-10
    factors["amihud_illq_20"] = (ret / amt).rolling(20).mean()
    return factors


def evaluate_factors(
    factors: dict[str, pd.DataFrame], close: pd.DataFrame
) -> pd.DataFrame:
    """用评估框架跑所有因子，返回排名结果"""
    sys.path.insert(0, ".")

    from analysis_v2.evaluation.statistics.enhanced_metrics import compute_enhanced_metrics
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator, FactorSpec, UnifiedConfig

    # 1. 快速扫描所有因子
    logger.info("Running enhanced metrics scan on %d factors...", len(factors))
    scan_df = compute_enhanced_metrics(
        factor_panels=factors,
        close_panel=close,
        min_dates=10,
        min_stocks=30,
        quantiles=5,
    )
    logger.info(
        "Scan done: %d factors evaluated\n%s",
        len(scan_df),
        scan_df[["factor", "ic_mean", "ic_ir", "ann_spread", "total_score", "grade"]].to_string(),
    )

    # 2. 深评前 N 个因子
    top_n = min(10, len(scan_df))
    top_names = scan_df.head(top_n)["factor"].tolist()
    logger.info("Deep evaluating top %d factors: %s", top_n, top_names)

    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(do_backtest=False, export_json=False, export_html=False)
    )
    deep_results = {}
    for name in top_names:
        try:
            cert = evaluator.evaluate(
                FactorSpec(name=name, panel=factors[name]),
                close_data=close,
            )
            deep_results[name] = cert
        except Exception as exc:
            logger.warning('Factor "%s" evaluation failed: %s', name, exc)
            deep_results[name] = None

    rows = []
    for name, er in deep_results.items():
        qg = er.quality_gate
        if qg and qg.ic_analysis:
            rows.append(
                {
                    "factor": name,
                    "ic_mean": qg.ic_analysis.ic_mean,
                    "ic_ir": qg.ic_analysis.ic_ir,
                    "ic_std": qg.ic_analysis.ic_std,
                    "ann_spread": (
                        qg.group_analysis.annualized_spread
                        if qg.group_analysis
                        else None
                    ),
                    "monotonicity": (
                        qg.group_analysis.monotonicity if qg.group_analysis else None
                    ),
                    "grade": er.score_result.grade if er.score_result else None,
                    "total_score": er.score_result.total_score if er.score_result else None,
                }
            )
    deep_df = pd.DataFrame(rows).sort_values("total_score", ascending=False)
    logger.info("Deep evaluation results:\n%s", deep_df.to_string())
    return scan_df


def main():
    logger.info("Loading data...")
    panels = load_panels()
    close = panels["close"]
    logger.info("Close panel: %s (dates x symbols)", close.shape)

    all_factors = {}
    logger.info("Computing technical factors...")
    all_factors.update(compute_technical_factors(panels))
    logger.info("Computing momentum factors...")
    all_factors.update(compute_momentum_factors(panels))
    logger.info("Computing volatility factors...")
    all_factors.update(compute_volatility_factors(panels))
    logger.info("Computing volume factors...")
    all_factors.update(compute_volume_factors(panels))

    # 丢弃全是 NaN 的因子或列不足的因子
    valid = {}
    for name, panel in all_factors.items():
        panel = panel.replace([np.inf, -np.inf], np.nan)
        n_cols = panel.notna().sum().sum()
        if n_cols > len(panel) * 5:  # 至少 5 只 ETF 有数据
            valid[name] = panel
    logger.info("Valid factors: %d / %d", len(valid), len(all_factors))

    # 评估
    evaluate_factors(valid, close)
    logger.info("Done.")


if __name__ == "__main__":
    main()
