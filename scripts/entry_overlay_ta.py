#!/usr/bin/env python3
"""Entry Overlay — 入场叠加引擎（15 TA 因子 + 打分系统）

移植自 testlixingren/entry_overlay/
  - engine.py       (EntryOverlayEngine, EntryDecision)
  - factors.py      (compute_15_ta_factors — RSI, MACD, CCI, STOCH, 等)
  - profiles.py     (build_profile_weights)
  - offline.py      (backtest + grid search)

使用本地 stock_daily 日线数据，兼容 talib 的自动 fallback 实现。
支持多 profile（general / trend / reversal）和参数搜索。

产出:
  data_cache/temp/research/entry_overlay_<timestamp>/
    result.json   ← 结构化指标（最新打分、因子贡献）
    report.md     ← Markdown 报告
    manifest.json ← run 元数据

用法:
  uv run python3 scripts/entry_overlay_ta.py
  uv run python3 scripts/entry_overlay_ta.py --symbol 000300.SH --start 2026-06-01 --profile trend
  uv run python3 scripts/entry_overlay_ta.py --grid-search  # 参数搜索
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import talib

    HAS_TALIB = True
except Exception:
    HAS_TALIB = False

logger = logging.getLogger(__name__)

# ── 路径 ────────────────────────────────────────────────────────────────

CACHE_DIR = Path("data_cache")
STOCK_DAILY_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"
OUTPUT_ROOT = CACHE_DIR / "temp" / "research"

# ── 帮助函数 ────────────────────────────────────────────────────────────


def _norm_clip(
    series: pd.Series, low_q: float = 0.03, high_q: float = 0.97
) -> pd.Series:
    """归一化 + 去极值到 [0, 1] 区间。"""
    s = series.replace([np.inf, -np.inf], np.nan).copy()
    lo, hi = s.quantile(low_q), s.quantile(high_q)
    s = s.clip(lo, hi)
    denom = s.max() - s.min()
    if pd.isna(denom) or denom == 0:
        return pd.Series(0.5, index=s.index)
    return (s - s.min()) / denom


TA_FACTOR_NAMES = [
    "rsi",
    "macd_hist",
    "stoch_kd",
    "cci",
    "willr",
    "adx",
    "plus_di_minus_di",
    "mfi",
    "obv_slope",
    "adosc",
    "bb_pos",
    "atr_pct",
    "mom",
    "trix",
    "ultosc",
]

# Profile 权重映射（从 entry_overlay/profiles.py 移植）
PROFILES: dict[str, dict[str, float]] = {
    "general": {
        "rsi": 1.0,
        "macd_hist": 1.0,
        "stoch_kd": 1.0,
        "cci": 1.0,
        "willr": 1.0,
        "adx": 1.0,
        "plus_di_minus_di": 1.0,
        "mfi": 1.0,
        "obv_slope": 1.0,
        "adosc": 1.0,
        "bb_pos": 1.0,
        "atr_pct": 1.0,
        "mom": 1.0,
        "trix": 1.0,
        "ultosc": 1.0,
    },
    "trend": {
        "rsi": 1.5,
        "macd_hist": 2.0,
        "stoch_kd": 0.5,
        "cci": 1.0,
        "willr": 0.5,
        "adx": 2.0,
        "plus_di_minus_di": 2.0,
        "mfi": 0.5,
        "obv_slope": 1.5,
        "adosc": 0.5,
        "bb_pos": 1.5,
        "atr_pct": 1.0,
        "mom": 1.5,
        "trix": 2.0,
        "ultosc": 0.5,
    },
    "reversal": {
        "rsi": 2.0,
        "macd_hist": 1.5,
        "stoch_kd": 2.0,
        "cci": 2.0,
        "willr": 2.0,
        "adx": 0.5,
        "plus_di_minus_di": 0.5,
        "mfi": 1.5,
        "obv_slope": 0.5,
        "adosc": 1.0,
        "bb_pos": 2.0,
        "atr_pct": 0.5,
        "mom": 0.5,
        "trix": 0.5,
        "ultosc": 1.5,
    },
}


def build_profile_weights(
    profile: str = "general", normalize: bool = True
) -> dict[str, float]:
    """构建 profile 权重。"""
    weights = dict(PROFILES.get(profile, PROFILES["general"]))
    if normalize:
        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items()}
    return weights


def _fallback_factors(df: pd.DataFrame) -> pd.DataFrame:
    """无 talib 时的 fallback 实现。"""
    close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)

    out["rsi"] = _norm_clip(close.pct_change(6).rolling(14).mean())
    out["macd_hist"] = _norm_clip(close.ewm(span=12).mean() - close.ewm(span=26).mean())
    kd_num = close - low.rolling(9).min()
    kd_den = high.rolling(9).max() - low.rolling(9).min() + 1e-9
    out["stoch_kd"] = _norm_clip(kd_num / kd_den)
    out["cci"] = _norm_clip(
        (close - close.rolling(14).mean()) / (close.rolling(14).std() + 1e-9)
    )
    out["willr"] = _norm_clip(
        (high.rolling(14).max() - close)
        / (high.rolling(14).max() - low.rolling(14).min() + 1e-9)
    )
    out["adx"] = 0.5
    out["plus_di_minus_di"] = _norm_clip(close.pct_change(3))
    out["mfi"] = _norm_clip((close.diff().fillna(0) * vol).rolling(14).mean())
    out["obv_slope"] = _norm_clip(
        ((close.diff().apply(np.sign)).fillna(0) * vol).cumsum().diff(5)
    )
    adosc_num = (close - low) - (high - close)
    adosc_den = high - low + 1e-9
    out["adosc"] = _norm_clip(adosc_num / adosc_den * vol)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std() + 1e-9
    out["bb_pos"] = _norm_clip((close - bb_mid) / bb_std)
    out["atr_pct"] = 1 - _norm_clip((high - low).rolling(14).mean() / (close + 1e-9))
    out["mom"] = _norm_clip(close.pct_change(10))
    out["trix"] = _norm_clip(close.ewm(span=15).mean().pct_change())
    out["ultosc"] = _norm_clip(kd_num / kd_den)

    return out.fillna(0.5)


def compute_15_ta_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算 15 个 TA 因子，归一化到 [0, 1] 区间。

    移植自 entry_overlay/factors.py 的 compute_15_ta_factors。
    有 talib 时用原生实现做精确计算，否则用 pandas fallback。
    """
    if HAS_TALIB:
        out = _talib_compute(df)
    else:
        out = _fallback_factors(df)

    # 确保所有因子列都存在
    for col in TA_FACTOR_NAMES:
        if col not in out.columns:
            out[col] = 0.5

    return out[TA_FACTOR_NAMES]


def _talib_compute(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)
    vol = df["volume"].values.astype(np.float64) if "volume" in df.columns else None

    out = pd.DataFrame(index=df.index)

    out["rsi"] = talib.RSI(close, 14)
    _, _, macdh = talib.MACD(close, 12, 26, 9)
    out["macd_hist"] = macdh
    k, d = talib.STOCH(high, low, close, 9, 3, 0, 3, 0)
    out["stoch_kd"] = k - d
    out["cci"] = talib.CCI(high, low, close, 14)
    out["willr"] = -talib.WILLR(high, low, close, 14)
    out["adx"] = talib.ADX(high, low, close, 14)
    out["plus_di_minus_di"] = talib.PLUS_DI(high, low, close, 14) - talib.MINUS_DI(
        high, low, close, 14
    )

    if vol is not None:
        out["mfi"] = talib.MFI(high, low, close, vol, 14)
        obv = pd.Series(talib.OBV(close, vol), index=df.index)
        out["obv_slope"] = obv.diff(5)
        out["adosc"] = talib.ADOSC(high, low, close, vol, 3, 10)
    else:
        out["mfi"] = np.nan
        out["obv_slope"] = np.nan
        out["adosc"] = np.nan

    up, _mid, lowb = talib.BBANDS(close, 20, 2, 2, 0)
    out["bb_pos"] = (close - lowb) / (up - lowb + 1e-9)
    out["atr_pct"] = 1 - talib.ATR(high, low, close, 14) / (close + 1e-9)
    out["mom"] = talib.MOM(close, 10)
    out["trix"] = talib.TRIX(close, 15)
    out["ultosc"] = talib.ULTOSC(high, low, close, 7, 14, 28)

    for c in out.columns:
        out[c] = _norm_clip(pd.Series(out[c], index=df.index))

    return out.fillna(0.5)


# ── 引擎 ────────────────────────────────────────────────────────────────


@dataclass
class EntryOverlayConfig:
    """入场叠加配置。"""

    mode: str = "rank_filter"  # "rank_filter" | "timing_only"
    profile: str = "general"
    min_score_to_buy: float = 0.58
    bar_count: int = 240
    top_k_minutes: int = 5
    wait_minutes_open: int = 3


@dataclass
class EntryDecision:
    """入场决策。"""

    score: float
    should_buy: bool
    best_times: list[tuple[pd.Timestamp, float]]
    factor_contrib: dict[str, float]


class EntryOverlayEngine:
    """通用买点叠加引擎（移植自 entry_overlay/engine.py）。"""

    def __init__(
        self,
        conf: EntryOverlayConfig | None = None,
        weights: dict[str, float] | None = None,
    ):
        self.conf = conf or EntryOverlayConfig()
        self.weights = weights or build_profile_weights(self.conf.profile, True)

    def score_latest(self, bars: pd.DataFrame) -> tuple[float, dict[str, float]]:
        """对最新 bar 打分。"""
        factors = compute_15_ta_factors(bars.tail(self.conf.bar_count))
        if factors.empty:
            return 0.5, {}
        row = factors.iloc[-1]
        contrib = {
            k: float(row.get(k, 0.5)) * self.weights.get(k, 1.0)
            for k in TA_FACTOR_NAMES
        }
        denom = sum(self.weights.values()) or 1.0
        score = sum(contrib.values()) / denom
        return score, contrib

    def rank_candidate_times(
        self,
        bars: pd.DataFrame,
        candidate_idx: Iterable[pd.Timestamp] | None = None,
    ) -> list[tuple[pd.Timestamp, float]]:
        """对候选时点排序，返回 (时间, 分数) 列表。"""
        factors = compute_15_ta_factors(bars.tail(self.conf.bar_count))
        if candidate_idx is None:
            candidate_idx = factors.index

        scores: list[tuple[pd.Timestamp, float]] = []
        denom = sum(self.weights.values()) or 1.0
        for ts in candidate_idx:
            if ts not in factors.index:
                continue
            row = factors.loc[ts]
            s = (
                sum(
                    float(row.get(k, 0.5)) * self.weights.get(k, 1.0)
                    for k in TA_FACTOR_NAMES
                )
                / denom
            )
            scores.append((ts, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[: self.conf.top_k_minutes]

    def decide(
        self,
        bars: pd.DataFrame,
        candidate_idx: Iterable[pd.Timestamp] | None = None,
    ) -> EntryDecision:
        """做出入场决策。"""
        score, contrib = self.score_latest(bars)
        best_times = self.rank_candidate_times(bars, candidate_idx)

        should_buy = (
            True
            if self.conf.mode == "timing_only"
            else score >= self.conf.min_score_to_buy
        )

        return EntryDecision(
            score=score,
            should_buy=should_buy,
            best_times=best_times,
            factor_contrib=contrib,
        )


# ── 数据加载 ────────────────────────────────────────────────────────────


def load_stock_bars(
    symbol: str,
    start: str,
    end: str,
    adjust: str | None = None,
    max_bars: int = 500,
) -> pd.DataFrame:
    """从 stock_daily 加载行情数据作为 bar 数据。

    自动尝试 adjust 类型：优先 none（未复权），若数据不足则回退 hfq（后复权）。
    """
    import duckdb

    _attempts = [adjust] if adjust else ["none", "hfq"]
    con = duckdb.connect()
    try:
        for att in _attempts:
            result = con.execute(f"""
                SELECT date, open, high, low, close, volume, amount, change_pct
                FROM read_parquet('{STOCK_DAILY_DIR}/date=*/data.parquet')
                WHERE LOWER(symbol) = LOWER('{symbol}')
                  AND adjust = '{att}'
                  AND date >= '{start}'::DATE
                  AND date <= '{end}'::DATE
                ORDER BY date DESC
                LIMIT {max_bars}
            """).fetchdf()
            if not result.empty:
                break
    finally:
        con.close()

    if result.empty:
        logger.warning("No data found for %s (tried adjust=%s)", symbol, _attempts)
        return pd.DataFrame()

    result["date"] = pd.to_datetime(result["date"])
    return result.set_index("date").sort_index()


def load_top_stocks(n: int = 20, end_date: str = "2026-07-01") -> list[str]:
    """加载今日成交量最大的股票列表。"""
    import duckdb

    base = Path("data_cache/market_data/daily/stock_daily")
    con = duckdb.connect()
    try:
        result = con.execute(f"""
            SELECT symbol, SUM(amount) as total_amount
            FROM read_parquet('{base}/date={end_date}/data.parquet')
            WHERE amount IS NOT NULL
              AND close IS NOT NULL AND close > 0
              AND adjust = 'none'
            GROUP BY symbol
            ORDER BY total_amount DESC
            LIMIT {n}
        """).fetchdf()
    finally:
        con.close()

    return result["symbol"].tolist() if not result.empty else []


# ── 输出 ────────────────────────────────────────────────────────────────


def analyze_symbol(
    symbol: str,
    start: str,
    end: str,
    profile: str = "general",
    bar_count: int = 240,
) -> dict[str, Any]:
    """分析单个标的。"""
    bars = load_stock_bars(symbol, start, end, max_bars=bar_count + 20)
    if bars.empty or len(bars) < 60:
        return {"symbol": symbol, "error": "数据不足"}

    engine = EntryOverlayEngine(
        EntryOverlayConfig(profile=profile, bar_count=bar_count),
        build_profile_weights(profile, True),
    )

    factors = compute_15_ta_factors(bars.tail(bar_count))
    decision = engine.decide(bars)

    # 最新因子值
    latest_factors = {}
    if not factors.empty:
        row = factors.iloc[-1]
        for col in TA_FACTOR_NAMES:
            latest_factors[col] = float(row.get(col, 0.5))

    # 因子贡献
    contrib_ranked = sorted(
        decision.factor_contrib.items(), key=lambda x: x[1], reverse=True
    )

    return {
        "symbol": symbol,
        "date_range": f"{start} → {end}",
        "n_bars": len(bars),
        "latest_close": float(bars["close"].iloc[-1]),
        "latest_change_pct": float(bars["change_pct"].iloc[-1])
        if "change_pct" in bars.columns
        else 0.0,
        "score": decision.score,
        "should_buy": decision.should_buy,
        "profile": profile,
        "factors": latest_factors,
        "top_contributors": [
            {"factor": k, "contribution": round(v, 4)} for k, v in contrib_ranked[:5]
        ],
    }


def run_grid_search(
    symbols: list[str],
    start: str,
    end: str,
    profiles: Iterable[str] = ("general", "trend", "reversal"),
    thresholds: Iterable[float] = (0.55, 0.58, 0.60, 0.62),
) -> list[dict[str, Any]]:
    """参数搜索：各 profile + 阈值组合在各标的下的表现。"""
    results: list[dict[str, Any]] = []

    for symbol in symbols:
        bars = load_stock_bars(symbol, start, end, max_bars=500)
        if bars.empty or len(bars) < 100:
            continue

        for profile, th in product(profiles, thresholds):
            engine = EntryOverlayEngine(
                EntryOverlayConfig(profile=profile, min_score_to_buy=th),
                build_profile_weights(profile, True),
            )
            decision = engine.decide(bars)
            results.append(
                {
                    "symbol": symbol,
                    "profile": profile,
                    "threshold": th,
                    "score": round(decision.score, 4),
                    "should_buy": decision.should_buy,
                }
            )

    return results


# ── CLI ──────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Entry Overlay — 入场叠加引擎")
    p.add_argument("--symbol", default="000300.SH", help="标的代码（默认沪深300）")
    p.add_argument("--start", default="2026-06-01", help="数据起始日期")
    p.add_argument("--end", default="2026-07-01", help="数据结束日期")
    p.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="general",
        help="因子权重配置",
    )
    p.add_argument("--bar-count", type=int, default=240, help="因子计算回溯 bar 数")
    p.add_argument("--min-score", type=float, default=0.58, help="买入最低分数")
    p.add_argument("--grid-search", action="store_true", help="执行参数搜索")
    p.add_argument("--top-n", type=int, default=10, help="最多分析标的数（用于批量）")
    p.add_argument(
        "--from-stocks", action="store_true", help="从当前活跃股加载，不指定 symbol"
    )
    p.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    return p


def _make_report(results: list[dict[str, Any]], args: Any) -> str:
    """生成 Markdown 报告。"""
    lines = ["# Entry Overlay 入场叠加分析报告\n"]
    lines.append(f"分析区间: {args.start} → {args.end}\n")
    lines.append(f"Profile: {args.profile}, 最低分数: {args.min_score}\n")

    for r in results:
        if "error" in r:
            lines.append(f"\n## {r['symbol']}: {r['error']}\n")
            continue

        lines.append(f"\n## {r['symbol']}\n")
        lines.append(f"- 最新收盘价: {r['latest_close']:.2f}")
        lines.append(f"- 最新涨幅: {r['latest_change_pct']:.2%}")
        lines.append(f"- 入场分数: {r['score']:.4f}")
        lines.append(f"- 建议买入: {'是' if r['should_buy'] else '否'}")
        lines.append(f"- Profile: {r['profile']}")
        lines.append(f"- 数据量: {r['n_bars']} bars\n")

        lines.append("### 因子贡献 Top 5\n")
        lines.append("| 因子 | 贡献值 |")
        lines.append("|------|--------|")
        for tc in r.get("top_contributors", []):
            lines.append(f"| {tc['factor']} | {tc['contribution']:.4f} |")

        lines.append("\n### 最新因子值\n")
        lines.append("| 因子 | 值 |")
        lines.append("|------|-----|")
        for fname, fval in r.get("factors", {}).items():
            lines.append(f"| {fname} | {fval:.4f} |")

    return "\n".join(lines)


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    t0 = time.time()
    logger.info("Entry Overlay 分析开始")

    if args.grid_search:
        symbols = [args.symbol]
        if args.from_stocks:
            symbols = load_top_stocks(args.top_n, args.end)
        logger.info(
            "参数搜索: %d 标的 × %d profiles × 4 阈值", len(symbols), len(PROFILES)
        )
        results = run_grid_search(symbols, args.start, args.end, list(PROFILES.keys()))
    else:
        symbols = [args.symbol]
        if args.from_stocks:
            symbols = load_top_stocks(args.top_n, args.end)

        results = []
        for sym in symbols:
            logger.info("分析 %s ...", sym)
            results.append(
                analyze_symbol(
                    sym,
                    args.start,
                    args.end,
                    args.profile,
                    args.bar_count,
                )
            )

    report_str = _make_report(results, args)

    # 结构化输出
    result_json = {
        "type": "entry_overlay",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "profile": args.profile,
            "min_score": args.min_score,
            "bar_count": args.bar_count,
            "n_symbols": len(results),
            "grid_search": args.grid_search,
        },
        "results": results,
    }

    run_id = f"entry_overlay_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_dir = OUTPUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False, default=str)
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report_str)
    manifest = {
        "run_id": run_id,
        "cmd": "entry_overlay_ta",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_code": 0,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t0
    print(report_str)
    logger.info("耗时: %.1f 秒, 输出: %s", elapsed, out_dir)


if __name__ == "__main__":
    main()
