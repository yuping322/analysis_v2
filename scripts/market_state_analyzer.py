#!/usr/bin/env python3
"""市场状态分析器 — Market Regime Detection

移植自 testlixingren/research/low_freq_highwinrate_next_round_v1/src/
  - task02_dynamic_router_v1.py  (状态路由)
  - task03_rsrs_filter.py        (RSRS 过滤)
  - common.py                    (Thresholds dataclass)
  + regime_router_v2.py         (扩展状态机 V2)
  + etf_timing_v2_signals.py    (ETF 择时信号)

使用本地 parquet 数据，通过 duckdb 实现快速计算。

产出:
  data_cache/temp/research/market_state_<timestamp>/
    result.json   ← 结构化指标（最新状态、历史统计）
    report.md     ← Markdown 报告（含图表用表格）
    manifest.json ← run 元数据

用法:
  uv run python3 scripts/market_state_analyzer.py
  uv run python3 scripts/market_state_analyzer.py --start 2020-01-01 --end 2026-07-01
  uv run python3 scripts/market_state_analyzer.py --rsrs-window 18 --breadth-lookback 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as st

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)

# ── 路径常量 ────────────────────────────────────────────────────────────
CACHE_DIR = Path("data_cache")
STOCK_DAILY_DIR = CACHE_DIR / "market_data" / "daily" / "stock_daily"
INDEX_DAILY_DIR = CACHE_DIR / "market_data" / "daily" / "index_daily"
FACTORS_DIR = CACHE_DIR / "factors"
OUTPUT_ROOT = CACHE_DIR / "temp" / "research"

CSI300_CODE = "000300.SH"


@dataclass
class Thresholds:
    """动态路由阈值（从 testlixingren/common.py 移植，已冻结）。"""

    breadth_empty: float = 0.15
    breadth_defensive: float = 0.25
    breadth_cautious: float = 0.35
    sentiment_min: float = 0.2
    rsrs_min: float = 0.0
    breadth_overshoot: float = 0.70


@dataclass
class RouteDecision:
    """路由决策输出。"""

    state: str
    target_holdings: int
    equity_weight: float
    bond_weight: float
    cash_weight: float
    description: str = ""


# ── 状态路由 V1（从 task02_dynamic_router_v1.py 移植） ────────────────


def decide_route_v1(breadth: float, threshold: Thresholds) -> RouteDecision:
    """动态路由 V1：广度 → 仓位映射。"""
    if breadth < threshold.breadth_empty:
        return RouteDecision("EMPTY", 0, 0.0, 0.6, 0.4, "空仓: 市场宽度过低，全面防守")
    if breadth < threshold.breadth_defensive:
        return RouteDecision("DEFENSIVE", 10, 0.4, 0.4, 0.2, "防守: 宽度低迷，控制仓位")
    return RouteDecision("RISK_ON", 15, 0.8, 0.1, 0.1, "进攻: 宽度健康，积极做多")


# ── 状态路由 V2（扩展版，从 regime_router_v2.py 移植） ──────────────


def decide_route_v2(
    breadth: float,
    rsrs_z: float,
    sent_signal: float,
    valuation_signal: str,
    trend_off: bool,
    threshold: Thresholds,
) -> RouteDecision:
    """动态路由 V2：广度 + RSRS + 估值 → 分级仓位。"""
    if valuation_signal == "高估" or breadth > threshold.breadth_overshoot:
        return RouteDecision(
            "高估防守", 8, 0.15, 0.40, 0.45, "估值偏高或宽度过热，降仓防守"
        )
    if breadth < threshold.breadth_empty:
        return RouteDecision("EMPTY", 0, 0.0, 0.6, 0.4, "市场过冷，空仓等待")
    if breadth >= 0.5 and rsrs_z >= 0.7 and sent_signal >= 0.3:
        return RouteDecision("趋势进攻", 20, 0.85, 0.10, 0.05, "趋势强劲，高仓位进攻")
    if breadth >= threshold.breadth_defensive and rsrs_z >= threshold.rsrs_min:
        return RouteDecision("RISK_ON", 18, 0.75, 0.15, 0.10, "市场正常，进攻仓位")
    if breadth >= threshold.breadth_cautious and not trend_off:
        return RouteDecision("CAUTIOUS", 12, 0.60, 0.25, 0.15, "谨慎: 存在负向过滤条件")
    return RouteDecision("DEFENSIVE", 10, 0.40, 0.40, 0.20, "防守状态")


# ── 数据加载 ──────────────────────────────────────────────────────────


def load_breadth(
    start: str,
    end: str,
    ma_lookback: int = 20,
    min_stocks: int = 100,
) -> pd.DataFrame:
    """通过 duckdb 滚动计算全 A 市场宽度（close > MA20 占比）。

    返回 date×{breadth, total_stocks} 的 DataFrame。
    """
    import duckdb

    con = duckdb.connect()
    try:
        result = con.execute(f"""
            WITH stock_prices AS (
                SELECT date, symbol, close
                FROM read_parquet('{STOCK_DAILY_DIR}/date=*/data.parquet')
                WHERE close IS NOT NULL AND close > 0
                  AND adjust = 'none'
                  AND TRY_CAST(date AS DATE) >= '{start}'::DATE - INTERVAL '{ma_lookback + 5} days'
                  AND TRY_CAST(date AS DATE) <= '{end}'::DATE
            ),
            with_ma AS (
                SELECT 
                    date, symbol, close,
                    AVG(close) OVER (
                        PARTITION BY symbol ORDER BY date
                        ROWS BETWEEN {ma_lookback - 1} PRECEDING AND CURRENT ROW
                    ) as ma
                FROM stock_prices
            ),
            breadth AS (
                SELECT 
                    date,
                    COUNT(*) as total_stocks,
                    SUM(CASE WHEN close > ma THEN 1 ELSE 0 END)::DOUBLE /
                        NULLIF(COUNT(*), 0) as breadth
                FROM with_ma
                WHERE ma IS NOT NULL
                GROUP BY date
                HAVING COUNT(*) >= {min_stocks}
                ORDER BY date
            )
            SELECT date, breadth, total_stocks FROM breadth
            WHERE TRY_CAST(date AS DATE) >= '{start}'::DATE AND TRY_CAST(date AS DATE) <= '{end}'::DATE
        """).fetchdf()
    finally:
        con.close()

    if result.empty:
        logger.warning("Breadth returned empty result")
        return result

    result["date"] = pd.to_datetime(result["date"].astype(str).str[:10])
    return result.set_index("date").sort_index()


def load_index_data(
    index_code: str = CSI300_CODE,
    start: str = "2020-01-01",
    end: str = "2026-07-01",
    rsrs_norm_window: int = 600,
) -> pd.DataFrame:
    """加载指数日行情。

    为 RSRS 计算加载从历史早期开始的完整数据，
    以避免标准化窗口数据不足的问题。
    """
    from datetime import datetime, timedelta

    import duckdb

    s_dt = datetime.strptime(start, "%Y-%m-%d")
    # RSRS norm_window 需要足够的历史数据
    rsrs_start = (s_dt - timedelta(days=int(rsrs_norm_window * 1.5))).strftime(
        "%Y-%m-%d"
    )
    # 最早不早于 2018-01-01
    rsrs_start = max(rsrs_start, "2018-01-01")

    con = duckdb.connect()
    try:
        result = con.execute(f"""
            SELECT date, open, high, low, close, volume, amount
            FROM read_parquet('{INDEX_DAILY_DIR}/date=*/data.parquet')
            WHERE index_code = '{index_code}'
              AND TRY_CAST(date AS DATE) >= '{rsrs_start}'::DATE
              AND TRY_CAST(date AS DATE) <= '{end}'::DATE
            ORDER BY date
        """).fetchdf()
    finally:
        con.close()

    if result.empty:
        logger.warning("Index data returned empty for %s", index_code)
        return result

    result["date"] = pd.to_datetime(result["date"].astype(str).str[:10])
    return result.set_index("date").sort_index()


def load_valuation_data(
    start: str = "2020-01-01",
    end: str = "2026-07-01",
) -> pd.DataFrame:
    """从 factors_financial 加载估值数据用于 FED 模型。"""
    import duckdb

    con = duckdb.connect()
    try:
        result = con.execute(f"""
            SELECT date, symbol, market_leverage
            FROM read_parquet('{FACTORS_DIR}/*/*/factors_financial.parquet', union_by_name=True)
            WHERE TRY_CAST(date AS DATE) >= '{start}'::DATE
              AND TRY_CAST(date AS DATE) <= '{end}'::DATE
              AND market_leverage IS NOT NULL
            ORDER BY date
        """).fetchdf()
    finally:
        con.close()

    if result.empty:
        return result

    result["date"] = pd.to_datetime(result["date"].astype(str).str[:10])
    return result


def compute_fed_model(val_df: pd.DataFrame) -> pd.Series:
    """FED 模型：用 market_leverage 代理估值分位。

    market_leverage = total_assets / equity, 盈利收益率 ≈ 1/leverage.
    """
    if val_df.empty:
        return pd.Series(dtype=float)

    daily_ey = (
        val_df.groupby("date")["market_leverage"]
        .median()
        .pipe(lambda s: 1.0 / s.replace(0, np.nan))
    )
    bond_yield = 0.025
    fed_spread = daily_ey - bond_yield
    fed_spread.name = "fed_spread"
    return fed_spread


# ── RSRS 计算 ──────────────────────────────────────────────────────────


def compute_rsrs(
    index_df: pd.DataFrame,
    window: int = 18,
    norm_window: int = 600,
) -> pd.DataFrame:
    """计算 RSRS (Rescaled Range Regression Slope) 指标。

    移植自 regime_router_v2.py：
      - beta = OLS(high ~ low)
      - revise_z = beta_z_score * R²
      - passivation = z_score * R²^(2*vol_quantile)
    """
    if index_df.empty or len(index_df) < window + 10:
        return pd.DataFrame()

    highs = index_df["high"].values
    lows = index_df["low"].values
    close = index_df["close"].values
    dates = index_df.index

    beta_arr = np.full(len(dates), np.nan)
    r2_arr = np.full(len(dates), np.nan)

    for i in range(window, len(dates)):
        x = lows[i - window : i]
        y = highs[i - window : i]
        try:
            slope, _intercept, r_value, _p_value, _std_err = st.linregress(x, y)
            beta_arr[i] = slope
            r2_arr[i] = r_value**2
        except Exception:
            pass

    df = pd.DataFrame({"beta": beta_arr, "r_squared": r2_arr}, index=dates)

    df["z_score"] = (
        df["beta"] - df["beta"].rolling(norm_window, min_periods=60).mean()
    ) / df["beta"].rolling(norm_window, min_periods=60).std()

    df["revise_z"] = df["z_score"] * df["r_squared"]

    ret = close / np.roll(close, 1) - 1
    ret[0] = 0.0
    ret_std = pd.Series(ret, index=dates).rolling(window).std()
    ret_quantile = ret_std.rolling(norm_window, min_periods=60).rank(pct=True)
    df["passivation"] = df["z_score"] * (
        df["r_squared"] ** (2 * ret_quantile.fillna(0.5))
    )

    return df


# ── 综合面板 ──────────────────────────────────────────────────────────


def build_market_state_panel(
    breadth: pd.DataFrame,
    rsrs: pd.DataFrame,
    fed_spread: pd.Series,
    threshold: Thresholds,
    version: str = "v2",
) -> pd.DataFrame:
    """合并所有信号 → 状态机判定 → 输出完整决策面板。"""
    if breadth.empty:
        return pd.DataFrame()

    data = breadth[["breadth", "total_stocks"]].copy()
    data["breadth_smoothed"] = data["breadth"].rolling(5).mean()

    if not rsrs.empty:
        for col in ["beta", "z_score", "revise_z", "passivation"]:
            data[col] = rsrs[col] if col in rsrs.columns else np.nan
        data["rsrs_signal"] = data.get("passivation", 0.0)
    else:
        for col in ["beta", "z_score", "revise_z", "passivation", "rsrs_signal"]:
            data[col] = 0.0

    if not fed_spread.empty:
        data["fed_spread"] = fed_spread.reindex(data.index).ffill()
    else:
        data["fed_spread"] = 0.0

    data["valuation_signal"] = "中性"
    if not data["fed_spread"].isna().all():
        data.loc[data["fed_spread"] < -0.005, "valuation_signal"] = "高估"
        data.loc[data["fed_spread"] > 0.015, "valuation_signal"] = "低估"

    data["trend_off"] = False
    if "z_score" in data.columns:
        data.loc[data["z_score"] < -0.7, "trend_off"] = True

    data["sentiment"] = data["breadth"].pct_change(5).clip(-0.5, 0.5) + 0.5
    data["sentiment"] = data["sentiment"].fillna(0.5)

    decisions: list[RouteDecision] = []
    for _idx, row in data.iterrows():
        if version == "v1":
            d = decide_route_v1(float(row["breadth_smoothed"]), threshold)
        else:
            d = decide_route_v2(
                breadth=float(row["breadth_smoothed"]),
                rsrs_z=float(row.get("passivation", 0.0)),
                sent_signal=float(row["sentiment"]),
                valuation_signal=str(row["valuation_signal"]),
                trend_off=bool(row["trend_off"]),
                threshold=threshold,
            )
        decisions.append(d)

    dec_df = pd.DataFrame(
        [
            {
                "state": d.state,
                "target_holdings": d.target_holdings,
                "equity_weight": d.equity_weight,
                "bond_weight": d.bond_weight,
                "cash_weight": d.cash_weight,
                "description": d.description,
            }
            for d in decisions
        ],
        index=data.index,
    )
    return pd.concat([data, dec_df], axis=1)



# ── 统计与输出 ────────────────────────────────────────────────────────


def compute_statistics(panel: pd.DataFrame) -> dict[str, Any]:
    """从状态面板计算统计指标。"""
    if panel.empty:
        return {"error": "空面板"}

    latest = panel.iloc[-1]
    stats: dict[str, Any] = {
        "latest": {
            "date": str(panel.index[-1].date()),
            "breadth": float(latest.get("breadth", 0.0)),
            "breadth_smoothed": float(latest.get("breadth_smoothed", 0.0)),
            "state": str(latest.get("state", "")),
            "equity_weight": float(latest.get("equity_weight", 0.0)),
            "bond_weight": float(latest.get("bond_weight", 0.0)),
            "cash_weight": float(latest.get("cash_weight", 0.0)),
            "rsrs_z": float(latest.get("z_score", 0.0)),
            "rsrs_passivation": float(latest.get("passivation", 0.0)),
            "sentiment": float(latest.get("sentiment", 0.5)),
            "valuation_signal": str(latest.get("valuation_signal", "")),
        },
        "date_range": {
            "start": str(panel.index[0].date()),
            "end": str(panel.index[-1].date()),
            "n_days": len(panel),
        },
    }

    state_counts = panel["state"].value_counts()
    stats["state_distribution"] = {
        str(k): {"days": int(v), "pct": float(v / len(panel))}
        for k, v in state_counts.items()
    }

    stats["breadth_extremes"] = {
        "min": float(panel["breadth"].min()),
        "min_date": str(panel["breadth"].idxmin().date()),
        "max": float(panel["breadth"].max()),
        "max_date": str(panel["breadth"].idxmax().date()),
        "mean": float(panel["breadth"].mean()),
        "std": float(panel["breadth"].std()),
        "below_15pct": int((panel["breadth"] < 0.15).sum()),
        "above_70pct": int((panel["breadth"] > 0.70).sum()),
    }

    if "z_score" in panel.columns and panel["z_score"].notna().any():
        stats["rsrs_summary"] = {
            "mean_z": float(panel["z_score"].mean()),
            "std_z": float(panel["z_score"].std()),
            "latest_z": float(panel["z_score"].iloc[-1]),
            "latest_passivation": float(panel["passivation"].iloc[-1]),
        }

    state_changes = (panel["state"] != panel["state"].shift(1)).sum()
    stats["state_transition_rate"] = float(state_changes / len(panel))

    monthly = panel.resample("ME").agg(
        {
            "breadth": "mean",
            "equity_weight": "mean" if "equity_weight" in panel.columns else "first",
            "state": lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0],
        }
    )
    stats["monthly_summary"] = {
        str(k.date()): {
            "breadth": float(v["breadth"]),
            "eq_weight": float(v.get("equity_weight", 0)),
            "dominant_state": str(v["state"]),
        }
        for k, v in monthly.iterrows()
    }

    return stats


def format_report(
    panel: pd.DataFrame, stats: dict[str, Any], threshold: Thresholds
) -> str:
    """生成人类可读的 Markdown 报告。"""
    lines = [
        "# 市场状态分析报告\n",
        f"分析区间: {stats['date_range']['start']} → {stats['date_range']['end']}",
        f"交易日数: {stats['date_range']['n_days']}\n",
        "---\n",
        "## 当前市场状态\n",
        "| 指标 | 值 |",
        "|------|-----|",
    ]

    latest = stats["latest"]
    for k, v in latest.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.2%} |" if abs(v) < 10 else f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")

    lines.extend(
        [
            "\n## 状态分布\n",
            "| 状态 | 天数 | 占比 |",
            "|------|------|------|",
        ]
    )
    for state_name, info in sorted(
        stats.get("state_distribution", {}).items(),
        key=lambda x: x[1]["pct"],
        reverse=True,
    ):
        lines.append(f"| {state_name} | {info['days']} | {info['pct']:.1%} |")

    lines.extend(
        [
            "\n## 市场宽度统计\n",
            f"- 最小值: {stats['breadth_extremes']['min']:.2%} ({stats['breadth_extremes']['min_date']})",
            f"- 最大值: {stats['breadth_extremes']['max']:.2%} ({stats['breadth_extremes']['max_date']})",
            f"- 均值: {stats['breadth_extremes']['mean']:.2%}",
            f"- 标准差: {stats['breadth_extremes']['std']:.2%}",
            f"- 宽度 < 15% 天数: {stats['breadth_extremes']['below_15pct']}",
            f"- 宽度 > 70% 天数: {stats['breadth_extremes']['above_70pct']}",
        ]
    )

    if "rsrs_summary" in stats:
        rs = stats["rsrs_summary"]
        lines.extend(
            [
                "\n## RSRS 统计\n",
                f"- 平均 Z-score: {rs['mean_z']:.3f}",
                f"- 标准差 Z: {rs['std_z']:.3f}",
                f"- 最新 Z-score: {rs['latest_z']:.3f}",
                f"- 最新钝化 RSRS: {rs['latest_passivation']:.4f}",
            ]
        )

    lines.append("\n## 配置参数\n")
    for k, v in asdict(threshold).items():
        lines.append(f"- {k}: {v}")

    lines.append("\n## 最近 20 日状态\n")
    lines.append("| 日期 | 宽度 | 状态 | 权益仓位 | RSRS_Z |")
    lines.append("|------|------|------|----------|--------|")
    recent = panel.tail(20)
    for idx, row in recent.iterrows():
        lines.append(
            f"| {idx.date()} | {row['breadth']:.1%} | "
            f"{row['state']} | {row['equity_weight']:.0%} | "
            f"{row.get('z_score', 0):.2f} |"
        )

    if "monthly_summary" in stats:
        lines.extend(
            [
                "\n## 月度汇总\n",
                "| 月份 | 平均宽度 | 权益仓位 | 主导状态 |",
                "|------|----------|----------|----------|",
            ]
        )
        for month_str, info in stats["monthly_summary"].items():
            lines.append(
                f"| {month_str} | {info['breadth']:.1%} | "
                f"{info['eq_weight']:.0%} | {info['dominant_state']} |"
            )

    return "\n".join(lines)


def format_result_json(
    panel: pd.DataFrame,
    stats: dict[str, Any],
    threshold: Thresholds,
) -> dict[str, Any]:
    """结构化输出，供后续程序使用。"""
    return {
        "analysis_type": "market_state",
        "version": "2.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thresholds": asdict(threshold),
        "metadata": {"n_dates": len(panel), "columns": list(panel.columns)},
        "statistics": stats,
    }


def write_output(result: dict[str, Any], report_str: str, run_id: str) -> Path:
    """写入 standardized output files."""
    out_dir = OUTPUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(report_str)

    manifest = {
        "run_id": run_id,
        "cmd": "market_state_analyzer",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_code": 0,
        "python_version": sys.version.split()[0],
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Output written to %s", out_dir)
    return out_dir


# ── CLI ──────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="市场状态分析器 — Market Regime Detection")
    p.add_argument("--start", default="2020-01-01", help="分析起始日期")
    p.add_argument("--end", default="2026-07-01", help="分析结束日期")
    p.add_argument("--rsrs-window", type=int, default=18, help="RSRS 回归窗口")
    p.add_argument("--rsrs-norm", type=int, default=600, help="RSRS 标准化窗口")
    p.add_argument("--breadth-lookback", type=int, default=20, help="广度 MA 窗口")
    p.add_argument("--min-stocks", type=int, default=100, help="广度最小股票数")
    p.add_argument("--version", choices=["v1", "v2"], default="v2", help="状态路由版本")
    p.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    t0 = time.time()
    logger.info("市场状态分析开始")
    logger.info("区间: %s → %s", args.start, args.end)
    logger.info("RSRS 窗口: %d, 广度窗口: %d", args.rsrs_window, args.breadth_lookback)

    threshold = Thresholds()

    logger.info("计算市场宽度...")
    breadth = load_breadth(args.start, args.end, args.breadth_lookback, args.min_stocks)
    logger.info("  广度数据: %d 个交易日", len(breadth))
    if breadth.empty:
        logger.error("广度数据为空，无法继续")
        sys.exit(1)

    logger.info("计算 RSRS...")
    index_df = load_index_data(
        CSI300_CODE, args.start, args.end, rsrs_norm_window=args.rsrs_norm
    )
    logger.info("  指数数据: %d 行", len(index_df))
    rsrs = compute_rsrs(index_df, args.rsrs_window, args.rsrs_norm)
    logger.info("  RSRS 计算完成: %d 行", len(rsrs))

    logger.info("加载估值数据...")
    val_df = load_valuation_data(args.start, args.end)
    fed_spread = compute_fed_model(val_df)
    logger.info("  FED 模型完成")

    logger.info("运行状态路由 (v%s)...", args.version)
    panel = build_market_state_panel(
        breadth, rsrs, fed_spread, threshold, version=args.version
    )
    logger.info("  状态面板: %d 行", len(panel))
    if panel.empty:
        logger.error("状态面板为空")
        sys.exit(1)

    stats = compute_statistics(panel)
    report_str = format_report(panel, stats, threshold)
    result_json = format_result_json(panel, stats, threshold)

    run_id = f"market_state_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = write_output(result_json, report_str, run_id)
    elapsed = time.time() - t0

    latest = stats["latest"]
    print()
    print("=" * 70)
    print("市场状态分析完成")
    print("=" * 70)
    print(f"  当前市场宽度: {latest['breadth']:.2%}")
    print(f"  当前状态: {latest['state']}")
    print(f"  建议权益仓位: {latest['equity_weight']:.0%}")
    print(f"  建议债券仓位: {latest['bond_weight']:.0%}")
    print(f"  建议现金仓位: {latest['cash_weight']:.0%}")
    print(f"  分析区间: {stats['date_range']['start']} → {stats['date_range']['end']}")
    print(f"  耗时: {elapsed:.1f}s")
    print(f"  输出: {out_dir}")
    print()


if __name__ == "__main__":
    main()
