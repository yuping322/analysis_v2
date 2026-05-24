"""
因子表达式评估示例

演示如何用字符串表达式快速评估因子（等价于 CLI 的 `--expr`）：

    analysis-v2 factor eval --expr "rank(volume), close / sma(close, 20)"

Usage:
    python examples/factor_eval_expr_demo.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("demo.factor_eval_expr")

from analysis_v2.core.config import MARKET_DATA_DIR

MARKET_DIR = MARKET_DATA_DIR / "daily" / "stock_daily"


def load_market_panel(
    start: str, end: str
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Read stock_daily parquet partition by date, build close panel + raw columns."""
    from glob import glob

    dates = sorted(glob(str(MARKET_DIR / "date=*")))
    cols = [
        "symbol",
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "turnover_rate",
    ]

    per_date: dict[str, pd.DataFrame] = {}
    for fp in dates:
        date_str = fp.split("date=")[-1]
        if date_str < start or date_str > end:
            continue
        df = (
            pd.read_parquet(fp)[cols]
            .drop_duplicates("symbol", keep="first")
            .set_index("symbol")
        )
        per_date[date_str] = df

    symbols = sorted({s for df in per_date.values() for s in df.index})

    # close panel (date x symbol) — the primary evaluation surface
    close_data = {
        d: df.get("close", pd.Series(dtype=float)) for d, df in per_date.items()
    }
    close_panel = pd.DataFrame(close_data).T
    close_panel.index = pd.to_datetime(list(close_panel.index))
    close_panel.index.name = "date"
    close_panel = close_panel.reindex(columns=symbols).sort_index().sort_index(axis=1)

    # raw columns dict — referenced by name in expressions (must include "close")
    raw = {}
    for col in ["close", "open", "high", "low", "volume", "amount", "turnover_rate"]:
        col_data = {
            d: df.get(col, pd.Series(dtype=float)) for d, df in per_date.items()
        }
        col_panel = pd.DataFrame(col_data).T
        col_panel.index = pd.to_datetime(list(col_panel.index))
        raw[col] = col_panel.sort_index().sort_index(axis=1)

    return close_panel, raw


def main() -> int:
    # ── 1. 加载行情面板 ──────────────────────────────────────────
    logger.info("Loading market data …")
    close_panel, raw_columns = load_market_panel("2025-01-01", "2025-12-31")
    logger.info(
        "Panel: %s  (%d dates, %d stocks)", close_panel.shape, *close_panel.shape
    )

    # ── 2. 定义表达式 ────────────────────────────────────────────
    expressions = [
        ("rank_volume", "rank(volume)"),
        ("close_sma20", "close / sma(close, 20) - 1"),
        ("volume_turnover", "rank(volume) * rank(turnover_rate)"),
    ]

    # ── 3. 构建前向收益面板 ──────────────────────────────────────
    # Forward return: shift(-p) / pct_change(p)
    periods = [1, 5, 10, 20]
    returns_dict: dict[int, pd.DataFrame] = {}
    for p in periods:
        r = close_panel.pct_change(p, fill_method=None).shift(-p)
        returns_dict[p] = r.dropna(how="all")

    # ── 4. 计算因子 + Rank IC ────────────────────────────────────
    from analysis_v2.factors.expression.evaluator import (
        evaluate_panel_expression,
        is_safe,
    )
    from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

    rows: list[dict] = []
    for name, expr in expressions:
        if not is_safe(expr):
            logger.warning("Skipping unsafe: %s", expr)
            continue
        factor_series = evaluate_panel_expression(expr, close_panel, raw_columns)
        if factor_series.isna().all():
            logger.warning("All NaN: %s", expr)
            continue
        # unstack MultiIndex (date, symbol) → panel (date × symbol) for cross_sectional_ic
        factor_panel = factor_series.unstack("symbol")
        ic_series = cross_sectional_ic(
            factor_panel, returns_dict[1], method="rank", min_stocks=10
        )
        stats = ic_summary(ic_series)
        rows.append({"factor": name, "expr": expr, **stats})

    # ── 5. 输出 ─────────────────────────────────────────────────
    if not rows:
        print("No results.")
        return 1

    df = pd.DataFrame(rows).sort_values("ic_mean", ascending=False)
    print("\n" + "=" * 100)
    print("Factor Rank IC Summary  (forward 1-day)")
    print("=" * 100)
    print(
        f"{'Factor':<24} {'Expr':<48} {'IC Mean':>8} {'IC Std':>8} {'IC IR':>8} {'Pos Ratio':>9} {'N Dates':>7}"
    )
    print("-" * 100)
    for _, r in df.iterrows():
        print(
            f"{r['factor']:<24} {r['expr']:<48} {r['ic_mean']:>8.4f} {r['ic_std']:>8.4f} {r['ic_ir']:>8.4f} {r['ic_positive_ratio']:>9.2%} {r['n_dates']:>6.0f}"
        )

    # ── 6. 多周期 IC ─────────────────────────────────────────────
    print("\nMulti-period Rank IC:\n")
    for p in periods:
        rp = returns_dict[p]
        for name, expr in expressions[:2]:
            fs = evaluate_panel_expression(expr, close_panel, raw_columns)
            ic_s = cross_sectional_ic(
                fs.unstack("symbol"), rp, method="rank", min_stocks=10
            )
            s = ic_summary(ic_s)
            print(
                f"  {name:<24}  T+{p:<3}  IC={s['ic_mean']:.4f}  IR={s['ic_ir']:.4f}  Pos={s['ic_positive_ratio']:.0%}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
