"""
冠军因子回测 — 2026 年真实区间表现
使用 data_cache/factors/2026/ 预计算因子，跳过因子计算。
"""

import json
import logging
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout
)
logger = logging.getLogger(__name__)

# ── 常量 ─────────────────────────────────────────────────────
FACTOR_ROOT = Path("data_cache/factors/2026")
OUT_DIR = Path("data_cache/temp/backtest_champions_2026")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 因子缓存列名映射（标准化，尝试多个别名）
_PRICE_ALIASES = {
    "close": ["raw_daily_close_lag0", "close"],
    "open": ["raw_daily_open_lag0", "open"],
    "high": ["raw_daily_high_lag0", "high"],
    "low": ["raw_daily_low_lag0", "low"],
    "volume": ["raw_daily_volume_lag0", "volume"],
    "amount": ["raw_daily_amount_lag0", "amount"],
    "turnover_rate": ["raw_daily_turnover_rate_lag0", "turnover_rate"],
}


def _resolve_col(panel: pd.DataFrame, name: str) -> str | None:
    """解析列名：优先用别名，否则返回原名（panel 列已存在）。"""
    if name in panel.columns:
        return name
    for alias in _PRICE_ALIASES.get(name, []):
        if alias in panel.columns:
            return alias
    return name  # fallback


# ── 加载面板 ──────────────────────────────────────────────────


def load_all_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """返回 {date_str: panel}，panel 以 symbol 为 index。"""
    panels = {}
    for dt in sorted(FACTOR_ROOT.iterdir()):
        if not dt.name.startswith("2026"):
            continue
        if not (start <= dt.name <= end):
            continue
        try:
            df = pd.read_parquet(dt / "factors.parquet")
            df = df.set_index("symbol")
            panels[dt.name] = df
        except Exception:
            pass
    return panels


# ── 表达式求值 ───────────────────────────────────────────────


def _zscore(s: pd.Series) -> pd.Series:
    m, std = s.mean(), s.std()
    return (s - m) / (std + 1e-12)


def _rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True)


def _sqrt(s: pd.Series) -> pd.Series:
    return np.sqrt(s.clip(lower=0))


def _log(s: pd.Series) -> pd.Series:
    return np.log(np.abs(s) + 1e-12)


def _ema(s: pd.Series, w: int) -> pd.Series:
    return s.ewm(span=w, adjust=False).mean()


def _std(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=1).std()


def eval_expr(expr: str, panel: pd.DataFrame) -> pd.Series:
    """在单日 panel 上求值表达式，支持 price col 别名映射。"""
    resolved_expr = expr
    for name, aliases in _PRICE_ALIASES.items():
        # 如果表达式包含 name 且 panel 中存在某个 alias，就替换
        if name in resolved_expr:
            for alias in aliases:
                if alias in panel.columns:
                    resolved_expr = re.sub(
                        rf"\b{re.escape(name)}\b", alias, resolved_expr
                    )
                    break
            # 如果 panel 中没有这些别名，用 panel 中存在的列（fallback）

    local = {
        col: panel[col]
        for col in panel.columns
        if panel[col].dtype in [np.float64, np.float32, np.int64, np.int32]
    }
    local.update(
        {
            "np": np,
            "pd": pd,
            "zscore": _zscore,
            "rank": _rank,
            "sqrt": _sqrt,
            "log": _log,
            "ema": _ema,
            "std": _std,
            "abs": np.abs,
            "exp": np.exp,
        }
    )
    try:
        r = eval(resolved_expr, {"__builtins__": {}}, local)
        if isinstance(r, pd.DataFrame):
            r = r.iloc[:, 0]
        return (
            r.astype(float)
            if hasattr(r, "astype")
            else pd.Series(float(r), index=panel.index)
        )
    except Exception as e:
        logger.debug("eval failed %s: %s", resolved_expr, e)
        return pd.Series(np.nan, index=panel.index)


# ── 分位数信号 ───────────────────────────────────────────────


def make_signal(factor_values: pd.DataFrame, n_q: int, direction: str) -> pd.DataFrame:
    """每日截面 rank → top 20% 为 1，其他为 0（long）。"""
    long_signal = factor_values.rank(axis=0, pct=True) >= (1 - 1 / n_q)
    if direction == "short":
        long_signal = factor_values.rank(axis=0, pct=True) <= (1 / n_q)
    return long_signal.astype(float)


# ── 回测引擎 ─────────────────────────────────────────────────


def run_backtest(
    factor_expr: str,
    panels: dict[str, pd.DataFrame],
    dates: list[str],
    direction: str = "long",
    n_quantiles: int = 5,
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    benchmark_symbol: str = "000300.SH",
) -> dict:
    """向量回测：每日截面排序 → 信号 → 持仓 → 收益。"""

    # 1. 计算每日因子值 (DataFrame: index=symbol, columns=date)
    logger.info("  计算因子: %s", factor_expr)
    factor_dfs = {}
    for dt in dates:
        panel = panels.get(dt)
        if panel is None:
            continue
        fv = eval_expr(factor_expr, panel)
        if fv.notna().sum() > 10:
            # deduplicate index to avoid reindex error
            fv = fv[~fv.index.duplicated(keep="last")]
            factor_dfs[dt] = fv

    if len(factor_dfs) < 5:
        return {"error": f"因子计算失败或数据不足 (仅 {len(factor_dfs)} 天有效)"}

    factor_df = pd.DataFrame(factor_dfs).T.sort_index()
    factor_df.index = pd.to_datetime(factor_df.index)
    factor_df = factor_df.astype(float)

    # 2. 生成信号
    signal = make_signal(factor_df, n_quantiles, direction)

    # 3. 读取收盘价（尝试多种列名）
    first_panel = next((p for p in panels.values()), pd.DataFrame())
    close_col = None
    for col in ["raw_daily_close_lag0", "close"]:
        if col in first_panel.columns:
            close_col = col
            break
    if close_col is None:
        return {"error": "no close column found in panels"}

    close_d = {}
    for dt in dates:
        if dt not in panels:
            continue
        panel = panels[dt]
        if close_col in panel.columns:
            close_d[dt] = panel[close_col]
    close_df = pd.DataFrame(close_d).T.sort_index()
    close_df.index = pd.to_datetime(close_df.index)
    close_df = close_df.astype(float)

    # 4. 对齐
    common = signal.index.intersection(close_df.index)
    signal = signal.loc[common]
    close_df = close_df.loc[common]

    # 5. 计算收益率
    ret = close_df.pct_change().fillna(0).replace([np.inf, -np.inf], 0)

    # 6. 组合收益（等权持有 top quantile）
    long_sig = signal.clip(upper=1)  # 0/1
    n_stocks = long_sig.sum(axis=1).clip(lower=1)
    portfolio_ret = (ret * long_sig).sum(axis=1) / n_stocks

    # 7. 交易成本
    changed = (long_sig.shift(1).fillna(0) != long_sig).sum(axis=1)
    tc_cost = (changed > 0).astype(float) * commission
    portfolio_ret_net = portfolio_ret - tc_cost

    # 8. 资金曲线
    nav = (1 + portfolio_ret_net).cumprod() * initial_capital
    nav = nav.fillna(initial_capital)

    total_return = (nav.iloc[-1] / initial_capital - 1) if len(nav) > 1 else 0
    n_days = len(nav)
    annual_return = (1 + total_return) ** (252 / max(n_days, 1)) - 1
    peak = nav.cummax()
    max_drawdown = ((nav - peak) / peak).min()

    daily_ret = portfolio_ret_net.dropna()
    sharpe = (
        daily_ret.mean() / daily_ret.std() * np.sqrt(252)
        if daily_ret.std() > 1e-10
        else 0
    )
    win_rate = (daily_ret > 0).mean()

    # 9. 月度收益
    monthly = portfolio_ret_net.groupby(pd.Grouper(freq="ME")).sum()

    # 11. Alpha/Benchmark comparison
    try:
        bm_start = (
            str(common[0].date()) if hasattr(common[0], "date") else str(common[0])
        )
        bm_end = (
            str(common[-1].date()) if hasattr(common[-1], "date") else str(common[-1])
        )
        bm_ret = load_benchmark_ret(bm_start, bm_end, benchmark_symbol)
        if bm_ret is not None:
            common_bm = bm_ret.index.intersection(daily_ret.index)
            excess = daily_ret.loc[common_bm] - bm_ret.loc[common_bm]
            ir = (
                excess.mean() / excess.std() * np.sqrt(252)
                if excess.std() > 1e-10
                else 0
            )
            alpha_annual = excess.mean() * 252
        else:
            ir, alpha_annual = None, None
    except Exception:
        ir, alpha_annual = None, None

    return {
        "factor_expr": factor_expr,
        "direction": direction,
        "total_return": round(total_return * 100, 2),
        "annual_return": round(annual_return * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(max_drawdown * 100, 2),
        "win_rate": round(win_rate * 100, 1),
        "information_ratio": round(ir, 3) if ir is not None else None,
        "alpha_annual": round(alpha_annual * 100, 2)
        if alpha_annual is not None
        else None,
        "nav_curve": [round(v, 4) for v in nav.tolist()],
        "nav_dates": [str(d.date()) for d in nav.index],
        "n_trading_days": n_days,
        "n_symbols_per_day": int(n_stocks.mean()),
        "monthly_returns": {
            str(k.date()): round(v * 100, 2) for k, v in monthly.items()
        },
        "valid_days": len(factor_dfs),
    }


def load_benchmark_ret(start, end, symbol) -> pd.Series | None:
    """读取指数日线基准收益率。"""
    # Normalize to strings
    if hasattr(start, "date"):
        start = str(start.date())
    if hasattr(end, "date"):
        end = str(end.date())
    base = Path("data_cache/market_data/daily/index_daily")
    frames = []
    for p in sorted(base.glob("date=*/data.parquet")):
        dt = p.parent.name.replace("date=", "")
        if not (start <= dt <= end):
            continue
        df = pd.read_parquet(p, columns=["index_code", "date", "close"])
        m = df[df["index_code"] == symbol]
        if m.empty:
            m = df[df["index_code"].isin([symbol, symbol.split(".")[0]])]
        frames.append(m[["date", "close"]].rename(columns={"date": "dt"}))
    if not frames:
        return None
    out = (
        pd.concat(frames)
        .drop_duplicates("dt")
        .sort_values("dt")
        .set_index("dt")["close"]
    )
    out.index = pd.to_datetime(out.index)
    return out.pct_change().fillna(0)


# ── 冠军因子定义 ─────────────────────────────────────────────

CHAMPIONS = [
    # ── all_factors ──────────────────────────────────────────
    {
        "name": "all_factors_ch1_zscore_gs_sharpe_ratio",
        "expr": "zscore(gs_sharpe_ratio)",
        "direction": "long",
        "experiment": "all_factors",
        "ic_ir": 1.469,
        "ic_mean": 0.0707,
        "pos_ratio": 1.0,
    },
    {
        "name": "all_factors_ch2_sqrt_net_profit_growth_rate",
        "expr": "sqrt(net_profit_growth_rate)",
        "direction": "long",
        "experiment": "all_factors",
        "ic_ir": 0.96,
    },
    {
        "name": "all_factors_ch3_rank_factor_momentum",
        "expr": "rank(factor_momentum)",
        "direction": "long",
        "experiment": "all_factors",
        "ic_ir": -1.06,
    },
    {
        "name": "all_factors_ch4_factor_momentum",
        "expr": "factor_momentum",
        "direction": "long",
        "experiment": "all_factors",
    },
    {
        "name": "all_factors_ch5_vol_20",
        "expr": "vol_20",
        "direction": "long",
        "experiment": "all_factors",
    },
    # ── momentum ─────────────────────────────────────────────
    {
        "name": "momentum_ch1_ema_rsi6_minus_amount",
        "expr": "(ema(talib_RSI_6, 10) - raw_daily_amount_lag0)",
        "direction": "long",
        "experiment": "momentum",
        "ic_ir": 1.022,
        "ic_mean": 0.0612,
        "pos_ratio": 0.77,
    },
    {
        "name": "momentum_ch2_sqrt_kdj_j",
        "expr": "sqrt(kdj_j)",
        "direction": "long",
        "experiment": "momentum",
        "ic_ir": 0.644,
    },
    {
        "name": "momentum_ch3_rank_amount",
        "expr": "rank(raw_daily_amount_lag0)",
        "direction": "long",
        "experiment": "momentum",
    },
    # ── value ─────────────────────────────────────────────────
    {
        "name": "value_ch1_std_high_5",
        "expr": "std(raw_daily_high_lag0, 5)",
        "direction": "long",
        "experiment": "value",
        "ic_ir": 0.826,
        "ic_mean": 0.0295,
        "pos_ratio": 0.81,
    },
    {
        "name": "value_ch2_std_high_60_x_amount",
        "expr": "(std(raw_daily_high_lag0, 60) * raw_daily_amount_lag0)",
        "direction": "long",
        "experiment": "value",
    },
    {
        "name": "value_ch3_std_open_5",
        "expr": "std(raw_daily_open_lag0, 5)",
        "direction": "long",
        "experiment": "value",
    },
    # ── volatility ───────────────────────────────────────────
    {
        "name": "volatility_ch1_atr_14",
        "expr": "atr_14",
        "direction": "long",
        "experiment": "volatility",
        "ic_ir": -1.076,
        "ic_mean": -0.0615,
        "pos_ratio": 0.25,
    },
    {
        "name": "volatility_ch2_rank_atr_14",
        "expr": "rank(atr_14)",
        "direction": "long",
        "experiment": "volatility",
    },
    # ── volume ────────────────────────────────────────────────
    {
        "name": "volume_ch1_rank_zscore_volume",
        "expr": "rank(zscore(raw_daily_volume_lag0))",
        "direction": "long",
        "experiment": "volume",
        "ic_ir": -1.084,
        "ic_mean": -0.0564,
        "pos_ratio": 0.25,
    },
    {
        "name": "volume_ch2_zscore_amount",
        "expr": "zscore(raw_daily_amount_lag0)",
        "direction": "long",
        "experiment": "volume",
    },
    {
        "name": "volume_ch3_zscore_volume",
        "expr": "zscore(raw_daily_volume_lag0)",
        "direction": "long",
        "experiment": "volume",
    },
]


# ── 主程序 ─────────────────────────────────────────────────────


def main():
    # 读取全量面板（2026 Q1 训练区间 + Q2 实时区间）
    # 但 financial factors 只在 late Q1 ~ Q2 有数据，分两个区间分别回测
    BT_START_ALL = "2026-01-05"
    BT_END_ALL = "2026-05-08"

    logger.info("加载因子面板...")
    panels_all = load_all_panels(BT_START_ALL, BT_END_ALL)
    dates_all = sorted(panels_all.keys())
    logger.info(
        "  加载 %d 个交易日: %s ~ %s", len(dates_all), dates_all[0], dates_all[-1]
    )

    # 检查列覆盖率（按月）
    for month, grp in pd.DataFrame({"date": dates_all}).groupby(
        pd.to_datetime(dates_all).strftime("%Y-%m")
    ):
        sample_dt = grp["date"].iloc[len(grp) // 2]
        if sample_dt in panels_all:
            panel = panels_all[sample_dt]
            gs_cov = (
                panel["gs_sharpe_ratio"].notna().mean()
                if "gs_sharpe_ratio" in panel.columns
                else 0
            )
            np_cov = (
                panel["net_profit_growth_rate"].notna().mean()
                if "net_profit_growth_rate" in panel.columns
                else 0
            )
            fm_cov = (
                panel["factor_momentum"].notna().mean()
                if "factor_momentum" in panel.columns
                else 0
            )
            print(
                f"  {month}: gs_sharpe_ratio={gs_cov * 100:.0f}%  net_profit_growth_rate={np_cov * 100:.0f}%  factor_momentum={fm_cov * 100:.0f}%"
            )

    print(f"\n{'=' * 70}")
    print("  冠军因子 2026 年回测")
    print(f"  区间: {BT_START_ALL} ~ {BT_END_ALL} ({len(dates_all)} 个交易日)")
    print(f"  股票池: ~{list(panels_all.values())[0].shape[0]} 只/天")
    print(f"{'=' * 70}\n")

    results = {}
    for cfg in CHAMPIONS:
        name = cfg.pop("name")
        expr = cfg.pop("expr")
        direction = cfg.pop("direction", "long")
        experiment = cfg.pop("experiment")
        ic_ir = cfg.pop("ic_ir", None)
        ic_mean = cfg.pop("ic_mean", None)
        pos_ratio = cfg.pop("pos_ratio", None)

        logger.info("回测 %s [%s]: %s", name, experiment, expr)
        try:
            r = run_backtest(expr, panels_all, dates_all, direction=direction)
            results[name] = {
                "experiment": experiment,
                "factor_expr": expr,
                "direction": direction,
                "training_ic_ir": ic_ir,
                "training_ic_mean": ic_mean,
                "training_pos_ratio": pos_ratio,
                **r,
            }
            flag = "✅" if r.get("total_return", 0) > 0 else "❌"
            print(
                f"  {flag} 总收益={r.get('total_return', '?')}%  "
                f"年化={r.get('annual_return', '?')}%  "
                f"Sharpe={r.get('sharpe_ratio', '?')}  "
                f"MaxDD={r.get('max_drawdown', '?')}%  "
                f"IR={r.get('information_ratio', '?')}  "
                f"有效天={r.get('valid_days', '?')}"
            )
        except Exception as e:
            logger.exception("回测 %s 失败: %s", name, e)
            results[name] = {
                "experiment": experiment,
                "factor_expr": expr,
                "direction": direction,
                "training_ic_ir": ic_ir,
                "error": str(e),
            }

    # ── 保存结果 ───────────────────────────────────────────────
    out_file = OUT_DIR / "backtest_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    # ── 汇总表 ────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  冠军因子回测汇总 | 2026-01-05 ~ 2026-05-08")
    print(f"{'=' * 70}")
    header = f"{'因子':50} {'实验':10} {'总收益':>8} {'年化':>7} {'Sharpe':>6} {'MaxDD':>7} {'胜率':>6} {'IC_IR':>7}"
    print(header)
    print("-" * 105)
    for name, r in sorted(
        results.items(), key=lambda x: x[1].get("total_return", -999), reverse=True
    ):
        expr_str = r.get("factor_expr", name)
        print(
            f"{expr_str:50} "
            f"{r.get('experiment', '?'):10} "
            f"{r.get('total_return', '?'):>7}% "
            f"{r.get('annual_return', '?'):>6}% "
            f"{r.get('sharpe_ratio', '?'):>6} "
            f"{r.get('max_drawdown', '?'):>6}% "
            f"{r.get('win_rate', '?'):>5}% "
            f"{r.get('training_ic_ir', '?')!s:>6}"
        )

    print(f"\n详细结果: {out_file}")

    # 保存 markdown 表格
    md_file = OUT_DIR / "backtest_summary.md"
    with open(md_file, "w") as f:
        f.write("# 冠军因子 2026 年回测结果\n\n")
        f.write("**回测区间**: 2026-01-05 ~ 2026-05-08 (Q1 训练 + Q2 实时)\n\n")
        f.write(
            "| 因子表达式 | 实验 | 总收益 | 年化 | Sharpe | MaxDD | 胜率 | 训练 IC_IR |\n"
        )
        f.write("|---|---|---|---|---|---|---|---|\n")
        for name, r in sorted(
            results.items(), key=lambda x: x[1].get("total_return", -999), reverse=True
        ):
            f.write(
                f"| `{r.get('factor_expr', '')}` "
                f"| {r.get('experiment', '')} "
                f"| {r.get('total_return', '?')}%"
                f"| {r.get('annual_return', '?')}% "
                f"| {r.get('sharpe_ratio', '?')} "
                f"| {r.get('max_drawdown', '?')}% "
                f"| {r.get('win_rate', '?')}% "
                f"| {r.get('training_ic_ir', '?')} |\n"
            )
    print(f"Markdown 报告: {md_file}")


if __name__ == "__main__":
    main()
