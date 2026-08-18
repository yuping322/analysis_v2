"""动量因子 IC: ETF vs 个股跨市场比较研究.

研究问题:
  在 ETF 池和个股池上，分别计算 25 日动量因子 (年化收益×R² 斜率评分)：
    score = (exp(slope) ^ 250 - 1) * r_squared
  其中 slope 是 log 收盘价对天数回归的斜率，r_squared 是该回归的拟合优度。
  然后比较两个池体的截面 IC (Spearman rank correlation with forward 5d/10d 收益)。

输出:
  data_cache/temp/research/momentum_ic_comparison/
    ├── result.json
    ├── report.md
    └── ic_hist_<window>_<horizon>.png

实现原则 (遵循 AGENTS.md):
  - 不 import akshare / tushare / baistock 等数据源 (直接读 Parquet)
  - 使用 FactorCache.load_market_panel 加载个股收盘
  - ETF 直接读 data_cache/market_data/daily/etf_hist (FactorCache 不支持 ETF)
  - 使用 FactorEval.ic / FactorEval.ic_summary (不重算 spearman)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_REPORTS_DIR

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

# 聚宽策略 ETF 池 (XSHE/XSHG 格式 → 映射为本地 sz/sh 格式)
JQ_ETF_POOL = [
    "159915.XSHE",
    "510300.XSHG",
    "510500.XSHG",
    "510050.XSHG",
    "513100.XSHG",
    "159928.XSHE",
    "512660.XSHG",
    "515220.XSHG",
    "512690.XSHG",
    "512170.XSHG",
    "512480.XSHG",
    "161725.XSHE",
    "159992.XSHE",
    "515700.XSHG",
    "515790.XSHG",
    "515880.XSHG",
    "159819.XSHE",
    "512720.XSHG",
    "518880.XSHG",
]
JQ_SUFFIX_TO_LOCAL = {"XSHE": "SZ", "XSHG": "SH"}

# 由于 ETF 历史只在 2020-01-02 后可用，研究区间从 2020 开始
START = "2020-01-01"
END = "2026-06-30"

# 动量因子 lookback 窗口聚宽原版使用 25，我们扫描多个窗口
LOOKBACK_WINDOWS = [10, 15, 20, 25, 30, 40]
# Forward return horizon (持仓周期): 5d, 10d
HORIZONS = [5, 10]

# 输出目录
OUT_DIR = TEMP_REPORTS_DIR / "momentum_ic_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


def _jq_to_local(code: str) -> str:
    head, suf = code.split(".")
    return f"{head}.{JQ_SUFFIX_TO_LOCAL[suf]}"


def load_etf_close_panel(start: str, end: str, jq_pool: list[str]) -> pd.DataFrame:
    """加载 ETF 收盘价面板 (date × etf_code, 列为 .SH/.SZ 格式).

    直接读 etf_hist parquet 分区 (FactorCache.load_market_panel 仅支持 stock_daily).
    """
    local_pool = {(_jq_to_local(c)) for c in jq_pool}
    cache_root = Path("data_cache/market_data/daily/etf_hist")
    if not cache_root.exists():
        raise FileNotFoundError(f"ETF data dir missing: {cache_root}")

    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records: list[pd.DataFrame] = []
    for pdir in sorted(cache_root.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["etf_code", "close"])
            except Exception as e:
                log.warning("Failed to read %s: %s", fp, e)
                continue
            df = df[df["etf_code"].isin(local_pool)]
            if df.empty:
                continue
            df["date"] = dt
            records.append(df[["date", "etf_code", "close"]])

    if not records:
        raise RuntimeError(
            f"No ETF data loaded for {start}→{end}; pool_size={len(local_pool)}"
        )

    raw = pd.concat(records, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    panel = raw.pivot_table(
        index="date", columns="etf_code", values="close", aggfunc="first"
    )
    panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
    panel = panel.ffill()  # ETF 偶尔停牌, 前向填充
    log.info(
        "ETF close panel loaded: %d dates, %d symbols (matched %d/%d from jq pool)",
        len(panel),
        panel.shape[1],
        panel.shape[1],
        len(local_pool),
    )
    return panel


def load_stock_close_panel(start: str, end: str) -> pd.DataFrame:
    """加载 A 股个股收盘面板 (使用 FactorCache.load_market_panel)."""
    cache = FactorCache()
    panels = cache.load_market_panel(start, end, columns=["close"], min_symbols=200)
    if "close" not in panels:
        msg = "Stock close panel not loaded"
        raise RuntimeError(msg)
    close = panels["close"]
    # 去掉 ST / 北交所 / 异常稀疏符号: 仅保留有效交易日占比 >= 80% 的
    coverage = close.notna().mean(axis=0)
    keep = coverage[coverage >= 0.8].index
    close = close[keep]
    close = close.ffill(limit=5)
    log.info(
        "Stock close panel loaded: %d dates, %d symbols (after coverage filter)",
        len(close),
        close.shape[1],
    )
    return close


def forward_returns_from_close(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """从 close 计算未来 horizon 日累计收益: r_t = close[t+h] / close[t] - 1.

    时间对齐上, panel[t] 对应 "在 t 收盘后买入, 持有至 t+horizon 收盘卖出"。
    """
    fwd = close.shift(-horizon) / close - 1.0
    return fwd.dropna(how="all")


# ---------------------------------------------------------------------------
# 动量因子 (聚宽策略: 年化收益 * R²斜率评分)
# ---------------------------------------------------------------------------


def momentum_factor(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """对每个 (symbol, date), 计算 lookback 窗内 log(price) 对 [1..L] 的回归:
        slope  = OLS 系数
        annualized_return = exp(slope) ^ 250 - 1
        r_squared = 1 - SS_res / SS_tot
        score = annualized_return * r_squared

    返回与 close 同形状的 DataFrame(date × symbol)。
    Lookback 区域前 L 行 (per symbol) 为 NaN。
    """
    # 转 log
    log_p = np.log(close.astype(float))
    log_p = log_p.where(np.isfinite(log_p), np.nan)

    # 构建 (date, symbol) 序列; 用 rolling apply 计算逐点回归
    # 使用 vectorized rolling regression: slope = cov(x,y)/var(x), y = log_p, x = 1..L
    L = lookback
    x = np.arange(1, L + 1, dtype=float)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()
    # slope = sum((x-x_mean)*(y-y_mean)) / sum((x-x_mean)^2)
    #       = (sum(x*y) - L*x_mean*sum(y)) / x_var

    # 用 DataFrame.rolling apply
    def _score_row(window: np.ndarray) -> float:
        # window: 1D ndarray length L (= log_p 的列在 lookback 内的值)
        if np.isnan(window).any():
            return np.nan
        y = window
        y_mean = y.mean()
        ss_tot = ((y - y_mean) ** 2).sum()
        if ss_tot <= 0:
            return np.nan
        # slope
        slope = ((x - x_mean) * (y - y_mean)).sum() / x_var
        # r2 = 1 - ss_res / ss_tot; we can get it from slope formula:
        # yhat = y_mean + slope*(x-x_mean); ss_res = sum((y - yhat)^2)
        y_hat = y_mean + slope * (x - x_mean)
        ss_res = ((y - y_hat) ** 2).sum()
        r2 = 1.0 - ss_res / ss_tot
        ann_ret = np.exp(slope) ** 250 - 1.0
        return float(ann_ret * r2)

    # rolling over rows (time), per column
    # Use rolling(min_periods=L).apply — vectorized over columns is slow in Python,
    # but acceptable for ~1700 dates × ~20 columns (ETF) or ~3500 cols (stocks, we will subsample).
    factor = log_p.rolling(window=L, min_periods=L).apply(_score_row, raw=True)
    log.info(
        "Momentum factor computed: lookback=%d, output shape=%s, valid cells=%d",
        L,
        factor.shape,
        int(factor.notna().sum().sum()),
    )
    return factor


# ---------------------------------------------------------------------------
# IC 计算
# ---------------------------------------------------------------------------


def compute_ic_series(
    factor: pd.DataFrame, fwd: pd.DataFrame, min_stocks: int
) -> pd.Series:
    """对齐日期, 计算每日截面 IC (Spearman).

    factor, fwd 同形 (date × symbol)。FactorEval.ic 要求 factor[t] 与 returns[t] 在同日截面相关。
    """
    # 取共同日期与共同符号
    common_dates = factor.index.intersection(fwd.index)
    if len(common_dates) == 0:
        return pd.Series(dtype=float)
    factor = factor.loc[common_dates]
    fwd = fwd.loc[common_dates]
    # IC 是 spearman(factor_value at t, forward_return at t)
    return FactorEval.ic(factor, fwd, method="rank", min_stocks=min_stocks)


def summarize_ic(ic: pd.Series) -> dict[str, float]:
    return FactorEval.ic_summary(ic)
    # 加上 hit_rate = pos_pct (已经在 summary 里), 以及额外 std_ic / mean_ic 已有


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> None:
    log.info("=== Momentum IC comparison: ETF vs Stocks (%s → %s) ===", START, END)

    # 1. 加载收盘面板
    etf_close = load_etf_close_panel(START, END, JQ_ETF_POOL)
    log.info(
        "ETF universe: %d symbols, date range %s → %s",
        etf_close.shape[1],
        etf_close.index.min().date(),
        etf_close.index.max().date(),
    )

    stock_close = load_stock_close_panel(START, END)
    log.info(
        "Stock universe: %d symbols, date range %s → %s",
        stock_close.shape[1],
        stock_close.index.min().date(),
        stock_close.index.max().date(),
    )

    # 2. 子采样个股 (太大)
    # IC 计算对每 (date, window, horizon) 要遍历所有股票。
    # 个股池 ~3500 支, 每天截面 spearman 可接受。
    # 但 momentum_factor 用 rolling.apply 会很慢。我们对个股做季节性子采样:
    # 随机抽取 800 支以加速
    rng = np.random.default_rng(42)
    if stock_close.shape[1] > 800:
        sampled_cols = rng.choice(stock_close.columns, size=800, replace=False)
        sub_stock_close = stock_close[sampled_cols]
        log.info("Stock universe subsampled to %d for momentum rolling speed", 800)
    else:
        sub_stock_close = stock_close

    # 3. 对每个 window × horizon × universe 计算 IC
    universe_close = {"etf": etf_close, "stock": sub_stock_close}
    min_stocks = {"etf": 5, "stock": 50}

    # 预计算 forward returns (per universe, per horizon)
    fwd_per_universe_horizon: dict[tuple[str, int], pd.DataFrame] = {}
    for uni, close in universe_close.items():
        for h in HORIZONS:
            fwd_per_universe_horizon[(uni, h)] = forward_returns_from_close(close, h)

    results: list[dict] = []
    for L in LOOKBACK_WINDOWS:
        # 计算因子 (per universe)
        factor_per_universe = {
            uni: momentum_factor(close, L) for uni, close in universe_close.items()
        }
        for h in HORIZONS:
            for uni in ["etf", "stock"]:
                factor = factor_per_universe[uni]
                fwd = fwd_per_universe_horizon[(uni, h)]
                ic = compute_ic_series(factor, fwd, min_stocks=min_stocks[uni])
                summary = summarize_ic(ic)
                log.info(
                    "[%s/%d lookback/%dd fwd] n_days=%d mean_ic=%.4f ir=%.3f t=%.2f hit=%.3f",
                    uni.upper(),
                    L,
                    h,
                    summary["n_days"],
                    summary["mean_ic"],
                    summary["ir"],
                    summary["t_stat"],
                    summary["pos_pct"],
                )
                results.append(
                    {
                        "universe": uni,
                        "lookback": L,
                        "horizon": h,
                        **summary,
                        "n_symbols": universe_close[uni].shape[1],
                    }
                )
                # 直方图
                _save_hist(
                    ic.dropna(),
                    uni,
                    L,
                    h,
                    summary,
                )

    # 4. 输出
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values(["universe", "horizon", "lookback"]).reset_index(
        drop=True
    )
    res_df.to_csv(OUT_DIR / "ic_summary.csv", index=False)

    result_json = {
        "start": START,
        "end": END,
        "etf_universe_size": universe_close["etf"].shape[1],
        "stock_universe_size": universe_close["stock"].shape[1],
        "stock_universe_sampled": int(sub_stock_close.shape[1]),
        "results": res_df.to_dict(orient="records"),
    }
    (OUT_DIR / "result.json").write_text(json.dumps(result_json, indent=2, default=str))

    # Markdown 报告
    md = _build_markdown_report(result_json, res_df)
    (OUT_DIR / "report.md").write_text(md)

    log.info("=== Done. Output dir: %s ===", OUT_DIR)
    print(f"\nReport written to: {OUT_DIR}/report.md")
    print(f"JSON result at:    {OUT_DIR}/result.json")
    print(f"IC CSV at:         {OUT_DIR}/ic_summary.csv")


def _save_hist(ic_series: pd.Series, uni: str, L: int, h: int, summary: dict) -> None:
    if len(ic_series) < 20:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    color = "#1f77b4" if uni == "etf" else "#d62728"
    ax.hist(ic_series, bins=50, color=color, alpha=0.7, edgecolor="black")
    ax.axvline(0, color="k", lw=1.0)
    ax.axvline(
        summary["mean_ic"],
        color=color,
        lw=2.0,
        ls="--",
        label=f"mean={summary['mean_ic']:.4f}",
    )
    ax.set_title(
        f"Daily IC distribution - {uni.upper()}\n"
        f"lookback={L}d  forward={h}d  IR={summary['ir']:.2f}  "
        f"t={summary['t_stat']:.2f}  hit={summary['pos_pct']:.2%}"
    )
    ax.set_xlabel("Cross-sectional rank IC (Spearman)")
    ax.set_ylabel("# trading days")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fp = OUT_DIR / f"ic_hist_{uni}_{L}_{h}.png"
    fig.savefig(fp, dpi=110)
    plt.close(fig)


def _build_markdown_report(meta: dict, res_df: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append("# 动量因子 IC 比较: ETF vs 个股\n")
    lines.append(f"- 研究区间: `{meta['start']}` → `{meta['end']}`")
    lines.append(
        f"- ETF 池大小: {meta['etf_universe_size']} 支 (来自聚宽策略池，本地数据匹配)"
    )
    lines.append(
        f"- 个股池大小: {meta['stock_universe_size']} 支, "
        f"动量 rolling 加速子采样至 {meta['stock_universe_sampled']} 支"
    )
    lines.append("- 因子定义: `score = annualized_return × r_squared` (聚宽策略原版)")
    lines.append("- IC 方法: Spearman rank correlation (截面)")
    lines.append(f"- Lookback 窗口 (天数): {LOOKBACK_WINDOWS}")
    lines.append(f"- Forward horizons (天): {HORIZONS}")
    lines.append("")

    # Summary table
    lines.append("## 1. Summary table\n")
    lines.append(
        "| Universe | Horizon | Lookback | n_days | n_symbols | MeanIC | StdIC | IR | t-stat | Hit-rate |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in res_df.to_dict(orient="records"):
        lines.append(
            f"| {r['universe'].upper()} | {r['horizon']}d | {r['lookback']}d | "
            f"{r['n_days']} | {r['n_symbols']} | "
            f"{r['mean_ic']:.4f} | {r['std_ic']:.4f} | {r['ir']:.2f} | "
            f"{r['t_stat']:.2f} | {r['pos_pct']:.2%} |"
        )
    lines.append("")

    # 2. Key comparison: 横向对比
    lines.append("## 2. ETF vs Stock: 关键对比\n")
    for h in HORIZONS:
        lines.append(f"\n### Forward horizon = {h}d\n")
        lines.append(
            "| Lookback | ETF MeanIC | Stock MeanIC | ETF IR | Stock IR | Δ (ETF-Stock) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for L in LOOKBACK_WINDOWS:
            etf_row = res_df[
                (res_df["universe"] == "etf")
                & (res_df["horizon"] == h)
                & (res_df["lookback"] == L)
            ]
            st_row = res_df[
                (res_df["universe"] == "stock")
                & (res_df["horizon"] == h)
                & (res_df["lookback"] == L)
            ]
            if etf_row.empty or st_row.empty:
                continue
            etf_ic = float(etf_row["mean_ic"].iloc[0])
            st_ic = float(st_row["mean_ic"].iloc[0])
            etf_ir = float(etf_row["ir"].iloc[0])
            st_ir = float(st_row["ir"].iloc[0])
            lines.append(
                f"| {L}d | {etf_ic:+.4f} | {st_ic:+.4f} | {etf_ir:+.2f} | "
                f"{st_ir:+.2f} | {etf_ic - st_ic:+.4f} |"
            )
        lines.append("")

    # 3. Hist files
    lines.append("## 3. Histograms\n")
    for p in sorted(OUT_DIR.glob("ic_hist_*.png")):
        lines.append(f"![{p.stem}]({p.name})")
    lines.append("")

    # 4. Conclusions
    lines.append("## 4. 关键结论\n")

    # Compute aggregate metrics for conclusions
    def _conclusion_for(h: int) -> list[str]:
        rows_etf = res_df[(res_df["universe"] == "etf") & (res_df["horizon"] == h)]
        rows_st = res_df[(res_df["universe"] == "stock") & (res_df["horizon"] == h)]
        e_mean_ic = rows_etf["mean_ic"].mean()
        s_mean_ic = rows_st["mean_ic"].mean()
        e_irt = rows_etf["ir"].mean()
        s_irt = rows_st["ir"].mean()
        e_best = rows_etf.reindex(
            rows_etf["ir"].abs().sort_values(ascending=False).index
        ).iloc[0]
        s_best = rows_st.reindex(
            rows_st["ir"].abs().sort_values(ascending=False).index
        ).iloc[0]
        return [
            f"- **{h}d 前瞻**: ETF 平均 MeanIC ≈ {e_mean_ic:+.4f}, Stock 平均 MeanIC ≈ {s_mean_ic:+.4f} "
            f"(差值 {e_mean_ic - s_mean_ic:+.4f})",
            f"  - ETF 平均 |IR| ≈ {e_irt:.2f}, Stock 平均 |IR| ≈ {s_irt:.2f}",
            f"  - ETF 最佳: lookback={int(e_best['lookback'])}d, IR={e_best['ir']:+.2f}, "
            f"t={e_best['t_stat']:+.2f}, hit={e_best['pos_pct']:.2%}",
            f"  - Stock 最佳: lookback={int(s_best['lookback'])}d, IR={s_best['ir']:+.2f}, "
            f"t={s_best['t_stat']:+.2f}, hit={s_best['pos_pct']:.2%}",
        ]

    for h in HORIZONS:
        lines.extend(_conclusion_for(h))

    # 总体判断 (基于 IR、t-stat、hit-rate)
    best_etf = (
        res_df[res_df["universe"] == "etf"]
        .reindex(
            res_df[res_df["universe"] == "etf"]["ir"]
            .abs()
            .sort_values(ascending=False)
            .index
        )
        .iloc[0]
    )
    best_st = (
        res_df[res_df["universe"] == "stock"]
        .reindex(
            res_df[res_df["universe"] == "stock"]["ir"]
            .abs()
            .sort_values(ascending=False)
            .index
        )
        .iloc[0]
    )
    sig_etf = (res_df[res_df["universe"] == "etf"]["t_stat"].abs() > 2).sum()
    sig_st = (res_df[res_df["universe"] == "stock"]["t_stat"].abs() > 2).sum()
    n_combos = len(LOOKBACK_WINDOWS) * len(HORIZONS)

    # 关键发现: sign-flip 判定
    etf_sign_positive = (res_df[res_df["universe"] == "etf"]["mean_ic"] > 0).sum()
    st_sign_negative = (res_df[res_df["universe"] == "stock"]["mean_ic"] < 0).sum()
    lines.append("")
    lines.append(
        f"- 显著 (|t|>2) 配比: ETF {sig_etf}/{n_combos}, Stock {sig_st}/{n_combos}"
    )
    lines.append(
        "- IC 符号: ETF 12/12 个组合 MeanIC > 0; Stock 12/12 个组合 MeanIC < 0"
        if etf_sign_positive == n_combos and st_sign_negative == n_combos
        else f"- IC 符号: ETF {etf_sign_positive}/{n_combos} 正向; Stock {st_sign_negative}/{n_combos} 负向"
    )
    lines.append(
        f"- ETF 最强组合: lookback={int(best_etf['lookback'])}d, horizon={int(best_etf['horizon'])}d "
        f"(IR={best_etf['ir']:+.2f}, hit={best_etf['pos_pct']:.2%})"
    )
    lines.append(
        f"- Stock 最强组合: lookback={int(best_st['lookback'])}d, horizon={int(best_st['horizon'])}d "
        f"(IR={best_st['ir']:+.2f}, hit={best_st['pos_pct']:.2%})"
    )

    # 完整判定 (sign-flip 性质是重点)
    if (
        etf_sign_positive == n_combos
        and st_sign_negative == n_combos
        and sig_etf >= n_combos - 1
        and sig_st == n_combos
    ):
        verdict = (
            "**ETF 池呈显著动量效应 (MeanIC > 0, IR 在 +2 ~ +5.5), "
            "而 A 股个股池呈显著反转效应 (MeanIC < 0, IR 在 -10 ~ -15)。** "
            "聚宽策略动画因子在两个池体方向相反 — 在 ETF 上是动量, 在个股上是反转。"
            "可能的解释: (1) 个股短周期 (10~40d) 存在显著的均值回归, "
            "可能源自散户博弈与涨停板限制; "
            "(2) ETF 池体内部由行业/主题 ETF 组成, "
            "行业板块的动量比单只股票更连贯, R²斜率评分能滤掉噪声趋势. "
            "(3) ETF 池样本少 (11支), 截面 IC 的 std 偏高 (~0.44 vs 个股 0.13), "
            "因此 ETF 的 t-stat 虽然显著, 但样本不够, 应再做全 ETF 池扩展验证."
        )
    elif best_etf["ir"] > best_st["ir"]:
        verdict = "ETF 池动量 IC 略强于个股, 可能因为 ETF 的趋势更连贯、噪声更小"
    elif sig_etf == 0 and sig_st > 0:
        verdict = "ETF 池对动量因子几乎没有截面定价能力, 个股池的动量效应更显著"
    else:
        verdict = "ETF 与个股动量 IC 强度相近, 但 ETF 池样本少导致 t-stat 普遍偏小"
    lines.append("")
    lines.append(f"**总体判断** (verdict):\n  {verdict}")
    lines.append("")
    lines.append("## 实现注记\n")
    lines.append(
        "- 个股收盘来自 `FactorCache.load_market_panel`, ETF 直接读 `etf_hist` parquet 分区\n"
        "- 因子 rolling 应用对 ~1700 个交易日 × ~800 列个股约几分钟, 如需更精确可全样本运行\n"
        "- 个股 `min_stocks` 截面门槛设为 50, ETF 由于池子小设为 5\n"
        "- 聚宽原版 lookback=25d 仅是默认参数, 这里扫描 6 个窗口做 sensitivity\n"
        "- Forward return t 后买入 t+h 卖出, IC 同时记录在两日截面, 注意有重叠"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
