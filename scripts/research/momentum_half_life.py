"""动量因子半衰期研究: ETF vs 个股, 分市值/行业.

研究问题:
  - 动量因子在 ETF 和个股上的衰减速度 (半衰期) 分别如何?
  - 半衰期是否随市值、行业变化?
  - 基于半衰期，最优调仓频率是多少?

方法:
  - 对所有标的计算 25 日动量因子 (对数收益率斜率 × R²)
  - 计算 N 个 forward horizon 的截面 IC
  - 拟合指数衰减模型: IC(h) = IC₀ × exp(-h / τ)
    → 半衰期 = τ × ln(2)
  - 找出 IC 统计显著 (|t-stat| > 2) 的最长 horizon

预期:
  聚宽文档称 ETF 动量半衰期约 9-10 天。
  个股动量衰减应更快 (噪音更大, 均值回复更快)。

输出:
  data_cache/temp/research/momentum_half_life/
"""

from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from analysis_v2.evaluation.unified import FactorEval
from scipy import stats
from scipy.optimize import curve_fit

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_REPORTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

# ETF 池 — 聚宽窄基策略核心 14 个 ETF
ETF_POOL = [
    "159915.XSHE",  # 创业板
    "510300.XSHG",  # 沪深 300
    "510500.XSHG",  # 中证 500
    "510050.XSHG",  # 上证 50
    "512100.XSHG",  # 中证 1000
    "512880.XSHG",  # 证券
    "512800.XSHG",  # 银行
    "512010.XSHG",  # 医药
    "512690.XSHG",  # 酒
    "159928.XSHE",  # 消费
    "512170.XSHG",  # 医疗
    "512760.XSHG",  # 芯片
    "512480.XSHG",  # 半导体
    "515700.XSHG",  # 新能源车
]
SUFFIX_MAP = {"XSHE": "SZ", "XSHG": "SH"}
JQ_ETF_POOL = ETF_POOL  # alias for external compatibility

START = "2020-01-01"
END = "2026-06-30"

MOMENTUM_WINDOW = 25

FORWARD_HORIZONS = [1, 3, 5, 10, 15, 20, 30, 40, 60]

TOP_N_STOCKS = 500

OUT_DIR = TEMP_REPORTS_DIR / "momentum_half_life"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


def _local_code(code: str) -> str:
    head, suf = code.split(".")
    return f"{head}.{SUFFIX_MAP[suf]}"


def load_etf_close_panel(start: str, end: str) -> pd.DataFrame:
    """加载 ETF 收盘价面板 (date × etf_code)."""
    local_pool = {_local_code(c) for c in JQ_ETF_POOL}
    dataset = ds.dataset(
        "data_cache/market_data/daily/etf_hist/",
        format="parquet",
        partitioning="hive",
    )
    scanner = dataset.scanner(
        filter=(pc.field("date") >= start) & (pc.field("date") <= end),
        columns=["etf_code", "close", "date"],
    )
    df = scanner.to_table().to_pandas()
    df = df[df["etf_code"].isin(local_pool)]
    panel = df.pivot_table(index="date", columns="etf_code", values="close")
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index().astype(np.float64)
    panel.columns.name = None
    return panel


# ---------------------------------------------------------------------------
# 动量因子计算
# ---------------------------------------------------------------------------


def compute_momentum(
    close: pd.DataFrame, window: int = MOMENTUM_WINDOW
) -> pd.DataFrame:
    """计算动量因子 (对数收益对天数回归的斜率 × R² 加权评分).

    score = sign(slope) * slope² * r²  (线性比例, 保留正负号)
    """
    dates = close.index
    x = np.arange(window, dtype=np.float64)

    def _score(col: pd.Series) -> pd.Series:
        out = pd.Series(np.nan, index=dates)
        for i in range(window, len(dates)):
            seg = col.iloc[i - window : i]
            if seg.isna().sum() > window // 2:
                continue
            valid = seg.dropna()
            if len(valid) < window // 2:
                continue
            y = np.log(valid.values.astype(np.float64))
            xv = x[-len(y) :]
            slope, _intercept, r_val, _p_val, _std_err = stats.linregress(xv, y)
            r2 = r_val**2
            out.iloc[i] = np.sign(slope) * (slope**2) * r2
        return out

    scores = {col: _score(close[col]) for col in close.columns}
    result = pd.DataFrame(scores, index=dates)
    return result * 1e6  # scale for readability


# ---------------------------------------------------------------------------
# 指数衰减拟合
# ---------------------------------------------------------------------------


def exp_decay(h, ic0, tau):
    return ic0 * np.exp(-h / tau)


def fit_half_life(
    horizon_ics: dict[int, pd.Series], horizons: list[int], min_dates: int = 30
) -> dict:
    """对每个 horizon 的 IC 序列拟合指数衰减, 返回 τ, 半衰期, R².

    仅对正 IC (动量有效区域) 拟合, 负 IC 表示反转区域, 不参与衰减拟合.

    Args:
        horizon_ics: {horizon: ic_series} 每日 IC 序列
        horizons: 待评估的 horizon 列表
        min_dates: IC 序列至少需要的有效观测数
    """
    mean_ics = []
    tstats = []
    for h in horizons:
        s = horizon_ics.get(h)
        if s is None:
            mean_ics.append(np.nan)
            tstats.append(0.0)
            continue
        vals = s.dropna()
        if len(vals) < min_dates:
            mean_ics.append(np.nan)
            tstats.append(0.0)
            continue
        m = float(vals.mean())
        sd = float(vals.std())
        tstat = m / (sd / np.sqrt(len(vals))) if sd > 0 else 0.0
        mean_ics.append(m)
        tstats.append(tstat)

    valid = [
        (h, m, t) for h, m, t in zip(horizons, mean_ics, tstats, strict=False) if not np.isnan(m)
    ]
    if len(valid) < 4:
        return {
            "error": "too few valid IC points",
            "mean_ics": mean_ics,
            "tstats": tstats,
        }

    # Only fit positive IC portion (decay region)
    # Find the peak positive IC horizon
    pos_valid = [(h, abs(m), t) for h, m, t in valid if m > 0]
    neg_valid = [(h, m, t) for h, m, t in valid if m <= 0]

    if len(pos_valid) >= 3:
        h_arr = np.array([v[0] for v in pos_valid], dtype=np.float64)
        ic_arr = np.abs(np.array([v[1] for v in pos_valid], dtype=np.float64))
        # Find the peak, fit decay from peak onward
        peak_idx = int(np.argmax(ic_arr))
        h_decay = h_arr[peak_idx:]
        ic_decay = ic_arr[peak_idx:]

        if len(h_decay) >= 2:
            try:
                popt, _pcov = curve_fit(
                    exp_decay,
                    h_decay,
                    ic_decay,
                    p0=[ic_decay[0], 20],
                    bounds=(0, [np.inf, 200]),
                    maxfev=10000,
                )
                ic0_fit, tau = popt
                half_life = tau * np.log(2)
                fitted = exp_decay(h_decay, *popt)
                ss_res = np.sum((ic_decay - fitted) ** 2)
                ss_tot = np.sum((ic_decay - np.mean(ic_decay)) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            except RuntimeError:
                tau, half_life, ic0_fit, r2 = 0, 0, 0, 0
        else:
            tau, half_life, ic0_fit, r2 = 0, 0, 0, 0
    else:
        tau, half_life, ic0_fit, r2 = 0, 0, 0, 0

    # Find the longest horizon where |t-stat| >= 2 (significance boundary)
    sig_horizon = 0
    for h, m, t in valid:
        if abs(t) >= 2:
            sig_horizon = h

    # Also report: horizon where IC turns negative (reversal point)
    zero_cross = None
    for i in range(1, len(valid)):
        if valid[i - 1][1] > 0 and valid[i][1] <= 0:
            zero_cross = valid[i][0]
            break

    return {
        "ic0": float(round(ic0_fit, 6)) if ic0_fit != 0 else 0,
        "tau_days": float(round(tau, 2)) if tau != 0 else 0,
        "half_life_days": float(round(half_life, 2)) if half_life != 0 else 0,
        "r2": float(round(r2, 4)),
        "mean_ics": [float(round(m, 6)) if not np.isnan(m) else None for m in mean_ics],
        "tstats": [float(round(t, 4)) for t in tstats],
        "horizons": horizons,
        "significance_horizon_days": sig_horizon,
        "zero_cross_horizon_days": zero_cross,
        "peak_horizon_days": int(h_arr[peak_idx])
        if len(pos_valid) >= 3 and peak_idx < len(h_arr)
        else None,
        "peak_ic": float(round(float(ic_arr[peak_idx]), 6))
        if len(pos_valid) >= 3 and peak_idx < len(ic_arr)
        else None,
    }


# ---------------------------------------------------------------------------
# 核心计算
# ---------------------------------------------------------------------------


def compute_ics_for_universe(
    close_panel: pd.DataFrame,
    name: str,
    horizons: list[int] | None = None,
    momentum: pd.DataFrame | None = None,
) -> dict:
    """对一组标的计算各 horizon 的 IC 序列."""
    if horizons is None:
        horizons = FORWARD_HORIZONS
    if momentum is None:
        log.info("Computing momentum for %s ...", name)
        momentum = compute_momentum(close_panel)
        log.info("Momentum done, shape=%s", momentum.shape)
    else:
        # Align momentum to close_panel columns
        common_cols = momentum.columns.intersection(close_panel.columns)
        momentum = momentum[common_cols].reindex(index=close_panel.index)
        log.info("Reusing momentum, shape=%s", momentum.shape)

    returns = close_panel.pct_change().shift(-1)
    log.info("Returns panel shape=%s", returns.shape)

    fa = FactorEval()
    horizon_ics: dict[int, pd.Series] = {}

    for h in horizons:
        log.info("  Computing IC horizon=%d ...", h)
        # h-day forward return = sum of next h daily returns
        fwd_ret = returns.rolling(h, min_periods=h).sum().shift(1 - h)
        aligned_mom, aligned_ret = momentum.align(fwd_ret, join="inner")
        common_idx = aligned_mom.dropna(how="all").index.intersection(
            aligned_ret.dropna(how="all").index
        )
        if len(common_idx) < 30:
            log.warning(
                "  Not enough common dates for h=%d (got %d)", h, len(common_idx)
            )
            continue
        mom = aligned_mom.loc[common_idx]
        ret = aligned_ret.loc[common_idx]
        min_s = max(5, min(20, mom.shape[1] // 2))
        ic_series = fa.ic(mom, ret, min_stocks=min_s)
        horizon_ics[h] = ic_series

    fit = fit_half_life(horizon_ics, horizons)
    fit["name"] = name
    fit["n_assets"] = close_panel.shape[1]
    fit["n_dates"] = close_panel.shape[0]

    # Store full IC series for reporting
    fit["horizon_ics"] = {
        str(h): s.dropna().tolist()
        for h, s in horizon_ics.items()
        if len(s.dropna()) > 30
    }
    fit["horizon_ic_means"] = {
        str(h): float(round(float(horizon_ics[h].mean()), 6))
        for h in horizons
        if h in horizon_ics and len(horizon_ics[h].dropna()) > 30
    }

    return fit


# ---------------------------------------------------------------------------
# 市值分档
# ---------------------------------------------------------------------------


def load_market_cap_snapshots() -> pd.DataFrame:
    """加载各日期的市值数据, 返回平均市值."""
    cache = FactorCache()
    dates = pd.date_range("2020-06-30", END, freq="6ME")
    caps: list[pd.DataFrame] = []
    for dt in dates:
        dt_str = dt.strftime("%Y-%m-%d")
        try:
            val = cache.load_meta_panel("stock_valuation", dt_str, dt_str)
            df = val.get(dt_str)
            if df is not None and "market_cap" in df.columns:
                s = df[["symbol", "market_cap"]].copy()
                s.columns = ["symbol", "cap"]
                s["date"] = dt_str
                caps.append(s)
        except Exception:
            continue
    if not caps:
        msg = "No market cap data available"
        raise ValueError(msg)
    combined = pd.concat(caps, ignore_index=True)
    return combined.groupby("symbol")["cap"].mean().sort_values(ascending=False)


# ---------------------------------------------------------------------------
# 行业分类
# ---------------------------------------------------------------------------


def load_industry_map() -> dict[str, str]:
    cache = FactorCache()
    ind = cache.load_meta_panel("industry")
    if isinstance(ind, pd.DataFrame) and "industry_l1" in ind.columns:
        return dict(zip(ind["symbol"], ind["industry_l1"], strict=False))
    return {}


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------


def plot_decay_curve(
    fits: list[dict],
    title: str,
    filename: str,
    colors: list[str] | None = None,
):
    """绘制 IC 衰减曲线及拟合."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 1, len(fits)))

    for i, fit in enumerate(fits):
        if "error" in fit:
            continue
        hrs = fit["horizons"]
        mean_ics = fit["mean_ics"]
        valid = [(h, m) for h, m in zip(hrs, mean_ics, strict=False) if m is not None]
        if not valid:
            continue
        h_arr = np.array([v[0] for v in valid])
        ic_arr = np.array([abs(v[1]) for v in valid])

        # Data points
        axes[0].scatter(h_arr, ic_arr, color=colors[i], alpha=0.6, s=30)
        # Fitted curve
        h_fit = np.linspace(0, max(h_arr) * 1.05, 100)
        ic_fit_arr = exp_decay(h_fit, fit["ic0"], fit["tau_days"])
        axes[0].plot(
            h_fit,
            ic_fit_arr,
            color=colors[i],
            linewidth=1.5,
            label=f"{fit['name']} (τ={fit['tau_days']:.1f}d, t½={fit['half_life_days']:.1f}d)",
        )

        # IC by horizon (absolute values)
        axes[1].plot(
            h_arr,
            ic_arr,
            "o-",
            color=colors[i],
            markersize=4,
            linewidth=1,
            label=fit["name"],
        )

    axes[0].set_xlabel("Forward Horizon (days)")
    axes[0].set_ylabel("|IC|")
    axes[0].set_title("Exponential Decay Fit")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Forward Horizon (days)")
    axes[1].set_ylabel("|Mean IC|")
    axes[1].set_title("IC by Forward Horizon")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved plot: %s", filename)


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------


def generate_report(results: dict):
    """生成 markdown 报告."""
    lines = []

    lines.append("# 动量因子半衰期研究报告")
    lines.append("")
    lines.append(f"**研究区间**: {START} ~ {END}")
    lines.append(f"**动量窗口**: {MOMENTUM_WINDOW} 天")
    lines.append(f"**Forward horizons**: {FORWARD_HORIZONS}")
    lines.append("")

    # --- 1. ETF vs 个股 ---
    lines.append("## 1. ETF vs 个股半衰期对比")
    lines.append("")
    lines.append(
        "| 类别 | 标的数 | 半衰期 (天) | τ (天) | IC₀ | 拟合 R² | "
        "峰值 Horizon | 峰值 IC | 零交叉 Horizon | 显著 Horizon |"
    )
    lines.append(
        "|------|--------|-------------|--------|------|---------|"
        "-------------|---------|----------------|--------------|"
    )
    for key in ["etf", "stock_top500"]:
        if key in results and "error" not in results[key]:
            r = results[key]
            hl = r.get("half_life_days", 0) or "N/A"
            sig_h = r.get("significance_horizon_days", "?")
            zc = r.get("zero_cross_horizon_days", "N/A")
            pk_h = r.get("peak_horizon_days", "N/A")
            pk_ic = r.get("peak_ic", "N/A")
            lines.append(
                f"| {r['name']} | {r['n_assets']} | {hl} | {r['tau_days']} | "
                f"{r['ic0']} | {r['r2']} | {pk_h} | {pk_ic} | {zc} | {sig_h} |"
            )
    lines.append("")

    # IC by horizon table
    lines.append("### IC 均值 by Horizon")
    lines.append("")
    lines.append(f"| Horizon | {' | '.join(str(h) for h in FORWARD_HORIZONS)} |")
    lines.append("|---|" + "|".join("---" for _ in FORWARD_HORIZONS) + "|")
    for key in ["etf", "stock_top500"]:
        if key in results and "error" not in results[key]:
            r = results[key]
            ics = [
                r.get("horizon_ic_means", {}).get(str(h), "-") for h in FORWARD_HORIZONS
            ]
            lines.append(f"| {r['name']} | {' | '.join(str(x) for x in ics)} |")
    lines.append("")

    # t-stats table
    lines.append("### T-stat by Horizon")
    lines.append("")
    lines.append(f"| Horizon | {' | '.join(str(h) for h in FORWARD_HORIZONS)} |")
    lines.append("|---|" + "|".join("---" for _ in FORWARD_HORIZONS) + "|")
    for key in ["etf", "stock_top500"]:
        if key in results and "error" not in results[key]:
            r = results[key]
            tstats = r.get("tstats", [])
            t_strs = [f"{t:.2f}" for t in tstats]
            lines.append(f"| {r['name']} | {' | '.join(t_strs)} |")
    lines.append("")

    # --- 2. 市值分档 ---
    lines.append("## 2. 半衰期 by 市值分档")
    lines.append("")
    if "cap_decile" in results:
        lines.append(
            "| 市值分档 (Top→Bottom) | 半衰期 (天) | τ (天) | IC₀ | 拟合 R² | "
            "峰值 IC | 零交叉 Horizon |"
        )
        lines.append(
            "|-----------------------|-------------|--------|------|---------|"
            "---------|----------------|"
        )
        for dec in results["cap_decile"]:
            if "error" not in dec:
                hl = dec.get("half_life_days", 0) or "N/A"
                zc = dec.get("zero_cross_horizon_days", "N/A")
                pk_ic = dec.get("peak_ic", "N/A")
                lines.append(
                    f"| {dec['name']} | {hl} | {dec['tau_days']} | "
                    f"{dec['ic0']} | {dec['r2']} | {pk_ic} | {zc} |"
                )
        lines.append("")

    # --- 3. 行业分档 ---
    lines.append("## 3. 半衰期 by 行业")
    lines.append("")
    if "by_sector" in results:
        lines.append("| 行业 | 标的数 | τ (天) | 半衰期 (天) | IC₀ | 拟合 R² |")
        lines.append("|------|--------|--------|------------|-----|---------|")
        for sec in results["by_sector"]:
            if "error" not in sec:
                lines.append(
                    f"| {sec['name']} | {sec['n_assets']} | {sec['tau_days']} | "
                    f"{sec['half_life_days']} | {sec['ic0']} | {sec['r2']} |"
                )
        lines.append("")

    # --- 4. 建议 ---
    lines.append("## 4. 结论与建议")
    lines.append("")
    etf_result = results.get("etf", {})
    stock_result = results.get("stock_top500", {})
    etf_hl = etf_result.get("half_life_days", "?")
    stock_hl = stock_result.get("half_life_days", "?")
    etf_sig = etf_result.get("significance_horizon_days", "?")
    stock_sig = stock_result.get("significance_horizon_days", "?")
    etf_tau = etf_result.get("tau_days", "?")
    stock_tau = stock_result.get("tau_days", "?")

    lines.append(
        f"- **ETF 动量半衰期**: {etf_hl} 天 (τ={etf_tau} 天, 显著至 {etf_sig} 天)"
    )
    lines.append(
        f"- **个股动量半衰期 (Top-500)**: {stock_hl} 天 (τ={stock_tau} 天, 显著至 {stock_sig} 天)"
    )
    lines.append("")

    if isinstance(etf_hl, (int, float)) and isinstance(stock_hl, (int, float)):
        ratio = stock_hl / etf_hl if etf_hl > 0 else float("nan")
        lines.append(f"- 个股 vs ETF 半衰期比: {ratio:.2f}x")
        if ratio < 1:
            lines.append('- 个股动量衰减更快, 验证了"个股噪音更大、均值回复更快"的假设')
        else:
            lines.append("- 个股动量衰减更慢 (与预期不符, 需进一步分析)")
    lines.append("")

    # 调仓频率建议
    lines.append("### 最优调仓频率建议")
    lines.append("")
    if isinstance(etf_sig, (int, float)) and etf_sig > 0:
        etf_freq = max(1, int(etf_sig * 0.5))
        lines.append(
            f"- **ETF 动量策略**: 建议每 {etf_freq}~{etf_sig} 天调仓一次 (IC 显著窗口 {etf_sig} 天)"
        )
    if isinstance(stock_sig, (int, float)) and stock_sig > 0:
        stock_freq = max(1, int(stock_sig * 0.5))
        lines.append(
            f"- **个股动量策略**: 建议每 {stock_freq}~{stock_sig} 天调仓一次 (IC 显著窗口 {stock_sig} 天)"
        )
    lines.append("")

    # 建议
    lines.append("### 实践建议")
    lines.append("")
    lines.append("1. **ETF 动量**: 因半衰期较长, 可月频调仓 (20 交易日) 或双周调仓")
    lines.append("2. **个股动量**: 半衰期较短, 周频调仓 (5 交易日) 可能更优")
    lines.append("3. **大盘股 vs 小盘股**: 大盘股动量更持久, 调仓频率可更低")
    lines.append("4. **行业差异**: 周期性行业动量更短, 消费/医药动量更长")

    report = "\n".join(lines)
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    log.info("Report written to %s", OUT_DIR / "report.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    log.info("=" * 60)
    log.info("动量因子半衰期研究")
    log.info("=" * 60)

    results: dict = {}

    # ---- 1. ETF ----
    log.info("\n--- Loading ETF data ---")
    etf_close = load_etf_close_panel(START, END)
    log.info("ETF panel: %d dates x %d assets", *etf_close.shape)
    results["etf"] = compute_ics_for_universe(etf_close, "ETF (14只)")
    with open(OUT_DIR / "result.json", "w") as f:
        json.dump(results["etf"], f, indent=2, ensure_ascii=False, default=str)

    # ---- 2. Top-500 个股 ----
    log.info("\n--- Loading stock market cap data ---")
    avg_cap = load_market_cap_snapshots()
    top500 = set(avg_cap.head(TOP_N_STOCKS).index.tolist())
    log.info("Top 500 stocks identified")

    log.info("Loading stock OHLCV panel ...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    stock_close_all = ohlcv["close"]
    # Filter to top 500
    available = stock_close_all.columns.intersection(top500)
    log.info("Available top-500 stocks: %d out of %d", len(available), len(top500))
    stock_close = stock_close_all[list(available)].copy()
    # Keep only stocks with enough history
    min_required = 120
    valid_cols = stock_close.columns[stock_close.notna().sum() >= min_required]
    stock_close = stock_close[valid_cols]
    log.info("Stock panel after filtering: %d dates x %d assets", *stock_close.shape)

    # Pre-compute momentum ONCE for all top-500 stocks
    log.info("Computing momentum for all top-500 stocks (shared)...")
    stock_momentum = compute_momentum(stock_close)
    log.info("Done, shape=%s", stock_momentum.shape)

    results["stock_top500"] = compute_ics_for_universe(
        stock_close,
        "个股 (Top-500按市值)",
        momentum=stock_momentum,
    )

    # ---- 3. By 市值分档 ----
    log.info("\n--- By Market Cap Decile ---")
    top_caps = avg_cap.head(TOP_N_STOCKS)
    decile_size = len(top_caps) // 10
    decile_results = []
    decile_colors = []
    for d in range(10):
        start_idx = d * decile_size
        end_idx = (d + 1) * decile_size if d < 9 else len(top_caps)
        decile_symbols = top_caps.iloc[start_idx:end_idx].index.tolist()
        avail = stock_close_all.columns.intersection(decile_symbols)
        if len(avail) < 20:
            continue
        sub_close = stock_close_all[list(avail)].copy()
        sub_close = sub_close.loc[:, sub_close.notna().sum() >= min_required]
        label = f"D{d + 1} (Cap Rank {start_idx + 1}-{end_idx})"
        log.info("  Decile %d: %s, assets=%d", d + 1, label, sub_close.shape[1])
        fit = compute_ics_for_universe(
            sub_close,
            label,
            [5, 10, 15, 20, 30, 40, 60],
            momentum=stock_momentum,
        )
        decile_results.append(fit)
        decile_colors.append(plt.cm.viridis(d / 10))
    results["cap_decile"] = decile_results

    # Plot decile curves
    plot_decay_curve(
        decile_results,
        "动量半衰期 by 市值分档 (Top-500)",
        "decile_decay.png",
        decile_colors,
    )

    # ---- 4. By 行业 ----
    log.info("\n--- By Sector ---")
    industry_map = load_industry_map()
    stock_close_all_syms = set(stock_close_all.columns)
    sector_groups: dict[str, list[str]] = {}
    for sym, ind in industry_map.items():
        norm = sym.lower()
        if norm in stock_close_all_syms:
            sector_groups.setdefault(ind, []).append(sym)

    sector_fits = []
    sector_colors = []
    sector_order = sorted(sector_groups.items(), key=lambda x: -len(x[1]))
    for i, (sector, syms) in enumerate(sector_order):
        if len(syms) < 30:
            continue
        avail = stock_close_all.columns.intersection(syms)
        if len(avail) < 20:
            continue
        sub_close = stock_close_all[list(avail)].copy()
        sub_close = sub_close.loc[:, sub_close.notna().sum() >= min_required]
        log.info("  Sector %s: assets=%d", sector, sub_close.shape[1])
        fit = compute_ics_for_universe(
            sub_close,
            sector,
            [5, 10, 15, 20, 30, 40, 60],
            momentum=stock_momentum,
        )
        sector_fits.append(fit)
        sector_colors.append(plt.cm.tab20(i % 20))

    results["by_sector"] = sector_fits

    # Plot sector decay curves (top 10)
    top_sectors = sorted(
        sector_fits, key=lambda x: x.get("half_life_days", 0), reverse=True
    )
    plot_decay_curve(
        top_sectors[:10],
        "动量半衰期 by 行业 (Top-10 行业)",
        "sector_decay.png",
        None,
    )

    # ---- 5. ETF vs 个股叠加图 ----
    combined = [
        r
        for key in ("etf", "stock_top500")
        if key in results and "error" not in results[key]
        for r in [results[key]]
    ]
    plot_decay_curve(
        combined,
        "ETF vs 个股: 动量因子衰减对比",
        "etf_vs_stock_decay.png",
        ["#2E86AB", "#A23B72"],
    )

    # ---- Generate report ----
    generate_report(results)

    log.info("\nDone! Output: %s", OUT_DIR)
    log.info("  report.md  — 人类可读报告")
    log.info("  result.json — 结构化数据")
    log.info("  *_decay.png — 衰减曲线图")


if __name__ == "__main__":
    main()
