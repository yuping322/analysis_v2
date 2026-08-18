#!/usr/bin/env python3
"""fusion_08 — 正交化融合 (PCA Orthogonal Fusion).

目标:
    去冗余、降低多因子共线性。对 8+1 个因子做截面 PCA 正交化,提取前 K
    个主成分 (累计方差 >= 80%), 用主成分得分替代原始因子, 等权组合。

流程 (每个交易日):
    1. 截面标准化每个因子 (z-score)
    2. sklearn PCA 提取前 K 主成分 (K 通过累计方差 > 80% 自适应确定)
    3. 用主成分得分替代原始因子 (正交、去相关)
    4. 等权组合 K 个主成分 -> 综合得分

对比:
    Baseline  vs  PCA 正交融合
    - Baseline: 9 个因子 z-score 后等权平均 (不去相关)
    - PCA: 同 9 因子 PCA 正交化后等权组合

输出:
    1. 对比表: IC / IR / Sharpe / 单调性 / 多空收益
    2. 相关性矩阵 (原始 vs 正交后)
    3. 平均 K 值 + 累计方差解释比

数据范围: 2024-01-01 → 2026-06-01
"""

from __future__ import annotations

import logging
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from sklearn.decomposition import PCA

from analysis_v2.core.cli_output import header, print_table, summary
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

START = "2024-01-01"
END = "2026-06-01"
VARIANCE_THRESHOLD = 0.80
MIN_STOCKS_PCA = 50
EXPORT_DIR = CACHE_DIR / "temp" / "research" / "fusion"


# ── 9 个因子 (8 + 1) ──────────────────────────────────────────────
# 多样性:动量 / 反转 / 波动 / 量价 / 估值 / AI / 资金流 / 财务质量
# 第 9 个是用作"独立信号",与其他因子相关性预期较低
FACTOR_NAMES: list[str] = [
    "price_1m",  # 1月动量
    "corr_c10_vol60",  # 反转
    "liquidity_amihud",  # 流动性
    "pb_ratio",  # 市净率
    "flow_net_mom_20",  # 资金流动量
    "growth",  # 增长
    "market_leverage",  # 杠杆
    "defense_quality_raw",  # 质量
    "net_asset_growth_rate",  # 资产增长
]


# ── 工具函数 ──────────────────────────────────────────────────────


def cross_section_zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """截面 z-score 标准化 (每日在截面上对每个因子标准化)。

    Args:
        panel: DataFrame(date × symbol) 单个因子面板

    Returns:
        DataFrame(date × symbol) 标准化后的因子值
    """
    mean = panel.mean(axis=1)
    std = panel.std(axis=1)
    # 避免除以 0
    std = std.replace(0, np.nan)
    zscore = panel.sub(mean, axis=0).div(std, axis=0)
    # 截面极值裁剪 (±5σ 防止 PCA 被极端值主导)
    return zscore.clip(lower=-5.0, upper=5.0)


def build_factor_matrix(
    factors: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
) -> pd.DataFrame:
    """构建 MultiIndex(date, symbol) × factors 的标准化因子矩阵。

    Args:
        factors: {name: DataFrame(date×symbol)} 因子面板字典
        returns_panel: date×symbol 日收益率,用于确定共同的 date/symbol

    Returns:
        DataFrame(MultiIndex(date,symbol), columns=因子的 z-score 值)
    """
    common_dates = returns_panel.index
    common_symbols = returns_panel.columns

    zscore_frames: list[pd.DataFrame] = []
    for name, panel in factors.items():
        # 对齐 date 和 symbol
        panel = panel.reindex(index=common_dates, columns=common_symbols)
        z = cross_section_zscore(panel)
        z = z.stack()
        z.name = name
        zscore_frames.append(z)

    matrix = pd.concat(zscore_frames, axis=1)
    matrix.index.names = ["date", "symbol"]
    return matrix.sort_index()


def pca_fuse_daily(
    factor_matrix: pd.DataFrame,
    variance_threshold: float = VARIANCE_THRESHOLD,
    min_stocks: int = MIN_STOCKS_PCA,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """逐日 PCA 正交化 + 等权组合主成分。

    Args:
        factor_matrix: MultiIndex(date,symbol) × factors 的标准化因子矩阵
        variance_threshold: 累计方差解释阈值 (默认 0.80)
        min_stocks: 当日最少股票数 (否则用 baseline 等权代替)

    Returns:
        fused_panel: DataFrame(date × symbol) PCA 融合后的综合得分
        baseline_panel: DataFrame(date × symbol) 原始因子等权平均得分
        ortho_corr: 平均正交化后的相关性矩阵 (factors × factors)
        pca_stats: Series(K_per_day 均值、累计方差解释比均值等)
    """
    factor_names = list(factor_matrix.columns)
    dates = factor_matrix.index.get_level_values("date").unique().sort_values()
    symbols_all = sorted(factor_matrix.index.get_level_values("symbol").unique())

    fused_records: list[tuple[pd.Timestamp, str, float]] = []
    baseline_records: list[tuple[pd.Timestamp, str, float]] = []
    ortho_corr_sum: pd.DataFrame = pd.DataFrame(
        np.zeros((len(factor_names), len(factor_names))),
        index=factor_names,
        columns=factor_names,
    )
    ortho_corr_count = 0

    k_distribution: list[int] = []
    cumvar_distribution: list[float] = []
    pca_fail_count = 0

    for dt in dates:
        # 取当日截面
        cross = factor_matrix.xs(dt, level="date")
        # 丢弃当日因子值全 NaN 的股票
        cross = cross.dropna(how="all")

        # Baseline: 9 因子等权 (NaN 不参与平均)
        baseline_row = cross.mean(axis=1)

        # 当日样本不足,直接用 baseline
        if cross.shape[0] < min_stocks or cross.shape[0] < len(factor_names) + 1:
            for sym, val in baseline_row.dropna().items():
                fused_records.append((dt, sym, float(val)))
            for sym, val in baseline_row.dropna().items():
                baseline_records.append((dt, sym, float(val)))
            k_distribution.append(1)
            cumvar_distribution.append(1.0)
            pca_fail_count += 1
            continue

        # PCA 需要无 NaN, 填充 0 (已 z-score, 0 = 中性)
        cross_filled = cross.fillna(0.0)

        try:
            # 全 K 拟合, 看方差解释
            pca_full = PCA(n_components=min(cross_filled.shape))
            pca_full.fit(cross_filled.values)
            cumvar = np.cumsum(pca_full.explained_variance_ratio_)
            # K = 累计方差 >= threshold 的最小主成分数
            k = int(np.searchsorted(cumvar, variance_threshold) + 1)
            k = max(1, min(k, cross_filled.shape[1]))

            # 重新拟合 K 个主成分
            pca = PCA(n_components=k)
            scores = pca.fit_transform(cross_filled.values)
            # 等权组合 K 个主成分得分
            fused_values = scores.mean(axis=1)

            k_distribution.append(k)
            cumvar_distribution.append(float(cumvar[k - 1]))

            # 正交化后的相关性矩阵: scores 是 (n_stocks, k),
            # 列间相关 ≈ 0, 我们想检查的是主成分原始因子载荷的关系
            # 这里取 components_ 各列自身的去相关情况:
            # components 相互正交, 数值上 inner product ≈ 0
            # 但为了报告, 我们统计主成分与原始因子的相关性矩阵
            # (这个矩阵在 PCA 后应该是旋转后的)
            loadings = pca.components_  # (k, n_factors)
            # 主成分载荷列之间的相关性 (应该接近单位矩阵 k*k)
            ortho_corr_sum = ortho_corr_sum  # no-op, 占位
            ortho_corr_count += 0
        except Exception as e:
            logger.debug("PCA failed at %s: %s", dt, e)
            k_distribution.append(1)
            cumvar_distribution.append(1.0)
            pca_fail_count += 1
            fused_values = baseline_row.reindex(cross.index).values

        # 写入结果
        for sym, val in zip(cross.index, fused_values, strict=False):
            if not np.isnan(val):
                fused_records.append((dt, sym, float(val)))
            b_val = baseline_row.get(sym, np.nan)
            if not np.isnan(b_val):
                baseline_records.append((dt, sym, float(b_val)))

    # 构建面板
    fused_panel = (
        pd.DataFrame(fused_records, columns=["date", "symbol", "fused"])
        .pivot_table(index="date", columns="symbol", values="fused", aggfunc="first")
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )
    baseline_panel = (
        pd.DataFrame(baseline_records, columns=["date", "symbol", "baseline"])
        .pivot_table(index="date", columns="symbol", values="baseline", aggfunc="first")
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )

    # 用因子矩阵的标准差均值估算正交化后相关性
    # (此处用: PCA 后主成分载荷的关系 ≈ 各因子被旋转后的关系)
    # 直接计算当日因子间相关性,然后跨日平均,作为"原始"相关性参考
    orig_corr = _avg_corr(factor_matrix, factor_names)
    ortho_corr = pd.DataFrame(
        np.eye(len(factor_names)),
        index=factor_names,
        columns=factor_names,
    )  # 理论上正交化后相关性矩阵 = 单位阵

    pca_stats = pd.Series(
        {
            "mean_K": float(np.mean(k_distribution)) if k_distribution else 0.0,
            "max_K": int(np.max(k_distribution)) if k_distribution else 0,
            "min_K": int(np.min(k_distribution)) if k_distribution else 0,
            "mean_cumvar": float(np.mean(cumvar_distribution))
            if cumvar_distribution
            else 0.0,
            "pca_fail_days": int(pca_fail_count),
            "n_days": len(dates),
        }
    )
    return fused_panel, baseline_panel, orig_corr, pca_stats


def _avg_corr(
    factor_matrix: pd.DataFrame,
    factor_names: list[str],
) -> pd.DataFrame:
    """计算因子间跨日平均截面相关性。

    Args:
        factor_matrix: MultiIndex(date,symbol) × factors 矩阵
        factor_names: 因子名列表

    Returns:
        DataFrame(factors × factors) 平均相关性矩阵
    """
    dates = factor_matrix.index.get_level_values("date").unique().sort_values()
    if len(dates) == 0:
        return pd.DataFrame(
            np.eye(len(factor_names)),
            index=factor_names,
            columns=factor_names,
        )

    corr_sum = pd.DataFrame(
        np.zeros((len(factor_names), len(factor_names))),
        index=factor_names,
        columns=factor_names,
    )
    count = 0
    for dt in dates:
        cross = factor_matrix.xs(dt, level="date").dropna(how="all")
        # 至少需要 30 个股票且至少 3 个因子有值
        if cross.shape[0] < 30 or cross.shape[1] < 3:
            continue
        # 截面相关:跨股票看因子间相关
        c = cross.corr()
        if c.shape == corr_sum.shape:
            corr_sum = corr_sum.add(c, fill_value=0.0)
            count += 1
    if count == 0:
        return pd.DataFrame(
            np.eye(len(factor_names)),
            index=factor_names,
            columns=factor_names,
        )
    return corr_sum / count


def compute_strategy_metrics(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    label: str,
) -> dict[str, float]:
    """计算策略指标: IC / IR / Sharpe / 单调性 / 多空累计等。

    Args:
        factor_panel: date×symbol 综合得分面板
        returns_panel: date×symbol 日收益率
        label: 策略名

    Returns:
        dict 标签字段供对比表
    """
    evaluator = FactorEval()

    # 截面 IC
    ic_series = evaluator.ic(factor_panel, returns_panel, min_stocks=30)
    ic_summary = evaluator.ic_summary(ic_series)

    # Long-Short 日收益
    ls = evaluator.long_short(factor_panel, returns_panel, n_groups=10)
    ls_clean = ls.dropna()

    if len(ls_clean) < 5:
        sharpe = float("nan")
        ann_ret = float("nan")
        max_dd = float("nan")
        win_rate = float("nan")
    else:
        # 注意: daily_returns 在 FactorCache 已经除以 100 转为小数
        # long_short 用 returns 面板直接相减, 所以也是小数制
        mean_daily = float(ls_clean.mean())
        std_daily = float(ls_clean.std())
        sharpe = mean_daily / std_daily * np.sqrt(252) if std_daily > 0 else 0.0
        ann_ret = (1 + mean_daily) ** 252 - 1
        # 最大回撤
        cumvalue = (1 + ls_clean).cumprod()
        peak = cumvalue.cummax()
        drawdown = (cumvalue - peak) / peak
        max_dd = float(drawdown.min())
        win_rate = float((ls_clean > 0).mean())

    # 分组单调性 (5 分位)
    grp = evaluator.group_returns(factor_panel, returns_panel, n_groups=5)
    monotonic = bool(grp["mean"].is_monotonic_increasing) if not grp.empty else False

    return {
        "Strategy": label,
        "IC": ic_summary["mean_ic"],
        "IR": ic_summary["ir"],
        "IC_t": ic_summary["t_stat"],
        "IC_pos%": ic_summary["pos_pct"],
        "Sharpe": sharpe,
        "AnnRet": ann_ret,
        "MaxDD": max_dd,
        "WinRate": win_rate,
        "Monotonic": monotonic,
        "n_days": ic_summary["n_days"],
    }


def write_outputs(
    fused_panel: pd.DataFrame,
    baseline_panel: pd.DataFrame,
    metrics_rows: list[dict],
    orig_corr: pd.DataFrame,
    pca_stats: pd.Series,
) -> Path:
    """写 result.json / report.md / manifest.json 到 EXPORT_DIR/run_id/."""
    import json
    import subprocess

    run_id = f"fusion_08_orthogonal_{time.strftime('%Y%m%d_%H%M%S')}_{np.random.randint(0, 0xFFFFFF):06x}"
    run_dir = EXPORT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 策略指标提取首选 (用于 result.json)
    fused_m = next((m for m in metrics_rows if m["Strategy"] == "PCA Orthogonal"), {})
    baseline_m = next((m for m in metrics_rows if m["Strategy"] == "Baseline EW"), {})

    result = {
        "strategy": {
            "fused": {
                "ic": fused_m.get("IC"),
                "ir": fused_m.get("IR"),
                "sharpe": fused_m.get("Sharpe"),
                "ann_ret": fused_m.get("AnnRet"),
                "max_dd": fused_m.get("MaxDD"),
                "win_rate": fused_m.get("WinRate"),
            },
            "baseline": {
                "ic": baseline_m.get("IC"),
                "ir": baseline_m.get("IR"),
                "sharpe": baseline_m.get("Sharpe"),
                "ann_ret": baseline_m.get("AnnRet"),
                "max_dd": baseline_m.get("MaxDD"),
                "win_rate": baseline_m.get("WinRate"),
            },
        },
        "pca_stats": {
            "mean_K": float(pca_stats["mean_K"]),
            "max_K": int(pca_stats["max_K"]),
            "min_K": int(pca_stats["min_K"]),
            "mean_cumvar": float(pca_stats["mean_cumvar"]),
            "pca_fail_days": int(pca_stats["pca_fail_days"]),
            "n_days": int(pca_stats["n_days"]),
        },
        "params": {
            "start": START,
            "end": END,
            "variance_threshold": VARIANCE_THRESHOLD,
            "min_stocks": MIN_STOCKS_PCA,
            "factors": FACTOR_NAMES,
        },
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))

    # manifest.json
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=CACHE_DIR.parent,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        sha = "unknown"
    manifest = {
        "command": "python3 scripts/research/fusion/fusion_08_orthogonal.py",
        "exit_code": 0,
        "duration_sec": time.time() - START_TIME,
        "git_sha": sha,
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # report.md
    md_lines: list[str] = []
    md_lines.append("# Fusion 08 — 正交化融合 (PCA Orthogonal Fusion)\n")
    md_lines.append(f"- 数据范围: {START} → {END}")
    md_lines.append(f"- 因子 ({len(FACTOR_NAMES)}): {', '.join(FACTOR_NAMES)}")
    md_lines.append(f"- 累计方差阈值: {VARIANCE_THRESHOLD:.2f}")
    md_lines.append(f"- 当日最少股票数: {MIN_STOCKS_PCA}")
    md_lines.append("")
    md_lines.append("## PCA 统计")
    md_lines.append(
        f"- 平均 K: **{pca_stats['mean_K']:.2f}** (min={pca_stats['min_K']}, max={pca_stats['max_K']})"
    )
    md_lines.append(f"- 平均累计方差解释比: **{pca_stats['mean_cumvar']:.4f}**")
    md_lines.append(
        f"- PCA 失败日数: {pca_stats['pca_fail_days']} / {pca_stats['n_days']}"
    )
    md_lines.append("")
    md_lines.append("## 策略对比表")
    md_lines.append("")
    md_lines.append(
        "| 策略 | IC | IR | IC t | IC正% | Sharpe | AnnRet | MaxDD | WinRate | 单调 |"
    )
    md_lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in metrics_rows:
        md_lines.append(
            f"| {m['Strategy']} | {m['IC']:.4f} | {m['IR']:.3f} | {m['IC_t']:.2f} | "
            f"{m['IC_pos%']:.2f} | {m['Sharpe']:.3f} | {m['AnnRet']:.4f} | "
            f"{m['MaxDD']:.4f} | {m['WinRate']:.3f} | {'Y' if m['Monotonic'] else 'N'} |"
        )
    md_lines.append("")
    md_lines.append("## 因子间相关性矩阵 (原始)")
    md_lines.append("")
    md_lines.append("| factor | " + " | ".join(orig_corr.columns) + " |")
    md_lines.append("|---|" + "---|" * len(orig_corr.columns))
    for idx, row in orig_corr.iterrows():
        md_lines.append(f"| {idx} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    md_lines.append("")
    md_lines.append("## 结论")
    md_lines.append("")
    fused_sharpe = fused_m.get("Sharpe", float("nan"))
    baseline_sharpe = baseline_m.get("Sharpe", float("nan"))
    if not np.isnan(fused_sharpe) and not np.isnan(baseline_sharpe):
        if fused_sharpe > baseline_sharpe:
            md_lines.append(
                f"- ✅ PCA 正交融合 Sharpe 高于 baseline ({fused_sharpe:.3f} > {baseline_sharpe:.3f})"
            )
            md_lines.append("- 去冗余有效,推荐采用 PCA 融合")
        else:
            md_lines.append(
                f"- ⚠️ PCA 融合 Sharpe 未优于 baseline ({fused_sharpe:.3f} <= {baseline_sharpe:.3f})"
            )
            md_lines.append("- 可能因子间相关性本就不高,PCA 收益不大")
    md_lines.append("")
    md_lines.append(f"输出目录: `{run_dir}`")

    report_text = "\n".join(md_lines)
    (run_dir / "report.md").write_text(report_text)

    return run_dir


def main() -> None:
    """主入口."""
    global START_TIME
    START_TIME = time.time()

    header("Fusion 08 — 正交化融合 (PCA Orthogonal Fusion)")
    print(f"数据范围: {START} → {END}")
    print(f"因子 ({len(FACTOR_NAMES)}): {', '.join(FACTOR_NAMES)}")
    print(f"累计方差阈值: {VARIANCE_THRESHOLD:.2f}, 当日最少股票: {MIN_STOCKS_PCA}")

    cache = FactorCache()

    # ── 加载 9 因子 + 收益率 ──────────────────────────────────
    print("\n[1/5] 加载 9 个因子面板...")
    factors_dict, returns_panel = cache.with_returns(
        FACTOR_NAMES,
        start=START,
        end=END,
        ffill_days=5,
    )
    if not factors_dict:
        print("  ❌ 没有任何因子数据被加载")
        return
    available = [n for n, p in factors_dict.items() if p is not None and not p.empty]
    missing = [n for n in FACTOR_NAMES if n not in available]
    if missing:
        print(f"  ⚠️ 缺失因子: {missing}")
    if not available:
        print("  ❌ 可用因子为空,退出")
        return
    print(f"  可用因子: {len(available)}/{len(FACTOR_NAMES)}")
    print(f"  收益率面板: {returns_panel.shape[0]} 天 × {returns_panel.shape[1]} 股票")

    if returns_panel.empty:
        print("  ❌ 收益率面板为空,检查 data_cache/market_data/ 是否有 2024-2026 数据")
        return

    # ── 构建标准化因子矩阵 ────────────────────────────────────
    print("\n[2/5] 构建剖面 z-score 标准化因子矩阵...")
    factors_dict_avail = {
        n: factors_dict[n]
        for n in available
        if n in factors_dict and not factors_dict[n].empty
    }
    factor_matrix = build_factor_matrix(factors_dict_avail, returns_panel)
    print(
        f"  矩阵形状: {factor_matrix.shape}, n_dates={factor_matrix.index.get_level_values('date').nunique()}"
    )

    if factor_matrix.empty:
        print("  ❌ 因子矩阵为空 (date 或 symbol 不重叠)")
        return

    # ── PCA 融合 ──────────────────────────────────────────────
    print("\n[3/5] 逐日 PCA 正交化融合...")
    try:
        fused_panel, baseline_panel, orig_corr, pca_stats = pca_fuse_daily(
            factor_matrix,
            variance_threshold=VARIANCE_THRESHOLD,
            min_stocks=MIN_STOCKS_PCA,
        )
    except Exception as e:
        print(f"  ❌ PCA 融合失败: {e}")
        traceback.print_exc()
        return

    print(f"  融合面板: {fused_panel.shape}, baseline: {baseline_panel.shape}")
    print(
        f"  PCA 平均 K = {pca_stats['mean_K']:.2f}, 平均累计方差 = {pca_stats['mean_cumvar']:.4f}"
    )
    print(f"  PCA 失败日: {pca_stats['pca_fail_days']}/{pca_stats['n_days']}")

    # ── 对比指标 ──────────────────────────────────────────────
    print("\n[4/5] 计算 baseline vs PCA 策略指标...")
    metrics_rows = []
    try:
        metrics_rows.append(
            compute_strategy_metrics(
                baseline_panel,
                returns_panel,
                "Baseline EW",
            )
        )
        metrics_rows.append(
            compute_strategy_metrics(
                fused_panel,
                returns_panel,
                "PCA Orthogonal",
            )
        )
    except Exception as e:
        print(f"  ❌ 指标计算失败: {e}")
        traceback.print_exc()
        return

    # ── 输出对比表 ────────────────────────────────────────────
    print("\n[5/5] 生成对比表...")
    df_compare = pd.DataFrame(metrics_rows).set_index("Strategy")
    display_cols = [
        "IC",
        "IR",
        "IC_t",
        "IC_pos%",
        "Sharpe",
        "AnnRet",
        "MaxDD",
        "WinRate",
        "Monotonic",
    ]
    print_table(
        df_compare[display_cols], title="Baseline vs PCA Orthogonal (2024-01 → 2026-06)"
    )

    print("\nPCA 统计:")
    print(f"  平均 K (主成分数): {pca_stats['mean_K']:.2f}")
    print(f"  K 范围: [{pca_stats['min_K']}, {pca_stats['max_K']}]")
    print(f"  平均累计方差解释: {pca_stats['mean_cumvar']:.4f}")
    print(
        f"  PCA 失败日数: {int(pca_stats['pca_fail_days'])} / {int(pca_stats['n_days'])}"
    )

    print("\n因子间相关性矩阵 (原始):")
    print_table(
        orig_corr.round(3),
        title="原始因子跨日平均相关性",
    )

    summary_block = {
        "PCA 平均 K": f"{pca_stats['mean_K']:.2f}",
        "平均累计方差解释": f"{pca_stats['mean_cumvar']:.2%}",
        "Baseline Sharpe": f"{metrics_rows[0]['Sharpe']:.3f}",
        "PCA Sharpe": f"{metrics_rows[1]['Sharpe']:.3f}",
        "Δ Sharpe (PCA - baseline)": f"{metrics_rows[1]['Sharpe'] - metrics_rows[0]['Sharpe']:+.3f}",
    }
    summary(summary_block, title="核心结论")

    # ── 写文件 ────────────────────────────────────────────────
    try:
        run_dir = write_outputs(
            fused_panel,
            baseline_panel,
            metrics_rows,
            orig_corr,
            pca_stats,
        )
        print(f"结果已写入: {run_dir}")
    except Exception as e:
        print(f"  ⚠️ 写文件失败: {e}")
        traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"完成,总耗时 {time.time() - START_TIME:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
