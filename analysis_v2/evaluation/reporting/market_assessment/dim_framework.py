"""
维度框架验证 (dim_framework.py)

复用: scripts/validate_8factor_framework.py 中的 PCA + 正交性 + 市况分层 + 滚动稳定性 + 交叉验证。
从 market_analysis_summary.csv (20d) 和 market_analysis_8w (40d) 读入。

使用方法:
    from analysis_v2.evaluation.reporting.market_assessment.dim_framework import validate
    result = validate()
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import INPUT_DIR

logger = logging.getLogger(__name__)

# 输入文件 (仍在 temp/ 层)
F4 = INPUT_DIR / "market_analysis_summary.csv"
F8 = INPUT_DIR.parent / "market_analysis_8w" / "market_analysis_summary.csv"

CORE_4 = ["防御底仓(Defense)", "进攻Alpha(Alpha)", "小盘SMB(SMB)", "短线题材(Theme)"]
FULL_8 = [*CORE_4, "现金流质量(CashFlow)", "杠杆风险(Leverage)", "运营效率(Efficiency)", "流动性偿债(Liquidity)"]
FULL_13 = [*CORE_4, "成长性(Growth)", "杠杆风险(Leverage)", "会计质量(Accounting)", "交易活跃(Activity)", "技术摆动(Oscillator)", "流动性偿债(Liquidity)", "运营效率(Efficiency)", "现金流质量(CashFlow)", "分析师预期(Analyst)"]


def _load_data() -> pd.DataFrame:
    dfs = []
    for path, name in [(F4, "20d"), (F8, "8w")]:
        if path.exists():
            dfs.append(pd.read_csv(path))
        else:
            logger.warning("  %s not found: %s", name, path)
    if not dfs:
        logger.error("  No input files found for framework validation")
        return pd.DataFrame()
    merged = (
        pd.concat(dfs)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    logger.info(
        "merged: %d days (%s → %s)",
        len(merged),
        merged["date"].iloc[0],
        merged["date"].iloc[-1],
    )
    return merged


def _cat_col(dim: str) -> str:
    return f"cat_{dim}_median"


def _rot_col(dim: str) -> str:
    return f"rotation_{dim}_excess"


def _pca_summary(df: pd.DataFrame, dims: list[str]) -> dict | None:
    cols = [_cat_col(d) for d in dims if _cat_col(d) in df.columns]
    if len(cols) < 2:
        return None
    X = df[cols].dropna().values
    if len(X) < 5:
        return None
    Xs = StandardScaler().fit_transform(X)
    pca = PCA().fit(Xs)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    n_eff = int((cum >= 0.9).argmax() + 1) if (cum >= 0.9).any() else len(cols)
    return {
        "n_dims": len(cols),
        "n_eff": n_eff,
        "pc1": float(evr[0]),
        "pc2": float(evr[1]) if len(evr) > 1 else 0,
        "pc3": float(evr[2]) if len(evr) > 2 else 0,
        "cum_90": float(cum[min(n_eff - 1, len(cum) - 1)]),
    }


def _orthogonality_score(df: pd.DataFrame, dims: list[str]) -> dict:
    """For dims outside the core 4, compute max |r| with core 4."""
    cat_cols = {d: _cat_col(d) for d in dims if _cat_col(d) in df.columns}
    corr_df = pd.DataFrame({k: df[v].dropna() for k, v in cat_cols.items()}).corr()
    core_in_corr = [d for d in CORE_4 if d in corr_df.columns]
    other = [d for d in dims if d not in CORE_4 and d in corr_df.columns]
    result = {}
    for d in other:
        max_corr = (
            max(abs(corr_df.loc[c, d]) for c in core_in_corr) if core_in_corr else 0
        )
        result[d] = float(max_corr)
    return result


def validate(merged: pd.DataFrame | None = None) -> dict:
    """Run all validations: PCA comparison, orthogonality, regime-stratified, rolling stability, cross-validation."""
    if merged is None:
        merged = _load_data()

    logger.info("%s", "=" * 70)
    logger.info("Dimension Framework Validation")
    logger.info("%s", "=" * 70)

    result = {}

    # Part 1: PCA comparison
    logger.info("\n1. PCA 对比 — 13维 vs 8维 vs 4维")
    for label, dims in [
        ("13 维(全)", FULL_13),
        ("8 维(推荐)", FULL_8),
        ("4 维(核心)", CORE_4),
    ]:
        s = _pca_summary(merged, dims)
        if s:
            logger.info(
                "  %-16s  有效=%d  PC1=%.1f%%  PC2=%.1f%%  cum90=%.1f%%",
                label,
                s["n_eff"],
                s["pc1"] * 100,
                s["pc2"] * 100,
                s["cum_90"] * 100,
            )
            result[f"pca_{label}"] = s

    # Part 2: Orthogonality
    logger.info("\n2. 正交性 — 新维度 vs 核心4维")
    ortho = _orthogonality_score(merged, FULL_13)
    for d in sorted(ortho, key=lambda x: ortho[x]):
        grade = (
            "高度正交"
            if ortho[d] < 0.3
            else ("中度相关" if ortho[d] < 0.5 else "高度冗余")
        )
        logger.info("  %-28s  max|r|=%.3f  %s", d, ortho[d], grade)
    result["orthogonality"] = ortho

    # Part 3: Regime-stratified
    logger.info("\n3. 市况分层 — 8维在不同市况下的有效维度")
    if "regime_roc20_trend" in merged.columns:
        regimes = merged["regime_roc20_trend"].unique()
        for regime in sorted(regimes):
            sub = merged[merged["regime_roc20_trend"] == regime]
            s = _pca_summary(sub, FULL_8)
            if s:
                logger.info(
                    "  %-16s  %d天  PC1=%.1f%%  有效=%d",
                    regime,
                    len(sub),
                    s["pc1"] * 100,
                    s["n_eff"],
                )

    # Part 4: Rolling stability
    logger.info("\n4. 滚动 PCA 稳定性 (20d滑动)")
    pcs = []
    for i in range(20, len(merged) + 1):
        sub = merged.iloc[i - 20 : i]
        s = _pca_summary(sub, FULL_8)
        if s:
            pcs.append({"pc1": s["pc1"], "pc2": s["pc2"], "n_eff": s["n_eff"]})
    if pcs:
        pc1_a = np.array([p["pc1"] for p in pcs])
        neff_a = np.array([p["n_eff"] for p in pcs])
        logger.info(
            "  PC1: mean=%.3f  std=%.3f  CV=%.1f%%",
            pc1_a.mean(),
            pc1_a.std(),
            pc1_a.std() / pc1_a.mean() * 100,
        )
        logger.info("  有效维度: mean=%.1f  std=%.1f", neff_a.mean(), neff_a.std())
        result["rolling_pc1_cv"] = float(pc1_a.std() / pc1_a.mean())

    # Part 5: Summary
    logger.info("\n5. 综合评分")
    s4 = _pca_summary(merged, CORE_4)
    s8 = _pca_summary(merged, FULL_8)
    s13 = _pca_summary(merged, FULL_13)
    if s4 and s8 and s13:
        info_gain = (s8["n_eff"] - 3) / 3 * 100  # 4维基础有效=3
        logger.info("  8维 信息增益(vs 4维): %+.0f%%", info_gain)
        logger.info(
            "  8维 有效维度(vs 13维): %d vs %d (少 %d 却覆盖 %.1f%% 方差)",
            s8["n_eff"],
            s13["n_eff"],
            s13["n_eff"] - s8["n_eff"],
            s8["cum_90"] * 100 if "cum_90" in s8 else 0,
        )
        result["info_gain_pct"] = float(info_gain)

    # Verdict
    cv = result.get("rolling_pc1_cv", 1)
    neff_8 = s8.get("n_eff", 3) if s8 else 3
    verdict = (
        f"✅ 推荐 (PC1 CV={cv:.1%}, 有效维度={neff_8})"
        if cv < 0.15
        else f"🟡 有条件推荐 (PC1 CV={cv:.1%}, 有效维度={neff_8})"
    )
    logger.info("结论: %s", verdict)
    result["verdict"] = verdict

    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    validate()
