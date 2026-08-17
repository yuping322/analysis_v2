"""
因子审计 (factor_audit.py)

复用: scripts/factor_dimension_audit.py 中的因子盘点/冗余/IC 逻辑。
从 INPUT_DIR (= data_cache/temp/evaluation/market_analysis/) 读取已有的审计结果。

使用方法:
    from analysis_v2.evaluation.reporting.market_assessment.factor_audit import audit
    result = audit()
"""

from __future__ import annotations

import logging

import pandas as pd

from . import INPUT_DIR

logger = logging.getLogger(__name__)

AUDIT_DIR = INPUT_DIR / "factor_audit"


def audit() -> dict:
    """Load existing audit results and summarize."""
    logger.info("%s", "=" * 70)
    logger.info("Factor Audit Summary")
    logger.info("%s", "=" * 70)

    result = {}

    # 1. Dimension mapping
    mapping_file = AUDIT_DIR / "factor_dimension_mapping.csv"
    if mapping_file.exists():
        df = pd.read_csv(mapping_file)
        dim_count = df.groupby("维度").size()
        logger.info("\n维度-因子映射:")
        for d, cnt in dim_count.items():
            logger.info("  %-16s  %d 个代理因子", d, cnt)
        result["dim_mapping"] = dim_count.to_dict()

    # 2. Factor redundancy
    red_file = AUDIT_DIR / "factor_redundancy.csv"
    if red_file.exists():
        df = pd.read_csv(red_file)
        n_high = len(df)
        logger.info("\n高度冗余对 (|r|>0.9): %d 对", n_high)
        top = df.nlargest(5, "|r|") if len(df) else pd.DataFrame()
        for _, r in top.iterrows():
            logger.info("  %s  x  %s  r=%.4f", r["A"], r["B"], r["r"])
        result["redundant_pairs"] = n_high

    # 3. Factor status
    status_file = AUDIT_DIR / "factor_status.csv"
    if status_file.exists():
        df = pd.read_csv(status_file)
        counts = df["状态"].value_counts() if "状态" in df.columns else {}
        logger.info("\n因子状态:")
        for status, cnt in counts.items():
            logger.info("  %s: %d", status, cnt)
        result["status_counts"] = counts.to_dict() if not counts.empty else {}

    # 4. IC ranking (top 5 from 261 factors)
    ic_file = AUDIT_DIR / "factor_ic_30d_full.csv"
    if ic_file.exists():
        df = pd.read_csv(ic_file)
        if "t统计量" in df.columns and "因子" in df.columns:
            top_ic = df.dropna(subset=["t统计量"]).nlargest(10, "t统计量")
            logger.info("\nIC 排名前 10:")
            for _, r in top_ic.iterrows():
                logger.info(
                    "  %-45s  IC=%+.2f%%  t=%+.2f",
                    r["因子"],
                    r.get("IC均值", 0),
                    r["t统计量"],
                )
            result["top_ic"] = (
                top_ic[["因子", "IC均值", "t统计量"]].head(10).to_dict(orient="records")
                if len(top_ic)
                else []
            )

    if not result:
        logger.warning("  factor_audit: empty result (input data may not exist)")
    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    audit()
