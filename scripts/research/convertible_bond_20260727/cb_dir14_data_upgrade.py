"""方向 14 — 数据源升级: 全量拉取 1154 券 cb_daily (逐券回拉)。

当前问题：phase_0 仅通过 cb_daily 无 ts_code 批量接口获取 339 券 36000 行，
实际 1154 券中约 800 无日线。需要逐券循环拉取。

本脚本：遍历 cb_basic 所有 1154 券，逐个调用 cb_daily(ts_code=...) 拉全量日线。
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)
CB_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_env_token() -> str | None:
    return os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN")


def _write_parquet(table: str, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    df.to_parquet(fpath, index=False)
    return len(df)


def ingest_universe(logger) -> dict[str, Any]:
    """下载 cb_basic 构建 universe。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)

    try:
        df = pro.cb_basic()
    except Exception as e:
        return {"n_written": 0, "error": f"cb_basic 失败: {e}"}

    if df is None or df.empty:
        return {"n_written": 0, "note": "cb_basic empty"}

    df = df.rename(columns={"bond_code": "ts_code"}, errors="ignore")
    df["_source"] = "tushare"
    n = _write_parquet("convert_bond_universe", df)
    logger.info("convert_bond_universe: %d rows", n)
    return {"n_written": n, "cols": list(df.columns)}


def ingest_daily_full(logger) -> dict[str, Any]:
    """逐券拉取 cb_daily (1154 券)。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)

    # 读取 universe
    universe = (
        pd.read_parquet(CB_CACHE_DIR / "convert_bond_universe.parquet")
        if (CB_CACHE_DIR / "convert_bond_universe.parquet").exists()
        else None
    )
    if universe is None or universe.empty:
        return {"n_written": 0, "note": "universe 不可读"}

    all_bonds = universe["ts_code"].dropna().unique().tolist()
    logger.info("universe: %d 券, 开始逐券拉取...", len(all_bonds))

    all_daily_parts: list[pd.DataFrame] = []
    n_with_data = 0
    n_no_data = 0
    n_errors = 0
    start_dt = "20200101"
    end_dt = datetime.now().strftime("%Y%m%d")

    for i, ts_code in enumerate(all_bonds):
        try:
            df = pro.cb_daily(ts_code=ts_code, start_date=start_dt, end_date=end_dt)
            if df is not None and not df.empty:
                df["trade_date"] = pd.to_datetime(df.get("trade_date", df.get("date")))
                all_daily_parts.append(df)
                n_with_data += 1
            else:
                n_no_data += 1
        except Exception as e:
            n_errors += 1
            logger.warning(f"  {ts_code}: ERR {e}")

        # 进度日志
        if (i + 1) % 50 == 0 or (i + 1) == len(all_bonds):
            logger.info(
                f"  progress: {i + 1}/{len(all_bonds)} bonds ({n_with_data} with data, {n_no_data} no data, {n_errors} errors)"
            )

        time.sleep(0.15)  # 避免触发频控

    if not all_daily_parts:
        return {"n_written": 0, "note": "no daily data for any bond"}

    daily_df = pd.concat(all_daily_parts, ignore_index=True)
    daily_df["_source"] = "tushare"
    n = _write_parquet("convert_bond_daily", daily_df)
    logger.info(
        "convert_bond_daily: %d rows, %d bonds with data, %d without, %d errors",
        n,
        n_with_data,
        n_no_data,
        n_errors,
    )
    return {
        "n_written": n,
        "n_bonds_with_data": n_with_data,
        "n_bonds_no_data": n_no_data,
        "n_errors": n_errors,
    }


def ingest_terms(logger) -> dict[str, Any]:
    """下载 cb_call + cb_issue (已存在，可复用)。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)
    results = {}

    # cb_call
    try:
        df = pro.cb_call(
            start_date="20180101", end_date=datetime.now().strftime("%Y%m%d")
        )
        if df is not None and not df.empty:
            df = df.rename(columns={"call_type": "event_type"}, errors="ignore")
            df["_source"] = "tushare_cb_call"
            n = _write_parquet("convert_bond_terms", df)
            results["terms"] = {"n_written": n, "cols": list(df.columns)}
            logger.info("convert_bond_terms: %d rows", n)
        else:
            results["terms"] = {"n_written": 0, "note": "cb_call empty"}
    except Exception as e:
        results["terms"] = {"n_written": 0, "error": str(e)}
        logger.error("cb_call 失败: %s", e)

    # cb_issue (发行/条款变更)
    try:
        df = pro.cb_issue(
            start_date="20180101", end_date=datetime.now().strftime("%Y%m%d")
        )
        if df is not None and not df.empty:
            n = _write_parquet("convert_bond_issue", df)
            results["issue"] = {"n_written": n, "cols": list(df.columns)}
            logger.info("convert_bond_issue: %d rows", n)
        else:
            results["issue"] = {"n_written": 0, "note": "cb_issue empty"}
    except Exception as e:
        results["issue"] = {"n_written": 0, "error": str(e)}
        logger.warning("cb_issue 失败: %s", e)

    return results


def ingest_share(logger) -> dict[str, Any]:
    """下载 cb_share (转股/下修历史)。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)

    try:
        df = pro.cb_share(
            start_date="20180101", end_date=datetime.now().strftime("%Y%m%d")
        )
        if df is not None and not df.empty:
            df["_source"] = "tushare_cb_share"
            n = _write_parquet("convert_bond_share", df)
            logger.info("convert_bond_share: %d rows", n)
            return {"n_written": n, "cols": list(df.columns)}
        return {"n_written": 0, "note": "cb_share empty"}
    except Exception as e:
        return {"n_written": 0, "error": str(e)}


def main() -> int:
    run = RunContext.create("research", "cb_data_upgrade_full")
    logger = setup_logging("cb_upgrade", run.log_path)
    logger.info("方向14: 数据源升级 - 全量 1154 券日线")

    results = {}

    logger.info("=== Step 1: Universe ===")
    results["universe"] = ingest_universe(logger)

    logger.info("=== Step 2: Daily (per-bond loop, 1154 bonds) ===")
    results["daily"] = ingest_daily_full(logger)

    logger.info("=== Step 3: Terms ===")
    results["terms"] = ingest_terms(logger)

    logger.info("=== Step 4: Share ===")
    results["share"] = ingest_share(logger)

    run.write_result_json({"phase": "data_upgrade", "results": results})
    md = [
        "# 方向14 — 数据源全量升级",
        "",
        "## 结果汇总",
    ]
    for step, info in results.items():
        md.append(f"\n### {step}")
        for k, v in info.items():
            md.append(f"- {k}: {v}")
    run.write_report_md("\n".join(md))
    run.write_manifest(notes="Data upgrade complete")
    run.finish(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
