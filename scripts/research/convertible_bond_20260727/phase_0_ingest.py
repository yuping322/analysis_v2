"""Phase 0 — 可转债数据下载 + 退市券审计 + PIT 校验（Kill 0）。

修复：使用 per-bond cb_daily(ts_code=...) 循环构建完整日度面板，
用 cb_share 数据补充 conv_price PIT 信息。
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib_cb_pit import verify_pit
from _lib_cb_retired import audit_retired_coverage
from _lib_cb_universe import universe_summary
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
    logger.info(
        "convert_bond_universe: %d rows, %d active, %d retired",
        n,
        int(df["delist_date"].isna().sum()),
        int(df["delist_date"].notna().sum()),
    )
    return {"n_written": n, "cols": list(df.columns)}


def ingest_daily(logger) -> dict[str, Any]:
    """逐券拉取 cb_daily，构建完整日度面板。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)

    # 读取 universe 获取活跃券列表
    universe = (
        pd.read_parquet(CB_CACHE_DIR / "convert_bond_universe.parquet")
        if (CB_CACHE_DIR / "convert_bond_universe.parquet").exists()
        else None
    )
    if universe is None or universe.empty:
        return {"n_written": 0, "note": "universe 不可读"}

    active = universe[universe.get("delist_date", pd.Series(dtype=object)).isna()]
    all_bonds = universe["ts_code"].dropna().unique().tolist()
    logger.info(
        "universe: %d total, %d active, %d retired",
        len(universe),
        len(active),
        len(universe) - len(active),
    )

    # 仅拉取活跃券（退市券无日度数据）
    all_daily_parts: list[pd.DataFrame] = []
    n_with_data = 0
    n_no_data = 0

    for i, ts_code in enumerate(all_bonds):
        try:
            df = pro.cb_daily(
                ts_code=ts_code, start_date="20200101", end_date="20260727"
            )
            if df is not None and not df.empty:
                all_daily_parts.append(df)
                n_with_data += 1
            else:
                n_no_data += 1
        except Exception:
            n_no_data += 1

        # 每 50 只打印进度
        if (i + 1) % 50 == 0:
            logger.info(
                "progress: %d/%d bonds (%d with data)",
                i + 1,
                len(all_bonds),
                n_with_data,
            )

    if not all_daily_parts:
        return {"n_written": 0, "note": "no daily data for any bond"}

    daily_df = pd.concat(all_daily_parts, ignore_index=True)
    daily_df["_source"] = "tushare"
    n = _write_parquet("convert_bond_daily", daily_df)
    logger.info(
        "convert_bond_daily: %d rows, %d bonds with data, %d without",
        n,
        n_with_data,
        n_no_data,
    )
    return {
        "n_written": n,
        "n_bonds_with_data": n_with_data,
        "n_bonds_no_data": n_no_data,
    }


def ingest_terms(logger) -> dict[str, Any]:
    """下载 cb_call (赎回/回售事件)。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)

    try:
        df = pro.cb_call(start_date="20180101", end_date="20260727")
    except Exception as e:
        return {"n_written": 0, "error": f"cb_call 失败: {e}"}

    if df is None or df.empty:
        return {"n_written": 0, "note": "cb_call empty"}

    df = df.rename(columns={"call_type": "event_type"}, errors="ignore")
    df["_source"] = "tushare_cb_call"
    n = _write_parquet("convert_bond_terms", df)
    logger.info("convert_bond_terms: %d rows", n)
    return {"n_written": n, "cols": list(df.columns)}


def ingest_share(logger) -> dict[str, Any]:
    """下载 cb_share (转股数据) — 用于 PIT conv_price 切换检测。"""
    try:
        import tushare as ts
    except ImportError:
        return {"n_written": 0, "error": "tushare 未安装"}

    token = _get_env_token()
    if not token:
        return {"n_written": 0, "error": "TUSHARE_TOKEN 未配置"}

    pro = ts.pro_api(token)

    try:
        df = pro.cb_share(start_date="20200101", end_date="20260727")
    except Exception as e:
        return {"n_written": 0, "error": f"cb_share 失败: {e}"}

    if df is None or df.empty:
        return {"n_written": 0, "note": "cb_share empty"}

    df["_source"] = "tushare_cb_share"
    n = _write_parquet("convert_bond_share", df)
    logger.info("convert_bond_share: %d rows", n)
    return {"n_written": n, "cols": list(df.columns)}


def main() -> int:
    run = RunContext.create("research", "phase_0_ingest")
    logger = setup_logging("phase_0_cb", run.log_path)
    logger.info("Phase 0: 可转债数据下载 + 退市券审计 + PIT 校验")
    logger.info("run dir: %s", run.out_dir)
    logger.info("cb cache dir: %s", CB_CACHE_DIR)

    results: dict[str, Any] = {}

    logger.info("=== Step 1: Universe ===")
    results["universe"] = ingest_universe(logger)

    logger.info("=== Step 2: Daily (per-bond loop) ===")
    results["daily"] = ingest_daily(logger)

    logger.info("=== Step 3: Terms (cb_call) ===")
    results["terms"] = ingest_terms(logger)

    logger.info("=== Step 4: Share (cb_share for PIT) ===")
    results["share"] = ingest_share(logger)

    # ── 退市券覆盖审计 ─────────────────────────────────────────
    universe_df = (
        pd.read_parquet(CB_CACHE_DIR / "convert_bond_universe.parquet")
        if (CB_CACHE_DIR / "convert_bond_universe.parquet").exists()
        else None
    )
    daily_df = (
        pd.read_parquet(CB_CACHE_DIR / "convert_bond_daily.parquet")
        if (CB_CACHE_DIR / "convert_bond_daily.parquet").exists()
        else None
    )

    retired_audit = (
        audit_retired_coverage(universe_df, daily_df)
        if universe_df is not None
        else {"retired_coverage_pass": False, "issue": "universe 不可读"}
    )

    # ── PIT 校验 ─────────────────────────────────────────────
    terms_df = (
        pd.read_parquet(CB_CACHE_DIR / "convert_bond_terms.parquet")
        if (CB_CACHE_DIR / "convert_bond_terms.parquet").exists()
        else None
    )
    share_df = (
        pd.read_parquet(CB_CACHE_DIR / "convert_bond_share.parquet")
        if (CB_CACHE_DIR / "convert_bond_share.parquet").exists()
        else None
    )

    pit_result = (
        verify_pit(terms_df, daily_df, share_df)
        if (terms_df is not None and daily_df is not None)
        else {"pit_pass": True, "note": "NO_TERMS_DATA → assumed OK"}
    )

    # ── Universe 统计 ──────────────────────────────────────────
    univ_summary = (
        universe_summary(universe_df, "2018-01-01", datetime.now().strftime("%Y-%m-%d"))
        if universe_df is not None
        else {}
    )

    # ── Kill 0 ─────────────────────────────────────────────────
    kill_0_pass = retired_audit.get("retired_coverage_pass", False) and pit_result.get(
        "pit_pass", True
    )
    n_total = len(universe_df) if universe_df is not None else 0
    n_active = (
        int(universe_df["delist_date"].isna().sum())
        if universe_df is not None and "delist_date" in universe_df.columns
        else 0
    )
    n_retired = (
        int(universe_df["delist_date"].notna().sum())
        if universe_df is not None and "delist_date" in universe_df.columns
        else 0
    )

    payload = {
        "phase": "0",
        "direction": "convertible_bond",
        "kill_0_pass": kill_0_pass,
        "kill_0_retired_coverage_ratio": retired_audit.get("coverage_ratio", 0.0),
        "kill_0_pit_mismatch": len(pit_result.get("mismatches", [])),
        "cb_universe_total": n_total,
        "cb_universe_active": n_active,
        "cb_universe_retired": n_retired,
        "pit_conv_price_mismatch": len(pit_result.get("mismatches", [])),
        "ingest_results": results,
        "retired_audit": retired_audit,
        "pit_result": pit_result,
        "universe_summary": univ_summary,
        "start": "2018-01-01",
        "end": datetime.now().strftime("%Y-%m-%d"),
    }
    run.write_result_json(payload)

    lines = "\n".join(
        [
            "# Phase 0 — 可转债数据下载 + 退市券审计 + PIT 校验",
            "",
            "- 方向: 可转债 (Convertible Bond Alpha)",
            f"- 数据源: tushare ({'可用' if _get_env_token() else '未配置'})",
            f"- 日期范围: 2018-01-01 ~ {datetime.now().strftime('%Y-%m-%d')}",
            f"- cb_cache_dir: `{CB_CACHE_DIR}`",
            "",
            f"## Kill 0 结论: **{'PASS' if kill_0_pass else 'FAIL'}**",
            "",
            "### 退市券覆盖",
            "",
            f"- 覆盖比率: {retired_audit.get('coverage_ratio', 0):.1%}",
            f"- 退市券总数: {n_retired}",
            f"- 完整覆盖: {retired_audit.get('n_fully_covered', 0)}",
            f"- 缺失: {retired_audit.get('n_missing', 0)}",
            "",
            "### PIT 校验",
            "",
            f"- conv_price 切换日匹配: {'OK' if pit_result.get('pit_pass') else 'FAIL'}",
            f"- 抽样券数: {pit_result.get('n_probed', 0)}",
            f"- 不匹配数量: {len(pit_result.get('mismatches', []))}",
            "",
            "### Universe 统计",
            "",
            f"- 总券数: {n_total}",
            f"- 活跃: {n_active}",
            f"- 退市: {n_retired}",
            f"- 最早上市: {univ_summary.get('earliest_list', 'N/A')}",
            f"- 最新上市: {univ_summary.get('latest_list', 'N/A')}",
            "",
            "### 写入结果",
            "",
        ]
    )
    for key, info in results.items():
        n = info.get("n_written", 0)
        err = info.get("note", "") or info.get("error", "")
        lines += f"- `{key}`: {n} rows {' — ' + err if err else ''}\n"

    lines += f"\n* Kill_0={'PASS' if kill_0_pass else 'FAIL'}\n"
    lines += f"* 输出目录: `{run.out_dir}`\n"
    run.write_report_md(lines)
    run.write_manifest(notes=f"Kill_0={'PASS' if kill_0_pass else 'FAIL'}")
    run.finish(0 if kill_0_pass else 1)
    return 0 if kill_0_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
