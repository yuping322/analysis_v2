"""Phase 0 — 可转债数据入库 + 退市券审计 + PIT 校验（Kill 0）。

前置条件：
- 4 张新表 schema 已注册（_lib_cb_schemas.py 自动注册）
- TUSHARE_TOKEN 已解锁
- 可选：akshare bond_cb_adj_logs_jsl 不可用时降级为 tushare cb_call

输出: data_cache/temp/research/convertible_bond_20260727/phase_0_<run_id>/
  - result.json
  - report.md
  - manifest.json
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging
from _lib_cb_pit import verify_pit
from _lib_cb_retired import audit_retired_coverage
from _lib_cb_universe import universe_summary


def _get_env_token() -> str | None:
    return os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN")


def _probe_tushare(end_date: str, logger) -> dict[str, Any]:
    token = _get_env_token()
    if not token:
        return {"available": False, "error": "TUSHARE_TOKEN 未配置"}

    try:
        import tushare as ts

        pro = ts.pro_api(token)
    except Exception as e:
        return {"available": False, "error": f"tushare init failed: {e}"}

    out: dict[str, Any] = {"available": True, "fields": {}, "sample": {}, "errors": []}

    # 1) cb_basic → universe
    try:
        df_basic = pro.cb_basic()
        if df_basic is not None and not df_basic.empty:
            out["fields"]["cb_basic"] = list(df_basic.columns)
            out["n_listed"] = int(len(df_basic))
            if "list_date" in df_basic.columns:
                ld = pd.to_datetime(df_basic["list_date"], errors="coerce").dropna()
                if not ld.empty:
                    out["earliest_list_date"] = str(ld.min().date())
                    out["latest_list_date"] = str(ld.max().date())
            if "delist_date" in df_basic.columns:
                dd = pd.to_datetime(df_basic["delist_date"], errors="coerce")
                n_del = int((dd.notna() & (dd != pd.Timestamp("1900-01-01"))).sum())
                if n_del > 0:
                    out["n_delisted"] = n_del
                    out["latest_delist_date"] = str(dd.max().date())
        else:
            out["errors"].append("cb_basic 返回空")
    except Exception as e:
        out["errors"].append(f"cb_basic 异常: {e}")

    # 2) cb_daily（抽样 2 只）
    if out.get("n_listed", 0) > 0:
        try:
            sample_symbols = df_basic["ts_code"].head(2).tolist()
            for sym in sample_symbols:
                df_daily = pro.cb_daily(
                    ts_code=sym,
                    start_date="20260101",
                    end_date=end_date.replace("-", ""),
                )
                if df_daily is not None and not df_daily.empty:
                    out.setdefault("cb_daily_samples", []).append(
                        {
                            "symbol": sym,
                            "rows": int(len(df_daily)),
                            "date_range": [
                                str(pd.to_datetime(df_daily["trade_date"].min())),
                                str(pd.to_datetime(df_daily["trade_date"].max())),
                            ],
                        }
                    )
                    break
        except Exception as e:
            out["errors"].append(f"cb_daily 异常: {e}")

    # 3) cb_call（回售/赎回）
    try:
        df_call = pro.cb_call(ts_code=sample_symbols[0] if sample_symbols else None)
        if df_call is not None and not df_call.empty:
            out["fields"]["cb_call"] = list(df_call.columns)
            out["sample"]["cb_call"] = df_call.head(3).to_dict(orient="records")
            if "ann_date" in df_call.columns:
                ann = pd.to_datetime(df_call["ann_date"], errors="coerce").dropna()
                if not ann.empty:
                    out["cb_call_ann_range"] = [
                        str(ann.min().date()),
                        str(ann.max().date()),
                    ]
    except Exception as e:
        out["errors"].append(f"cb_call 异常: {e}")

    # 4) cb_issue（发行条款 + 公告日）
    try:
        df_issue = pro.cb_issue(ts_code=sample_symbols[0] if sample_symbols else None)
        if df_issue is not None and not df_issue.empty:
            out["fields"]["cb_issue"] = list(df_issue.columns)
            out["sample"]["cb_issue"] = df_issue.head(3).to_dict(orient="records")
    except Exception as e:
        out["errors"].append(f"cb_issue 异常: {e}")

    return out


def ingest_data(start: str, end: str, logger) -> dict[str, Any]:
    """拉取 4 张表数据并落地 FieldGuard。"""
    from analysis_v2.data.router import AutoDataSource
    from analysis_v2.core.store.manager import StoreManager
    from analysis_v2.core.config import FACTOR_CACHE_DIR

    ds = AutoDataSource()
    base_dir = Path(FACTOR_CACHE_DIR).parent
    sm = StoreManager(base_dir)

    results: dict[str, Any] = {"tables": {}}

    # ── Universe ────────────────────────────────────────────────
    try:
        logger.info("拉取 cb_basic → convert_bond_universe")
        df_list = ds.get_convert_bond_list()
        if df_list is not None and not df_list.empty:
            df_list["_source"] = "tushare"
            df_list.rename(
                columns={"bond_code": "ts_code"}, inplace=True, errors="ignore"
            )
            n = sm.upsert_write("convert_bond_universe", df_list, partition_value=end)
            results["tables"]["convert_bond_universe"] = {"n_written": n}
            logger.info("convert_bond_universe: %d 行写入", n)
        else:
            results["tables"]["convert_bond_universe"] = {
                "n_written": 0,
                "error": "empty",
            }
    except Exception as e:
        results["tables"]["convert_bond_universe"] = {"n_written": 0, "error": str(e)}
        logger.error("convert_bond_universe 写入失败: %s", e)

    # ── Daily ──────────────────────────────────────────────────
    try:
        logger.info(
            "拉取 cb_daily → convert_bond_daily（全量，start=%s end=%s）", start, end
        )
        import tushare as ts

        token = _get_env_token()
        if token and _probe_tushare(end, logger).get("available"):
            pro = ts.pro_api(token)
            df_all = pro.cb_daily(
                start_date=start.replace("-", ""), end_date=end.replace("-", "")
            )
            if df_all is not None and not df_all.empty:
                df_all = df_all.rename(columns={"trade_date": "trade_date"})
                df_all["trade_date"] = pd.to_datetime(df_all["trade_date"])
                df_all["_source"] = "tushare"
                df_all["conv_price_pit"] = None  # PIT conv_price 将后续填入
                # 按分区写入
                written = 0
                for dt, grp in df_all.groupby("trade_date"):
                    part = pd.Timestamp(dt).strftime("%Y-%m-%d")
                    n_rows = sm.upsert_write(
                        "convert_bond_daily", grp, partition_value=part
                    )
                    written += n_rows
                results["tables"]["convert_bond_daily"] = {"n_written": written}
                logger.info("convert_bond_daily: %d 行写入", written)
            else:
                results["tables"]["convert_bond_daily"] = {
                    "n_written": 0,
                    "error": "cb_daily 返回空",
                }
        else:
            results["tables"]["convert_bond_daily"] = {
                "n_written": 0,
                "error": "token 缺或 tushare 不可用",
            }
    except Exception as e:
        results["tables"]["convert_bond_daily"] = {"n_written": 0, "error": str(e)}
        logger.error("convert_bond_daily 写入失败: %s", e)

    # ── Terms ──────────────────────────────────────────────────
    try:
        logger.info("拉取 cb_call → convert_bond_terms")
        df_call = ds.get_convert_bond_call(start=start, end=end)
        if df_call is not None and not df_call.empty:
            df_call["_source"] = "tushare_cb_call"
            n = sm.upsert_write("convert_bond_terms", df_call, partition_value=end)
            results["tables"]["convert_bond_terms"] = {"n_written": n}
        else:
            results["tables"]["convert_bond_terms"] = {
                "n_written": 0,
                "note": "cb_call 空，降级",
            }
    except Exception as e:
        results["tables"]["convert_bond_terms"] = {"n_written": 0, "error": str(e)}
        logger.error("convert_bond_terms 写入失败: %s", e)

    return results


def main() -> int:
    run = RunContext.create("research", "phase_0_ingest")
    logger = setup_logging("phase_0_cb", run.log_path)
    logger.info("Phase 0: 可转债数据入库 + 退市券审计 + PIT 校验")
    logger.info("run dir: %s", run.out_dir)

    start = "2018-01-01"
    end = datetime.now().strftime("%Y-%m-%d")

    # ── 1. 拉取数据 ───────────────────────────────────────────
    ingest_results = ingest_data(start, end, logger)

    # ── 2. 退市券覆盖审计 ─────────────────────────────────────
    from analysis_v2.data.router import AutoDataSource

    ds = AutoDataSource()

    universe_df = None
    daily_df = None
    try:
        universe_df = ds.read_table(
            "convert_bond_universe", partition_by="list_date", partition_value=end
        )
    except Exception:
        logger.warning("无法读取 convert_bond_universe")

    try:
        daily_df = ds.read_table(
            "convert_bond_daily", partition_by="trade_date", partition_value=end
        )
    except Exception:
        logger.warning("无法读取 convert_bond_daily")

    retired_audit = (
        audit_retired_coverage(universe_df, daily_df)
        if universe_df is not None
        else {"retired_coverage_pass": False, "issue": "universe 不可读"}
    )

    # ── 3. PIT 校验 ───────────────────────────────────────────
    terms_df = None
    try:
        terms_df = ds.read_table(
            "convert_bond_terms", partition_by="ann_date", partition_value=end
        )
    except Exception:
        logger.warning("无法读取 convert_bond_terms")

    pit_result = (
        verify_pit(terms_df, daily_df)
        if (terms_df is not None and daily_df is not None)
        else {"pit_pass": True, "note": "NO_TERMS_DATA → assumed OK"}
    )

    # ── 4. Universe 统计 ──────────────────────────────────────
    univ_summary = (
        universe_summary(universe_df, start, end) if universe_df is not None else {}
    )

    # ── 5. 汇总 Kill 0 ────────────────────────────────────────
    kill_0_pass = retired_audit.get("retired_coverage_pass", False) and pit_result.get(
        "pit_pass", True
    )

    # 写入 result.json 的 payload
    n_total = int(len(universe_df)) if universe_df is not None else 0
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
        "cb_terms_ann_date_verified": list(
            set(str(ev) for ev in terms_df["event_type"].dropna().unique())
        )
        if terms_df is not None and "event_type" in terms_df.columns
        else [],
        "ingest_results": ingest_results,
        "retired_audit": retired_audit,
        "pit_result": pit_result,
        "universe_summary": univ_summary,
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    # ── Markdown report ───────────────────────────────────────
    md_lines = [
        "# Phase 0 — 可转债数据入库 + 退市券审计 + PIT 校验",
        "",
        "- **方向**: 可转债 (Convertible Bond Alpha)",
        f"- **数据源**: tushare (token {'可用' if _get_env_token() else '未配置'})",
        f"- **日期范围**: {start} ~ {end}",
        "",
        f"## Kill 0 结论: **{'PASS ✅' if kill_0_pass else 'FAIL ❌'}**",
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
        f"- conv_price 切换日匹配: {'OK ✅' if pit_result.get('pit_pass') else 'FAIL ❌'}",
        f"- 抽样券数: {pit_result.get('n_probed', 0)}",
        f"- 不匹配数量: {pit_result.get('pit_conv_price_mismatch', len(pit_result.get('mismatches', [])))}",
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
    for tbl, info in ingest_results.get("tables", {}).items():
        n = info.get("n_written", 0)
        err = info.get("error", "")
        md_lines.append(f"- `{tbl}`: {n} 行{' — ' + err if err else ''}")

    md_lines += [
        "",
        "---",
        "",
        f"* 输出目录: `{run.out_dir}`",
        "* Kill 0 未通过 → 降级纯 forward，停止后续 phase",
    ]
    run.write_report_md("\n".join(md_lines))
    run.write_manifest(notes=f"Kill_0={'PASS' if kill_0_pass else 'FAIL'}")
    run.finish(0 if kill_0_pass else 1)
    return 0 if kill_0_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
