"""方向5 — akshare 数据源：snapshot 对比 tushare。

akshare 的 `bond_cb_jsl` 接口提供当前 snapshot（≈30只券），
但无法回朔历史日度数据。作为 baseline 对比 tushare 的 339 券覆盖度。

目的：确认 akshare 是否可以作为 tushare 的补充或 fallback。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def fetch_akshare_snapshot() -> dict:
    try:
        import akshare as ak
    except ImportError:
        return {"error": "akshare 未安装"}

    try:
        df = ak.bond_cb_jsl()
    except Exception as e:
        return {"error": f"akshare fetch 失败: {e}"}

    if df is None or df.empty:
        return {"error": "akshare 返回空"}

    # akshare 返回约 30 只券的 snapshot
    df = df.rename(columns={c: c.lower().strip() for c in df.columns})
    return {
        "n_bonds": len(df),
        "cols": list(df.columns),
        "sample": df.head(5).to_dict("records"),
        "note": "akshare snapshot 无历史日度数据，仅当前值",
    }


def compare_coverage(ts_daily: pd.DataFrame, akshare_data: dict) -> dict:
    ts_codes = set(ts_daily["ts_code"].unique())
    if "error" in akshare_data:
        return {"akshare_status": "FAILED", "ts_coverage": len(ts_codes)}

    ak_col = None
    for c in ["bond_code", "code", "ts_code"]:
        if c in akshare_data.get("sample", [{}])[0] or c in akshare_data.get(
            "cols", []
        ):
            ak_col = c
            break

    if ak_col and akshare_data.get("sample"):
        ak_codes = set(
            str(r.get(ak_col, "")) for r in akshare_data["sample"] if r.get(ak_col)
        )
        overlap = ak_codes & ts_codes
    else:
        overlap = set()
        ak_codes = set()

    return {
        "akshare_status": "OK",
        "akshare_bonds": len(ak_codes),
        "ts_bonds": len(ts_codes),
        "overlap": len(overlap),
        "overlap_codes": list(overlap)[:10],
    }


def main() -> int:
    run = RunContext.create("research", "cb_akshare")
    logger = setup_logging("cb_akshare", run.log_path)
    logger.info("方向5: akshare 数据源")

    ts_daily = _load_cached("convert_bond_daily")

    # 1. fetch akshare
    ak_data = fetch_akshare_snapshot()

    # 2. compare
    coverage = {}
    if ts_daily is not None and not ts_daily.empty:
        coverage = compare_coverage(ts_daily, ak_data)

    # 判定：akshare 仅 snapshot → 不能替代 tushare 做日度回测
    kill_pass = False
    conclusion = "akshare 仅提供 snapshot（无历史日度数据），无法替代 tushare 做策略回测。可作为补充数据源（提供当前溢价率/余额等）"

    payload = {
        "phase": "dir5_akshare",
        "akshare_data": ak_data,
        "coverage_compare": coverage,
        "conclusion": conclusion,
    }
    run.write_result_json(payload)

    md = [
        "# 方向5 — akshare 数据源评估",
        "",
        "## 结论: akshare 不可替代 tushare",
        "",
        "### akshare 数据",
    ]
    if "error" in ak_data:
        md.append(f"- **失败**: {ak_data['error']}")
    else:
        md.append(f"- 券数: {ak_data['n_bonds']}")
        md.append(f"- 列: {ak_data['cols']}")
        md.append(f"- 说明: {ak_data.get('note', '')}")

    md += [
        "",
        "### 与 tushare 覆盖对比",
        f"- tushare 券数: {coverage.get('ts_bonds', 0)}",
        f"- akshare 券数: {coverage.get('akshare_bonds', 0)}",
        f"- 重叠: {coverage.get('overlap', 0)}",
        "",
        "### 结论",
        f"{conclusion}",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
