"""方向 13 — 跨市场验证: 日韩 CB 数据源探测。

目的：确认中国 CB 市场的弱 alpha 是否是特有现象，还是 CB 通用。
策略：
1. akshare 检查 jp_cb / kr_cb 数据接口
2. tushare 是否有港股 CB
3. 如果有数据，对每市场跑同样的双低 baseline

这是数据源诊断脚本：先看有没有数据，再决定是否跑回测。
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


def probe_akshare_jp_cb() -> dict:
    try:
        import akshare as ak
    except ImportError:
        return {"available": False, "error": "akshare 未安装"}

    # 找日本 CB 接口
    jp_funcs = [
        x for x in dir(ak) if "japan" in x.lower() or "jp" in x.lower() or "日本" in x
    ]
    if not jp_funcs:
        return {"available": False, "functions": [], "note": "akshare 无日本 CB 接口"}

    # 尝试 cb 相关接口
    out = {"available": False, "functions": jp_funcs, "test_result": {}}
    for fname in jp_funcs:
        try:
            f = getattr(ak, fname)
            if callable(f):
                df = f()
                if df is not None and not df.empty:
                    out["test_result"][fname] = {
                        "rows": len(df),
                        "cols_sample": list(df.columns)[:8],
                    }
        except Exception as e:
            out["test_result"][fname] = {"error": str(e)[:80]}

    out["available"] = any(
        isinstance(v, dict) and "rows" in v for v in out["test_result"].values()
    )
    return out


def probe_akshare_kr_cb() -> dict:
    try:
        import akshare as ak
    except ImportError:
        return {"available": False, "error": "akshare 未安装"}

    kr_funcs = [
        x for x in dir(ak) if "kr" in x.lower() or "韩国" in x or "korea" in x.lower()
    ]
    if not kr_funcs:
        return {"available": False, "functions": []}

    out = {"available": False, "functions": kr_funcs, "test_result": {}}
    for fname in kr_funcs[:5]:
        try:
            f = getattr(ak, fname)
            if callable(f):
                df = f()
                if df is not None and not df.empty:
                    out["test_result"][fname] = {
                        "rows": len(df),
                        "cols_sample": list(df.columns)[:8],
                    }
        except Exception as e:
            out["test_result"][fname] = {"error": str(e)[:80]}

    out["available"] = any(
        isinstance(v, dict) and "rows" in v for v in out["test_result"].values()
    )
    return out


def probe_hk_cb() -> dict:
    """港股 CB 探测 — tushare 支持吗？"""
    try:
        import tushare as ts

        token = open(".env").read() if Path(".env").exists() else ""
        import os

        if "ANALYSIS_TUSHARE_TOKEN" in os.environ:
            token = os.environ["ANALYSIS_TUSHARE_TOKEN"]
        elif "TUSHARE_TOKEN" in os.environ:
            token = os.environ["TUSHARE_TOKEN"]

        if not token:
            return {"available": False, "error": "no tushare token"}

        pro = ts.pro_api(token)

        # 港股相关
        try:
            df = pro.hk_basic(list_status="L")
            return {
                "available": True,
                "hk_basic": len(df) if df is not None else 0,
                "note": "港股基础数据可用，但无 CB 专用接口",
            }
        except Exception as e:
            return {"available": False, "error": str(e)[:120]}
    except Exception as e:
        return {"available": False, "error": str(e)}


def compare_data_availability() -> dict:
    return {
        "china_cb": {
            "available": True,
            "rows": len(_load_cached("convert_bond_daily"))
            if _load_cached("convert_bond_daily") is not None
            else 0,
            "n_bonds": _load_cached("convert_bond_daily")["ts_code"].nunique()
            if _load_cached("convert_bond_daily") is not None
            else 0,
        },
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir13_cross_market")
    logger = setup_logging("cb_cross", run.log_path)
    logger.info("方向13: 跨市场 CB 数据源探测")

    jp_result = probe_akshare_jp_cb()
    kr_result = probe_akshare_kr_cb()
    hk_result = probe_hk_cb()
    cn_compare = compare_data_availability()

    kill_pass = False
    conclusions = []

    if not jp_result["available"] and not kr_result["available"]:
        conclusions.append("❌ akshare 无日韩 CB 数据接口")
    if not hk_result["available"]:
        conclusions.append("❌ tushare 无港股 CB 数据接口")
    conclusions.append(
        "→ **结论**: 中国 CB alpha 弱是市场特有现象还是 CB 通用，目前无法验证"
    )
    conclusions.append(
        "→ **建议**: 需手动找日本 (e.g., monex.co.jp) 或韩国 (e.g., KRX) 数据源"
    )

    payload = {
        "phase": "dir13_cross_market",
        "kill_pass": kill_pass,
        "japan": jp_result,
        "korea": kr_result,
        "hongkong": hk_result,
        "china_compare": cn_compare,
        "conclusions": conclusions,
    }
    run.write_result_json(payload)

    md = [
        "# 方向13 — 跨市场验证 (日/韩/港 CB 数据源)",
        "",
        "## 结论: 跨市场验证受阻",
        "",
    ]
    md += [f"- **日本**: {jp_result['note']}"]
    md += [
        f"- **韩国**: 有{'可' if kr_result['available'] else '不可'}用接口 ({len(kr_result.get('functions', []))} 个)"
    ]
    md += [f"- **港股**: {hk_result.get('note', hk_result.get('error', 'N/A'))}"]
    md += [
        f"- **中国 (对比)**: {cn_compare['china_cb']['n_bonds']} 券, {cn_compare['china_cb']['rows']} 行"
    ]

    if kr_result["test_result"]:
        md += ["", "### 韩国测试结果"]
        for fname, info in kr_result["test_result"].items():
            md.append(f"- {fname}: {info}")

    md += ["", "### 结论", ""]
    for c in conclusions:
        md.append(f"- {c}")

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
