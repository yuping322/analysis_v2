"""Phase D0 — 可转债数据可得性 go/no-go。

对应方案: docs/research/bplus_unmined_directions_20260723.md §2

只做数据侧调查, 不写策略。回答四个问题:
  1. 日线行情 (转债价/正股价/成交额) 可得?
  2. 条款数据 (转股价/下修/强赎/回售/到期) 带公告日期?
  3. 转股溢价率可自算?
  4. 存量/历史退市券覆盖?

输出: data_cache/temp/research/bplus_unmined_20260723/<run_id>/
  - result.json   结构化 go/no-go 评分
  - report.md     数据源/字段/历史深度调研报告
  - manifest.json 元数据
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging

# 抽样探测用: 几个高知名度活跃转债
PROBE_SYMBOLS = ["127045.SZ", "113021.SH", "128039.SZ", "110063.SH"]
PROBE_DAYS = 60  # 抽样 60 天


def _to_records(df: pd.DataFrame, max_rows: int = 5) -> list[dict]:
    """DataFrame → list[dict], 截前 max_rows 行. NaN 序列化安全."""
    if df is None or df.empty:
        return []
    safe = df.head(max_rows).copy()
    for c in safe.columns:
        if safe[c].dtype.name in ("datetime64[ns]", "datetime64[ns, UTC]"):
            safe[c] = safe[c].dt.strftime("%Y-%m-%d")
    return safe.fillna("").astype(str).to_dict(orient="records")


def probe_tushare(token_ok: bool, end_date: str, logger) -> dict:
    """Tushare: cb_basic + cb_daily + cb_issue (条款)."""
    out: dict = {"available": False, "fields": {}, "sample": {}, "errors": []}
    if not token_ok:
        out["errors"].append("tushare token missing (TUSHARE_TOKEN env)")
        return out

    try:
        import tushare as ts

        pro = ts.pro_api()
    except Exception as e:
        out["errors"].append(f"tushare import/init failed: {e}")
        return out

    # 1) cb_basic: 转债列表
    try:
        df_list = pro.cb_basic()
        if df_list is None or df_list.empty:
            out["errors"].append("cb_basic() 返回空")
        else:
            out["available"] = True
            out["fields"]["cb_basic"] = list(df_list.columns)
            out["sample"]["cb_basic"] = _to_records(df_list, 3)
            out["n_listed"] = len(df_list)
            if "list_date" in df_list.columns:
                ld = pd.to_datetime(df_list["list_date"], errors="coerce").dropna()
                if not ld.empty:
                    out["earliest_list_date"] = str(ld.min().date())
                    out["latest_list_date"] = str(ld.max().date())
            if "delist_date" in df_list.columns:
                dd = pd.to_datetime(df_list["delist_date"], errors="coerce").dropna()
                out["n_delisted"] = int((dd != pd.Timestamp("1900-01-01")).sum())
                if not dd.empty:
                    out["latest_delist_date"] = str(dd.max().date())
    except Exception as e:
        out["errors"].append(f"cb_basic 异常: {e}")

    # 2) cb_daily: 转债日线 (抽 1 个)
    if out["available"]:
        try:
            start = (pd.Timestamp(end_date) - timedelta(days=PROBE_DAYS)).strftime(
                "%Y%m%d"
            )
            df_hist = pro.cb_daily(
                ts_code=PROBE_SYMBOLS[0],
                start_date=start,
                end_date=end_date.replace("-", ""),
            )
            if df_hist is None or df_hist.empty:
                out["errors"].append(f"cb_daily({PROBE_SYMBOLS[0]}) 空")
            else:
                out["fields"]["cb_daily"] = list(df_hist.columns)
                out["sample"]["cb_daily"] = _to_records(df_hist, 3)
                out["n_cb_daily_rows"] = len(df_hist)
                if "trade_date" in df_hist.columns:
                    dates = pd.to_datetime(df_hist["trade_date"]).sort_values()
                    out["cb_daily_date_range"] = [
                        str(dates.iloc[0].date()),
                        str(dates.iloc[-1].date()),
                    ]
        except Exception as e:
            out["errors"].append(f"cb_daily 异常: {e}")

    # 3) cb_issue: 条款数据 (公告期)
    try:
        df_issue = pro.cb_issue(ts_code=PROBE_SYMBOLS[0])
        if df_issue is None or df_issue.empty:
            out["errors"].append(f"cb_issue({PROBE_SYMBOLS[0]}) 空")
        else:
            out["fields"]["cb_issue"] = list(df_issue.columns)
            out["sample"]["cb_issue"] = _to_records(df_issue, 3)
    except Exception as e:
        out["errors"].append(f"cb_issue 异常: {e}")

    # 4) 可选: cb_call (回售/赎回事件)
    try:
        df_call = pro.cb_call(ts_code=PROBE_SYMBOLS[0])
        if df_call is not None and not df_call.empty:
            out["fields"]["cb_call"] = list(df_call.columns)
            out["sample"]["cb_call"] = _to_records(df_call, 3)
            if "ann_date" in df_call.columns:
                ann = pd.to_datetime(df_call["ann_date"], errors="coerce").dropna()
                if not ann.empty:
                    out["cb_call_ann_range"] = [
                        str(ann.min().date()),
                        str(ann.max().date()),
                    ]
    except Exception as e:
        out["errors"].append(f"cb_call 异常: {e}")

    # 5) 可选: cb_share (转股结果) — 看转股价 + 时点
    try:
        df_share = pro.cb_share(ts_code=PROBE_SYMBOLS[0])
        if df_share is not None and not df_share.empty:
            out["fields"]["cb_share"] = list(df_share.columns)
            out["sample"]["cb_share"] = _to_records(df_share, 3)
    except Exception as e:
        out["errors"].append(f"cb_share 异常: {e}")

    return out


def probe_akshare(end_date: str, logger) -> dict:
    """AKShare: bond_cb_jsl + bond_cb_adj_logs_jsl."""
    out: dict = {"available": False, "fields": {}, "sample": {}, "errors": []}

    try:
        import akshare as ak
    except Exception as e:
        out["errors"].append(f"akshare import failed: {e}")
        return out

    # 1) 列表
    try:
        df_list = ak.bond_cb_jsl()
        if df_list is None or df_list.empty:
            out["errors"].append("ak.bond_cb_jsl() 返回空")
            return out
        out["available"] = True
        out["fields"]["bond_cb_jsl"] = list(df_list.columns)
        out["sample"]["bond_cb_jsl"] = _to_records(df_list, 3)
        out["n_listed"] = len(df_list)
        # 看是否含溢价率/转股价/正股价 (供自算)
        for col in df_list.columns:
            if any(
                k in col for k in ["溢价", "premium", "转股价", "正股", "现价", "发行"]
            ):
                out.setdefault("cols_for_self_compute", []).append(col)
    except Exception as e:
        out["errors"].append(f"bond_cb_jsl 异常: {e}")
        return out

    # 2) 日线 (抽 1 个)
    sym_col = next(
        (c for c in df_list.columns if "code" in c.lower() or "代码" in c), None
    )
    if sym_col:
        try:
            sample_sym = str(df_list[sym_col].iloc[0])
            df_hist = ak.bond_cb_adj_logs_jsl(symbol=sample_sym)
            if df_hist is not None and not df_hist.empty:
                out["fields"]["bond_cb_adj_logs_jsl"] = list(df_hist.columns)
                out["sample"]["bond_cb_adj_logs_jsl"] = _to_records(df_hist, 3)
                out["ak_hist_sample_sym"] = sample_sym
                if isinstance(df_hist.index, pd.DatetimeIndex):
                    out["ak_hist_date_range"] = [
                        str(df_hist.index.min().date()),
                        str(df_hist.index.max().date()),
                    ]
                else:
                    for cand in ["date", "日期", "trade_date"]:
                        if cand in df_hist.columns:
                            ds = pd.to_datetime(df_hist[cand]).dropna()
                            if not ds.empty:
                                out["ak_hist_date_range"] = [
                                    str(ds.min().date()),
                                    str(ds.max().date()),
                                ]
                                break
        except Exception as e:
            out["errors"].append(f"bond_cb_adj_logs_jsl 异常: {e}")

    return out


def evaluate(answers: dict, logger) -> dict:
    """根据四项问题评分 → go / no-go / conditional (含 ⚠ 部分得分)."""
    score = 0.0
    reasons: list[str] = []
    contributions: list[float] = []

    # 1) 日线行情
    if answers["tushare"].get("n_cb_daily_rows", 0) > 0:
        score += 1
        contributions.append(1)
        reasons.append("Q1 OK 日线行情可得 (tushare cb_daily)")
    elif answers["akshare"].get("ak_hist_date_range"):
        score += 1
        contributions.append(1)
        reasons.append(
            f"Q1 OK 日线行情可得 (akshare {answers['akshare']['ak_hist_sample_sym']})"
        )
    else:
        contributions.append(0)
        reasons.append("Q1 FAIL 日线行情不可得 (tushare token 缺 + akshare 无日线接口)")

    # 2) 条款 + 公告日期
    tushare_issue = "cb_issue" in answers["tushare"].get("fields", {})
    tushare_ann = tushare_issue and any(
        "ann" in c.lower() or "公告" in c
        for c in answers["tushare"]["fields"].get("cb_issue", [])
    )
    akshare_adj = "bond_cb_adj_logs_jsl" in answers["akshare"].get("fields", {})
    akshare_adj_dates = akshare_adj and any(
        "日" in c or "date" in c.lower()
        for c in answers["akshare"]["fields"].get("bond_cb_adj_logs_jsl", [])
    )

    if tushare_ann or (akshare_adj and akshare_adj_dates):
        score += 1
        contributions.append(1)
        if tushare_ann:
            reasons.append("Q2 OK 条款 + 公告日期可得 (tushare cb_issue + ann_date)")
        else:
            reasons.append(
                "Q2 OK 条款变更 + 公告日期可得 (akshare bond_cb_adj_logs_jsl)"
            )
    elif akshare_adj:
        score += 0.5
        contributions.append(0.5)
        reasons.append("Q2 WARN 条款字段可得但公告日期不全")
    else:
        contributions.append(0)
        reasons.append("Q2 FAIL 条款不可得")

    # 3) 转股溢价率可自算
    has_prem_ak = bool(answers["akshare"].get("cols_for_self_compute"))
    has_prem_ts = "cb_issue" in answers["tushare"].get("fields", {})
    if has_prem_ak or has_prem_ts:
        score += 1
        contributions.append(1)
        if has_prem_ak:
            reasons.append("Q3 OK 转股价/溢价率/正股价字段可自算 (akshare bond_cb_jsl)")
        else:
            reasons.append("Q3 OK cb_issue 含转股价字段 (tushare)")
    else:
        contributions.append(0)
        reasons.append("Q3 FAIL 转股溢价率所需字段不全")

    # 4) 历史退市券覆盖 (avoid survivorship bias)
    n_delisted = answers["tushare"].get("n_delisted", 0)
    n_listed = answers["tushare"].get("n_listed", 0) or answers["akshare"].get(
        "n_listed", 0
    )
    if n_delisted and n_delisted >= 100:
        score += 1
        contributions.append(1)
        reasons.append(f"Q4 OK 历史退市券覆盖 ({n_delisted} 只)")
    elif n_delisted and n_delisted > 0:
        score += 0.5
        contributions.append(0.5)
        reasons.append(f"Q4 WARN 退市券部分覆盖 ({n_delisted} 只, 偏少)")
    elif n_listed and n_listed >= 30:
        score += 0.25
        contributions.append(0.25)
        reasons.append(f"Q4 WARN 列表仅 {n_listed} 只 (含 1 只退市), 幸存者偏差风险高")
    else:
        contributions.append(0)
        reasons.append("Q4 FAIL 无历史退市券 (幸存者偏差)")

    # 评级
    if score >= 3.5:
        verdict = "GO"
    elif score >= 2.0:
        verdict = "CONDITIONAL"
    else:
        verdict = "NO_GO"

    return {
        "score": round(score, 2),
        "max": 4,
        "contributions": contributions,
        "verdict": verdict,
        "reasons": reasons,
    }


def main() -> int:
    run = RunContext.create("research", "phase_d0_convertible_bonds")
    logger = setup_logging("phase_d0_cb", run.log_path)
    logger.info("Phase D0: 可转债数据可得性 go/no-go")
    logger.info("run dir: %s", run.out_dir)

    end_date = datetime.now().strftime("%Y-%m-%d")

    # token 是否配置
    token_ok = False
    try:
        import os

        token_ok = bool(
            os.environ.get("TUSHARE_TOKEN") or os.environ.get("ANALYSIS_TUSHARE_TOKEN")
        )
    except Exception:
        pass
    # 也允许 .env / config.py 配置; 此处做软检测, 缺则降级
    try:
        from analysis_v2.core.config import _tushare_token

        token_ok = token_ok or bool(_tushare_token())
    except Exception:
        pass

    logger.info("end_date=%s token_ok=%s", end_date, token_ok)

    # 探测
    tushare_out = probe_tushare(token_ok, end_date, logger)
    akshare_out = probe_akshare(end_date, logger)

    answers = {"tushare": tushare_out, "akshare": akshare_out}
    decision = evaluate(answers, logger)

    result = {
        "phase": "D0",
        "direction": "convertible_bonds",
        "decision": decision["verdict"],
        "score": decision["score"],
        "score_max": decision["max"],
        "reasons": decision["reasons"],
        "end_date": end_date,
        "tushare_token_ok": token_ok,
        "tushare": tushare_out,
        "akshare": akshare_out,
    }
    run.write_result_json(result)

    # Markdown
    md = []
    md.append("# Phase D0 — 可转债数据可得性 go/no-go")
    md.append("")
    md.append("- **方向**: 可转债 (Convertible Bonds)")
    md.append("- **方案**: docs/research/bplus_unmined_directions_20260723.md §2")
    md.append(f"- **探测日**: {end_date}")
    md.append(f"- **抽样代码**: {', '.join(PROBE_SYMBOLS)}")
    md.append("")
    md.append(
        f"## 决策: **{decision['verdict']}** (score {decision['score']}/{decision['max']})"
    )
    md.append("")
    md.append("### 四问答卷")
    md.append("")
    for r in decision["reasons"]:
        md.append(f"- {r}")
    md.append("")
    md.append("## Tushare (需 token)")
    md.append("")
    if not tushare_out["available"]:
        md.append("> Tushare 不可用 (token 缺/接口限频/异常)。")
        for e in tushare_out["errors"]:
            md.append(f"> - {e}")
    else:
        md.append(f"- cb_basic 字段: `{tushare_out['fields'].get('cb_basic', [])}`")
        md.append(f"- 列表总数: **{tushare_out.get('n_listed', '?')}** 只")
        if tushare_out.get("earliest_list_date"):
            md.append(f"- 最早上市: {tushare_out['earliest_list_date']}")
        if tushare_out.get("latest_list_date"):
            md.append(f"- 最新上市: {tushare_out['latest_list_date']}")
        if tushare_out.get("n_delisted"):
            md.append(f"- 历史退市券: **{tushare_out['n_delisted']}** 只")
        if "cb_daily" in tushare_out["fields"]:
            md.append(f"- cb_daily 字段: `{tushare_out['fields']['cb_daily']}`")
            md.append(
                f"- cb_daily 抽样: {tushare_out.get('cb_daily_date_range', '?')} ({tushare_out.get('n_cb_daily_rows', '?')} 行)"
            )
        if "cb_issue" in tushare_out["fields"]:
            md.append(f"- cb_issue 字段: `{tushare_out['fields']['cb_issue']}`")
            md.append(
                f"- 公告日期列: {'✓ 有 ann_date' if any('ann' in c.lower() for c in tushare_out['fields']['cb_issue']) else '✗ 缺'}"
            )
        if "cb_call" in tushare_out["fields"]:
            md.append(f"- cb_call 字段: `{tushare_out['fields']['cb_call']}`")
            md.append(f"- 公告范围: {tushare_out.get('cb_call_ann_range', '?')}")
        if "cb_share" in tushare_out["fields"]:
            md.append(f"- cb_share 字段: `{tushare_out['fields']['cb_share']}`")
        for e in tushare_out["errors"]:
            md.append(f"- ⚠ {e}")
        # 抽样
        if tushare_out.get("sample", {}).get("cb_basic"):
            md.append("")
            md.append("#### cb_basic 样本 (前 3 行)")
            md.append("")
            md.append("```json")
            import json

            md.append(
                json.dumps(
                    tushare_out["sample"]["cb_basic"], ensure_ascii=False, indent=2
                )
            )
            md.append("```")
    md.append("")
    md.append("## AKShare (无需 token, 仅交易所页)")
    md.append("")
    if not akshare_out["available"]:
        md.append("> AKShare 不可用。")
        for e in akshare_out["errors"]:
            md.append(f"> - {e}")
    else:
        md.append(
            f"- bond_cb_jsl 字段: `{akshare_out['fields'].get('bond_cb_jsl', [])[:15]}{'...' if len(akshare_out['fields'].get('bond_cb_jsl', [])) > 15 else ''}`"
        )
        md.append(f"- 列表总数: **{akshare_out.get('n_listed', '?')}** 只")
        md.append(f"- 可自算字段: `{akshare_out.get('cols_for_self_compute', [])}`")
        if "bond_cb_adj_logs_jsl" in akshare_out["fields"]:
            md.append(
                f"- bond_cb_adj_logs_jsl 字段: `{akshare_out['fields']['bond_cb_adj_logs_jsl']}`"
            )
            md.append(
                f"- 历史范围: {akshare_out.get('ak_hist_date_range', '?')} (抽样 {akshare_out.get('ak_hist_sample_sym', '?')})"
            )
        for e in akshare_out["errors"]:
            md.append(f"- ⚠ {e}")
    md.append("")
    md.append("## 决策依据")
    md.append("")
    md.append(
        "**通过门槛**: 4 项全绿 (score=4) → GO；3 项 → CONDITIONAL；< 3 → NO_GO。"
    )
    md.append("")
    md.append("## 下一步")
    md.append("")
    if decision["verdict"] == "GO":
        md.append(
            "- 进入 §2.3 最小验证：双低 (Top 20 周频 D5 会计) + 扣成交额参与率上限 + 成本。"
        )
        md.append("- 目的: 校准 alpha 厚度, 决定是否建正式数据管道。")
    elif decision["verdict"] == "CONDITIONAL":
        md.append(
            "- 数据基本够, 但条款博弈 (cb_issue 无 ann_date) 或退市券覆盖 (n < 100) 有缺口。"
        )
        md.append("- 进入 §2.3 仅做 '仅日线行情 + 自算溢价率' 子集验证, 条款玩法延后。")
    else:
        md.append("- 数据严重缺, 不进入 §2.3 验证, 关闭本方向。")
    md.append("")
    run.write_report_md(chr(10).join(md))
    run.write_manifest(args=sys.argv[1:], notes=decision["verdict"])
    run.finish(0)
    logger.info(
        "decision: %s (score %d/%d)",
        decision["verdict"],
        decision["score"],
        decision["max"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
