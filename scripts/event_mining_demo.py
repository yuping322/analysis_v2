"""Event-Driven Decision Rules Demo — v3 (规则 = SignalBase 子类).

端到端 demo:
  1. 构造 mock 信号 (SignalResult 列表)
  2. 用 SignalOrchestrator 并发跑所有 R01-R10 规则
  3. 报告触发的 ActionSpec

完整方案: docs/design/event_mining_plan.md
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# 让 scripts/ 能 import analysis_v2
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.types import SignalResult
from analysis_v2.signals import ALL_RULE_SIGNAL_NAMES
from analysis_v2.signals.base import SignalRegistry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mock 信号数据 — 模拟各规则的触发场景
# ---------------------------------------------------------------------------


def build_mock_signals() -> tuple[dict[str, list[SignalResult]], list[SignalResult]]:
    """构造 mock 信号 + 子信号结果,让 R01-R10 规则触发。

    Returns:
        (per_symbol_sub_signals, market_sub_signals)
        per_symbol_sub_signals: {symbol: [SignalResult]}  — 子信号结果
        market_sub_signals: [SignalResult]                 — 市场级子信号
    """
    today = "2026-07-08"
    sub: dict[str, list[SignalResult]] = {}

    def add(symbol: str, sig: SignalResult) -> None:
        sub.setdefault(symbol, []).append(sig)

    def add_market(sig: SignalResult) -> None:
        sub.setdefault("__market__", []).append(sig)

    # ---------- 子信号 (R01-R10 调用的) ----------

    # R01 子信号: news_consensus + news_flash_sentiment
    add(
        "600519.SH",
        SignalResult(
            symbol="600519.SH",
            signal_name="news_consensus",
            signal_type="realtime_news",
            direction="buy",
            strength=0.72,
            date=today,
            metadata={"n_sources": 5},
        ),
    )
    add(
        "600519.SH",
        SignalResult(
            symbol="600519.SH",
            signal_name="news_flash_sentiment",
            signal_type="realtime_news",
            direction="buy",
            strength=0.65,
            date=today,
            metadata={"sentiment_score": 0.65},
        ),
    )

    # R02 子信号: stock_news_burst + llm_announcement_alert
    add(
        "000858.SZ",
        SignalResult(
            symbol="000858.SZ",
            signal_name="stock_news_burst",
            signal_type="realtime_news",
            direction="buy",
            strength=0.78,
            date=today,
            metadata={"burst_ratio": 3.5},
        ),
    )
    add(
        "000858.SZ",
        SignalResult(
            symbol="000858.SZ",
            signal_name="llm_announcement_alert",
            signal_type="llm",
            direction="buy",
            strength=0.81,
            date=today,
            metadata={"llm_score": 0.81},
        ),
    )

    # R05 子信号: performance_express_surprise + analyst_upgrade
    add(
        "300750.SZ",
        SignalResult(
            symbol="300750.SZ",
            signal_name="performance_express_surprise",
            signal_type="event",
            direction="buy",
            strength=0.75,
            date=today,
            metadata={"eps_surprise": 0.18},
        ),
    )
    add(
        "300750.SZ",
        SignalResult(
            symbol="300750.SZ",
            signal_name="analyst_upgrade",
            signal_type="news",
            direction="buy",
            strength=0.70,
            date=today,
            metadata={"new_rating": "买入"},
        ),
    )

    # R06 子信号: restricted_unlock
    add(
        "000001.SZ",
        SignalResult(
            symbol="000001.SZ",
            signal_name="restricted_unlock",
            signal_type="event",
            direction="neutral",
            strength=0.55,
            date=today,
            metadata={"unlock_shares_pct": 0.12},
        ),
    )

    # R07 子信号: equity_pledge
    add(
        "002415.SZ",
        SignalResult(
            symbol="002415.SZ",
            signal_name="equity_pledge",
            signal_type="event",
            direction="sell",
            strength=0.62,
            date=today,
            metadata={"pledge_ratio": 0.78},
        ),
    )

    # R08 子信号: llm_announcement_alert (sell)
    add(
        "600036.SH",
        SignalResult(
            symbol="600036.SH",
            signal_name="llm_announcement_alert",
            signal_type="llm",
            direction="sell",
            strength=0.83,
            date=today,
            metadata={"llm_score": -0.83},
        ),
    )

    # R09 子信号: news_drought
    add(
        "601318.SH",
        SignalResult(
            symbol="601318.SH",
            signal_name="news_drought",
            signal_type="news",
            direction="neutral",
            strength=0.65,
            date=today,
            metadata={"drought_days": 8},
        ),
    )

    # R04 子信号: news_flash_rate + market_news_intensity (市场级)
    add_market(
        SignalResult(
            symbol="__market__",
            signal_name="news_flash_rate",
            signal_type="realtime_news",
            direction="buy",
            strength=0.78,
            date=today,
            metadata={"total_flash": 187, "n_sources": 9},
        )
    )
    add_market(
        SignalResult(
            symbol="__market__",
            signal_name="market_news_intensity",
            signal_type="realtime_news",
            direction="buy",
            strength=0.65,
            date=today,
            metadata={"total": 187},
        )
    )

    # R10 子信号: market_event_density
    add_market(
        SignalResult(
            symbol="csi500",
            signal_name="market_event_density",
            signal_type="timing",
            direction="buy",
            strength=0.82,
            date=today,
            metadata={"density_5d": 22, "pool": "csi500"},
        )
    )

    return sub, sub.get("__market__", [])


# ---------------------------------------------------------------------------
# 规则评估 (mock 模式: 直接调规则.detect(sub_signals))
# ---------------------------------------------------------------------------


def evaluate_rules_with_mocks(
    sub_signals: dict[str, list[SignalResult]],
    market_sub_signals: list[SignalResult],
) -> list[dict[str, Any]]:
    """手动注入子信号到规则实例,模拟真实 detect() 路径。

    真实生产路径走 SignalOrchestrator,这里为了 demo 跳过数据源调用,
    直接 mock 子信号返回值。
    """
    triggered: list[dict[str, Any]] = []

    # 准备: 把 market 子信号注入到 __market__ key
    sub_signals["__market__"] = market_sub_signals

    for rule_name in ALL_RULE_SIGNAL_NAMES:
        rule_cls = SignalRegistry.get(rule_name)
        rule_instance = rule_cls(data_source=None)  # mock data_source, 子信号直接 mock

        # 判断规则是市场级还是个股级
        if rule_name in (
            "rule_r04_news_intensity_surge",
            "rule_r10_event_density_attack",
        ):
            symbol_to_test = "__market__"
            # market 信号都在 __market__ key 下
            sub_for_rule = sub_signals.get(symbol_to_test, [])
        else:
            # 个股规则: 在所有 symbol 上跑一遍
            sub_for_rule = []
            symbol_to_test = None

        # 规则需要自己跑子信号; 但 demo 里我们 mock 子信号结果
        # 简化: 我们手动调子信号的 detect, 把结果注入规则实例, 再调规则的 detect
        # 但规则的 detect 内部会再跑子信号, 会绕过 mock
        #
        # 解决: 在 demo 里直接 monkey-patch 规则的子信号实例的 detect 返回值
        #
        # 更简单: 直接调用规则的 detect(), 传入 mock 子信号作为 data_source 缓存

        # 这里我们用更简洁的方式: 把 mock 子信号注入为 data_source 的 get_* 方法
        # 但这很复杂。改用更直接的方式:

        # 方式 2: monkey-patch 规则的内部子信号 detect() 返回值
        _inject_sub_signal_mocks(rule_instance, sub_signals)

        try:
            if symbol_to_test:
                df = rule_instance.detect(symbol_to_test, end_date="2026-07-08")
            else:
                # 个股规则: 对每个有信号的 symbol 跑
                df_results = []
                for sym, _sigs in sub_signals.items():
                    if sym == "__market__":
                        continue
                    df = rule_instance.detect(sym, end_date="2026-07-08")
                    if df is not None and not df.empty:
                        df_results.append((sym, df))
                if not df_results:
                    continue
                # 取第一个触发的 symbol
                sym, df = df_results[0]
                symbol_to_test = sym

            if df is not None and not df.empty:
                row = df.iloc[0]
                triggered.append(
                    {
                        "rule_id": row.metadata.get("rule_id", rule_name),
                        "symbol": symbol_to_test,
                        "action": row.metadata.get("action", "?"),
                        "direction": row.direction,
                        "strength": float(row.strength),
                        "reason": row.metadata.get("reason", ""),
                        "source_signals": row.metadata.get("source_signals", []),
                        "metadata": {
                            k: v
                            for k, v in row.metadata.items()
                            if k
                            not in (
                                "rule_id",
                                "action",
                                "source_signals",
                                "reason",
                                "confidence",
                            )
                        },
                        "confidence": row.metadata.get("confidence", 0.0),
                        "timestamp": str(row.date),
                    }
                )
        except Exception as e:
            logger.warning("Rule %s failed: %s", rule_name, e)

    return triggered


def _inject_sub_signal_mocks(
    rule_instance: Any, sub_signals: dict[str, list[SignalResult]]
) -> None:
    """monkey-patch 规则实例的内部子信号 detect, 返回 mock 结果。

    关键: 用 (symbol, signal_name) 联合索引,避免同名信号被覆盖
    (e.g. R02 和 R08 都用 llm_announcement_alert, 但 symbol 不同)。

    规则实例有这些属性 (从 v3 实现):
        _consensus, _sentiment  (R01)
        _burst, _llm            (R02)
        _policy                 (R03)
        _rate, _intensity       (R04)
        _earnings, _upgrade     (R05)
        _unlock                 (R06)
        _pledge                 (R07)
        _llm                    (R08)
        _drought                (R09)
        _density                (R10)
    """
    import pandas as _pd

    # 按 (symbol, signal_name) 联合索引 — 避免同名信号被覆盖
    by_combo: dict[tuple[str, str], SignalResult] = {}
    for _sym, sigs in sub_signals.items():
        for s in sigs:
            # 用 s.symbol (SignalResult 自身的 symbol) 作为 key 第一部分
            by_combo[(s.symbol, s.signal_name)] = s

    # market 级信号额外按 pool 名索引 (csi500/hs300/csi1000)
    if "__market__" in sub_signals:
        for s in sub_signals["__market__"]:
            by_combo[(s.symbol, s.signal_name)] = s

    def _mock_detect_factory(sig_name: str):
        def _mock_detect(symbol, end_date=None):
            # 1. 精确查 (symbol, sig_name)
            if symbol:
                sr = by_combo.get((symbol, sig_name))
                if sr is not None:
                    return _pd.DataFrame(
                        [
                            {
                                "date": sr.date,
                                "type": sig_name,
                                "direction": sr.direction,
                                "strength": sr.strength,
                                "metadata": dict(sr.metadata),
                            }
                        ]
                    )
            # 2. 兼容 market 子信号 (symbol 可能是 "__market__", 实际存储是 "csi500")
            for alias in ("__market__", "csi500", ""):
                sr = by_combo.get((alias, sig_name))
                if sr is not None:
                    return _pd.DataFrame(
                        [
                            {
                                "date": sr.date,
                                "type": sig_name,
                                "direction": sr.direction,
                                "strength": sr.strength,
                                "metadata": dict(sr.metadata),
                            }
                        ]
                    )
            return _pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        return _mock_detect

    # Patch 所有可能的子信号属性
    for attr_name, sig_name in [
        ("_consensus", "news_consensus"),
        ("_sentiment", "news_flash_sentiment"),
        ("_burst", "stock_news_burst"),
        ("_llm", "llm_announcement_alert"),
        ("_policy", "policy_benefit"),
        ("_rate", "news_flash_rate"),
        ("_intensity", "market_news_intensity"),
        ("_earnings", "performance_express_surprise"),
        ("_upgrade", "analyst_upgrade"),
        ("_unlock", "restricted_unlock"),
        ("_pledge", "equity_pledge"),
        ("_drought", "news_drought"),
        ("_density", "market_event_density"),
    ]:
        if hasattr(rule_instance, attr_name):
            sub = getattr(rule_instance, attr_name)
            sub.detect = _mock_detect_factory(sig_name)


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------


def write_report_md(
    out_dir: Path,
    actions: list[dict[str, Any]],
    duration_s: float,
) -> None:
    md_path = out_dir / "report.md"
    lines: list[str] = []
    lines.append("# Event-Driven Decision Rules Demo Report (v3)")
    lines.append("")
    lines.append(f"> Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"> Duration: {duration_s:.2f}s")
    lines.append(
        f"> Rules evaluated: {len(ALL_RULE_SIGNAL_NAMES)} (R01-R10, 规则 = SignalBase 子类)"
    )
    lines.append("")

    if not actions:
        lines.append("_No actions triggered._")
    else:
        # 按 priority (目前没有 priority 字段, 按 rule_id 排序)
        sorted_actions = sorted(actions, key=lambda a: a["rule_id"])

        lines.append(f"## Triggered Actions ({len(actions)})")
        lines.append("")
        lines.append(
            "| Rule | Symbol | Action | Direction | Strength | Confidence | Source Signals | Reason |"
        )
        lines.append("|---|---|---|---|---:|---:|---|---|")
        for a in sorted_actions:
            sigs = ", ".join(f"`{s}`" for s in a["source_signals"])
            reason = a["reason"].replace("|", "\\|")
            lines.append(
                f"| {a['rule_id']} | `{a['symbol']}` | `{a['action']}` | "
                f"{a['direction']} | {a['strength']:.2f} | {a['confidence']:.2f} | "
                f"{sigs} | {reason} |"
            )
        lines.append("")

        lines.append("## Action Distribution")
        lines.append("")
        action_counts: dict[str, int] = {}
        for a in actions:
            action_counts[a["action"]] = action_counts.get(a["action"], 0) + 1
        for action, cnt in sorted(action_counts.items()):
            lines.append(f"- `{action}`: {cnt}")
        lines.append("")

    # 规则覆盖
    triggered_ids = {a["rule_id"] for a in actions}
    lines.append("## Rule Coverage")
    lines.append("")
    lines.append(
        f"- Triggered: {len(triggered_ids)}/{len(ALL_RULE_SIGNAL_NAMES)} rules"
    )
    missing = sorted(set(ALL_RULE_SIGNAL_NAMES) - triggered_ids)
    if missing:
        lines.append(f"- Not triggered: {', '.join(missing)}")
    lines.append("")
    lines.append(
        "> **R03** 需要 policy_benefit + 行业 sentiment > 0(本 demo 未注入 policy_benefit)"
    )
    lines.append(
        "> **R06** 需要 restricted_unlock + PB > 5(PB 由真实数据源提供, mock 未注入)"
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", md_path)


def write_result_json(
    out_dir: Path, actions: list[dict[str, Any]], duration_s: float
) -> None:
    triggered_rule_ids = {a["rule_id"] for a in actions}
    # ALL_RULE_SIGNAL_NAMES 是 signal name (rule_r0X_...), rule_id 是 R0X
    all_rule_ids = {name.split("_")[1].upper() for name in ALL_RULE_SIGNAL_NAMES}
    result = {
        "actions": actions,
        "summary": {
            "total": len(actions),
            "by_action": {},
            "by_rule": {},
            "coverage": f"{len(triggered_rule_ids)}/{len(all_rule_ids)}",
        },
        "all_rule_names": ALL_RULE_SIGNAL_NAMES,
        "all_rule_ids": sorted(all_rule_ids),
        "triggered_rule_ids": sorted(triggered_rule_ids),
        "missing_rule_ids": sorted(all_rule_ids - triggered_rule_ids),
    }
    for a in actions:
        result["summary"]["by_action"][a["action"]] = (
            result["summary"]["by_action"].get(a["action"], 0) + 1
        )
        result["summary"]["by_rule"][a["rule_id"]] = (
            result["summary"]["by_rule"].get(a["rule_id"], 0) + 1
        )

    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_manifest(out_dir: Path, duration_s: float, params: dict[str, Any]) -> None:
    git_sha = "unknown"
    try:
        git_sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=Path(__file__).resolve().parent.parent,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        pass

    manifest = {
        "run_id": out_dir.name,
        "command": "scripts/event_mining_demo.py",
        "version": "v3",
        "params": params,
        "duration_seconds": round(duration_s, 3),
        "exit_code": 0,
        "git_sha": git_sha,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Event-driven decision rules demo (v3)"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="输出目录, 默认 data_cache/temp/event_mining/demo_<ts>/",
    )
    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(f"data_cache/temp/event_mining/demo_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[demo v3] output -> {out_dir.absolute()}")

    t0 = time.time()

    # 1. 构造 mock 子信号
    sub_signals, market_sub_signals = build_mock_signals()
    print(
        f"[demo v3] mock sub-signals: {sum(len(v) for v in sub_signals.values())} total"
    )
    print(
        f"[demo v3] rules: {len(ALL_RULE_SIGNAL_NAMES)} (R01-R10, 规则 = SignalBase 子类)"
    )

    # 2. 评估所有规则
    actions = evaluate_rules_with_mocks(sub_signals, market_sub_signals)

    duration_s = time.time() - t0
    print(f"\n[demo v3] triggered {len(actions)} actions in {duration_s:.2f}s")
    for a in sorted(actions, key=lambda x: x["rule_id"]):
        print(
            f"  {a['rule_id']:6s} {a['symbol']:20s} {a['action']:22s} strength={a['strength']:.2f}"
        )

    # 3. 写出 3 个文件
    write_result_json(out_dir, actions, duration_s)
    write_report_md(out_dir, actions, duration_s)
    write_manifest(
        out_dir,
        duration_s,
        {
            "version": "v3",
            "rule_count": len(ALL_RULE_SIGNAL_NAMES),
        },
    )

    print(f"\n[demo v3] ✓ done -> {out_dir.absolute()}")
    print(f"[demo v3]   {out_dir.absolute()}/report.md")
    print(f"[demo v3]   {out_dir.absolute()}/result.json")
    print(f"[demo v3]   {out_dir.absolute()}/manifest.json")

    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    sys.exit(main())
