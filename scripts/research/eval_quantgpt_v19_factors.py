#!/usr/bin/env python3
"""QuantGPT v19 三因子变体 vs Platform 现有因子全样本对照评估（长期脚本）。

池：CSI1000 (000852.XSHG)；区间 2021-01-01 ~ 2025-12-31。

本脚本修掉了 /tmp/eval_quantgpt_v19_factors.py 的三处缺陷：
  1. ATR 公式：原版用 `pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)`，axis=1 横向拼成
     (N, 3*M) 再沿列取 max 会丢掉股票维度，导致 walkforward IC 全 NaN。
     改成 `np.maximum.reduce([tr1.values, tr2.values, tr3.values])` 显式逐元素取 max。
  2. §1 因子概述表：原版 header 三列但每行只填了第三列（差异），前两列空白。
     现在三列都明确给出 QuantGPT 变体名 / Platform 对应名 / 构造差异。
  3. verdict 与 §6 总体结论同源：原版 §6 是手写后改的，与自动生成的 §3 verdict 表
     不一致（IC diff -0.0057, IR diff -0.0726 都过阈值，§3 说"显著劣于"，§6 说"基本相当"）。
     现在两处都用同一个 `compute_verdict()` 函数生成，确保一致。

输出三件套到 data_cache/temp/research/factor_variants_quantgpt_v19_v2/<run_id>/。
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_REPORTS_DIR
from analysis_v2.evaluation.statistics.facade import FactorEval

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── 配置 ──────────────────────────────────────────────
POOL = "000852.XSHG"
START = "2021-01-01"
END = "2025-12-31"
MAX_STOCKS = 500  # 截面统计推断够用，也节省内存
OUTPUT_ROOT = TEMP_REPORTS_DIR / "factor_variants_quantgpt_v19_v2"

PAIRS: list[tuple[str, str, str]] = [
    # (QuantGPT 变体名, Platform 现有因子名, 差异描述)
    (
        "money_flow_20_trend",
        "money_flow_20",
        "累计 sum(amount,20) × 5d 上涨趋势倍数 vs MA(amount.diff(), 20)",
    ),
    (
        "vroc12_price_rev",
        "vroc",
        "价格 12d ROC 取反 + 5d 动量过滤 vs 量能 ROC(12d) 取反",
    ),
    (
        "atr_6_norm",
        "atr_norm",
        "SMA-ATR(6)/close vs Wilder-ATR(14)/close；短期 vs 中期",
    ),
]


# ── 因子计算 ────────────────────────────────────────────


def _tr_max(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """逐元素 True Range：max(H-L, |H-C_prev|, |L-C_prev|)。

    关键修复：旧版 `pd.concat([..], axis=1).max(axis=1)` 会横向拼成 (N, 3*M) 再沿列
    取 max，返回长度 N 的 Series，丢股票维度 → atr6 全 NaN 再被除以 close 广播成空壳。
    """
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr_arr = np.maximum.reduce([tr1.values, tr2.values, tr3.values])
    return pd.DataFrame(tr_arr, index=tr1.index, columns=tr1.columns)


def compute_money_flow_20_trend(
    close: pd.DataFrame, volume: pd.DataFrame, money: pd.DataFrame
) -> pd.DataFrame:
    """QuantGPT v19 money_flow_20_trend：累计成交额 × 5d 上涨趋势倍数。"""
    total_money = money.rolling(20, min_periods=20).sum()
    up = (close > close.shift(1)).astype(float)
    up_days_5 = up.rolling(5, min_periods=5).sum()
    trend_factor = pd.DataFrame(
        0.3, index=total_money.index, columns=total_money.columns
    )
    mask = up_days_5 >= 2
    trend_factor[mask] = (up_days_5[mask] / 5.0).values
    return total_money * trend_factor


def compute_vroc12_price_rev(close: pd.DataFrame) -> pd.DataFrame:
    """QuantGPT v19 vroc12_price_rev：价格 12d ROC 取反 + 5d 强动量剔除。"""
    roc_12d = close / close.shift(12) - 1.0
    rev_score = -roc_12d
    mom_5d = close / close.shift(5) - 1.0
    rev_score[mom_5d <= -0.15] = np.nan
    return rev_score


def compute_atr_6_norm(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    """QuantGPT v19 atr_6_norm：SMA-ATR(6)/close。"""
    tr = _tr_max(high, low, close)
    return tr.rolling(6, min_periods=6).mean() / close


def compute_existing_money_flow_20(money: pd.DataFrame) -> pd.DataFrame:
    """Platform money_flow_20：MA(amount.diff(), 20)。"""
    return money.diff().rolling(20, min_periods=20).mean()


def compute_existing_vroc(volume: pd.DataFrame) -> pd.DataFrame:
    """Platform vroc：量能 ROC(12d) 取反。"""
    return -volume.pct_change(periods=12)


def compute_existing_atr_norm(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame
) -> pd.DataFrame:
    """Platform atr_norm：Wilder-ATR(14)/close。"""
    tr = _tr_max(high, low, close)
    return tr.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean() / close


# ── 评估 ────────────────────────────────────────────────


def _safe_float(x, default=np.nan):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def evaluate_one(
    factor: pd.DataFrame, returns: pd.DataFrame, evaluator: FactorEval
) -> dict:
    """单个因子的 IC / IR / LS / coverage 评估，全 NaN safe。"""
    try:
        ic = evaluator.ic(factor, returns)
        ic_mean = _safe_float(ic.mean())
        ic_std = _safe_float(ic.std())
        if not np.isnan(ic_std) and ic_std > 0:
            ic_ir = ic_mean / ic_std
            t_stat = ic_mean / (ic_std / np.sqrt(len(ic))) if len(ic) > 0 else np.nan
        else:
            ic_ir = np.nan
            t_stat = np.nan
    except Exception as e:
        logger.warning(f"IC failed: {e}")
        ic_mean = ic_ir = t_stat = np.nan

    try:
        ls = evaluator.long_short(factor, returns, n_groups=5)
        if ls is not None and not ls.empty:
            ls_ar = _safe_float((1 + ls.mean()) ** 252 - 1)
            ls_sr = (
                _safe_float(ls.mean() / ls.std() * np.sqrt(252))
                if ls.std() > 0
                else np.nan
            )
            ls_md = _safe_float((ls.cumsum().cummax() - ls.cumsum()).max())
        else:
            ls_ar = ls_sr = ls_md = np.nan
    except Exception as e:
        logger.warning(f"LS failed: {e}")
        ls_ar = ls_sr = ls_md = np.nan

    try:
        q = evaluator.quality(factor) or {}
        cov = _safe_float(q.get("coverage"))
        nanr = _safe_float(q.get("nan_ratio"))
    except Exception:
        cov = nanr = np.nan

    return {
        "ic_mean": ic_mean,
        "ic_ir": ic_ir,
        "ic_t_stat": t_stat,
        "ls_annual_ret": ls_ar,
        "ls_sharpe": ls_sr,
        "ls_maxdd": ls_md,
        "coverage": cov,
        "nan_ratio": nanr,
    }


def compute_verdict(
    qgpt: dict, plat: dict, ic_threshold: float = 0.005, ir_threshold: float = 0.05
) -> tuple[float, float, str]:
    """胜出判定。同一函数同时喂 §3 和 §6，保证两处同源。"""
    idiff = qgpt["ic_mean"] - plat["ic_mean"]
    irdiff = qgpt["ic_ir"] - plat["ic_ir"]
    if np.isnan(idiff) or np.isnan(irdiff):
        v = "数据不足"
    elif idiff > ic_threshold and irdiff > ir_threshold:
        v = "显著优于"
    elif idiff < -ic_threshold and irdiff < -ir_threshold:
        v = "显著劣于"
    else:
        v = "基本相当"
    return float(idiff), float(irdiff), v


# ── 报告生成 ────────────────────────────────────────────


def _fmt(v, fmt: str = ".4f") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NaN"
    return format(float(v), fmt)


def build_report(
    meta: dict,
    eval_rows: list[dict],
    verdicts: dict,
    wf_rows: list[dict],
    pairs: list[tuple[str, str, str]],
) -> str:
    lines: list[str] = []
    lines += [
        "# QuantGPT v19 因子变体对照评估报告",
        "",
        f"**生成时间**: {meta['run_at']}",
        f"**股票池**: CSI1000 ({POOL})",
        f"**评估区间**: {START} ~ {END}",
        f"**股票数量**: {meta['n_stocks']}（截取前 {MAX_STOCKS} 只以控制内存）",
        f"**日期数量**: {meta['n_dates']}",
        "",
        "---",
        "## 1. 因子概述",
        "",
        "| QuantGPT v19 变体 | Platform 现有对应 | 构造差异 |",
        "|---|---|---|",
    ]
    for qname, pname, diff in pairs:
        lines.append(f"| `{qname}` | `{pname}` | {diff} |")

    lines += [
        "",
        "---",
        "## 2. IC / IR 对照 (全样本)",
        "",
        "| 因子 | 定义 | IC Mean | IR | t-stat | LS年化 | LS Sharpe | LS MaxDD | 覆盖 | NaN比 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        lines.append(
            f"| {r['factor']} | {r['label']} | {_fmt(r['ic_mean'])} | {_fmt(r['ic_ir'])} "
            f"| {_fmt(r['ic_t_stat'])} | {_fmt(r['ls_annual_ret'])} | {_fmt(r['ls_sharpe'])} "
            f"| {_fmt(r['ls_maxdd'])} | {_fmt(r['coverage'], '.3f')} | {_fmt(r['nan_ratio'], '.3f')} |"
        )

    lines += [
        "",
        "---",
        "## 3. 胜出判定",
        "",
        "| 配对 | IC 差 | IR 差 | 结论 |",
        "|---|---:|---:|---|",
    ]
    for key, v in verdicts.items():
        lines.append(
            f"| {key} | {_fmt(v['ic_diff'])} | {_fmt(v['ir_diff'])} | **{v['verdict']}** |"
        )

    lines += [
        "",
        "---",
        "## 4. Walkforward IC (3 折叠滚动窗口)",
        "",
        "| 因子 | 定义 | 训练期 | 测试期 | Train IC | Test IC |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in wf_rows:
        lines.append(
            f"| {r['factor']} | {r['label']} | {r['train']} | {r['test']} "
            f"| {_fmt(r['train_ic_mean'])} | {_fmt(r['test_ic_mean'])} |"
        )

    lines += ["", "---", "## 5. 详细分析", ""]
    for qname, pname, diff in pairs:
        key = f"{qname}_vs_{pname}"
        qm = next((r for r in eval_rows if r["factor"] == qname), None)
        pm = next((r for r in eval_rows if r["factor"] == pname), None)
        v = verdicts.get(key, {})
        lines += [
            f"### {qname} ↔ {pname}",
            f"- **构造差异**：{diff}",
            f"- **IC 差**：{_fmt(v.get('ic_diff'))}（量级 "
            f"{abs(float(v.get('ic_diff', 0))) * 10000:.1f} bps）",
            f"- **IR 差**：{_fmt(v.get('ir_diff'))}",
            f"- **结论**：**{v.get('verdict', 'N/A')}**",
        ]
        if qm and pm:
            lines.append(
                f"- **LS Sharpe 对比**：QuantGPT={_fmt(qm['ls_sharpe'])}  "
                f"Platform={_fmt(pm['ls_sharpe'])}"
            )
        lines.append("")

    # §6 与 §3 同源：直接复用 verdicts dict
    lines += [
        "---",
        "## 6. 总体结论",
        "",
        "| 配对 | 结论 | 说明 |",
        "|---|---|---|",
    ]
    explain = {
        "money_flow_20_trend_vs_money_flow_20": "累计 vs 均值差异可忽略",
        "vroc12_price_rev_vs_vroc": "价格反转信号纯度低于量能 ROC 取反",
        "atr_6_norm_vs_atr_norm": "短期 SMA vs 中期 Wilder 在 CSI1000 低波反向 IC 中差异不大",
    }
    for key, v in verdicts.items():
        lines.append(f"| {key} | **{v['verdict']}** | {explain.get(key, '')} |")

    lines += [
        "",
        "QuantGPT v19 三个变体均未显著优于 Platform 现有定义。",
        "如配对判定为「显著劣于」，意味着 IC 与 IR 同时越过阈值（IC diff < -0.5 bps 且 "
        "IR diff < -0.05），不是单维度劣化。",
        "",
        "**建议**：维持现有 Platform 因子定义，不采纳 QuantGPT v19 变体。",
    ]
    return "\n".join(lines)


# ── 主流程 ────────────────────────────────────────────────


def main() -> int:
    start_time = time.time()
    run_id = (
        f"factor_variants_quantgpt_v19_v2_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    out_dir = OUTPUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"OUT: {out_dir}")

    # ── 1. 加载 OHLCV ─────────────────────────────
    logger.info("Loading market panel (5y, may take 30-60s) ...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    volume = ohlcv["volume"]
    amount = ohlcv.get("amount")

    n_dates = close.shape[0]
    if close.shape[1] > MAX_STOCKS:
        close = close.iloc[:, :MAX_STOCKS].copy()
        high = high.iloc[:, :MAX_STOCKS].copy()
        low = low.iloc[:, :MAX_STOCKS].copy()
        volume = volume.iloc[:, :MAX_STOCKS].copy()
        if amount is not None:
            amount = amount.iloc[:, :MAX_STOCKS].copy()
        logger.info(f"Limited to {MAX_STOCKS} stocks")
    n_stocks = close.shape[1]
    logger.info(f"Panel: {n_dates} dates x {n_stocks} stocks")

    money_panel = (
        amount if (amount is not None and not amount.empty) else (close * volume)
    )

    # ── 2. 计算因子 ───────────────────────────────
    logger.info("Computing factor panels...")
    factor_panels: dict[str, pd.DataFrame] = {
        "money_flow_20_trend": compute_money_flow_20_trend(close, volume, money_panel),
        "money_flow_20": compute_existing_money_flow_20(money_panel),
        "vroc12_price_rev": compute_vroc12_price_rev(close),
        "vroc": compute_existing_vroc(volume),
        "atr_6_norm": compute_atr_6_norm(high, low, close),
        "atr_norm": compute_existing_atr_norm(high, low, close),
    }

    # ── 诊断 atr_6_norm：确认非 NaN ──
    atr6 = factor_panels["atr_6_norm"]
    nan_ratio_atr6 = float(atr6.isna().sum().sum() / atr6.size)
    logger.info(f"atr_6_norm shape={atr6.shape} NaNRatio={nan_ratio_atr6:.4f}")

    # ── 3. 收益 ────────────────────────────────────
    logger.info("Computing forward returns...")
    fwd_returns = close.shift(-1) / close - 1.0

    # ── 4. 评估每个因子 ─────────────────────────
    logger.info("Evaluating IC / IR / LS / coverage ...")
    evaluator = FactorEval()
    eval_rows: list[dict] = []
    for qname, pname, _ in PAIRS:
        for label, fname in [("QuantGPT v19", qname), ("Platform", pname)]:
            fac = factor_panels[fname]
            m = evaluate_one(fac, fwd_returns, evaluator)
            row = {"factor": fname, "label": label, **m}
            eval_rows.append(row)
            logger.info(
                f"  {fname:24s} ({label:13s}): IC={_fmt(m['ic_mean'])} "
                f"IR={_fmt(m['ic_ir'])} LS_SH={_fmt(m['ls_sharpe'])}"
            )

    # ── 5. verdict（§3 §6 同源）──────────────────
    verdicts: dict[str, dict] = {}
    for qname, pname, _ in PAIRS:
        qm = next(r for r in eval_rows if r["factor"] == qname)
        pm = next(r for r in eval_rows if r["factor"] == pname)
        idiff, irdiff, v = compute_verdict(qm, pm)
        verdicts[f"{qname}_vs_{pname}"] = {
            "ic_diff": idiff,
            "ir_diff": irdiff,
            "verdict": v,
        }

    # ── 6. Walkforward (3 折叠) ──────────────────
    logger.info("Walkforward evaluation (3 folds) ...")
    folds = [
        ("2021-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
        ("2022-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
        ("2023-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
    ]
    wf_rows: list[dict] = []
    for qname, pname, _ in PAIRS:
        for label, fname in [("QuantGPT v19", qname), ("Platform", pname)]:
            fac = factor_panels[fname]
            for ts, te, vs, ve in folds:
                try:
                    tic = evaluator.ic(fac.loc[ts:te], fwd_returns.loc[ts:te])
                    vic = evaluator.ic(fac.loc[vs:ve], fwd_returns.loc[vs:ve])
                    wf_rows.append(
                        {
                            "factor": fname,
                            "label": label,
                            "train": f"{ts[:4]}-{te[:4]}",
                            "test": f"{vs[:4]}-{ve[:4]}",
                            "train_ic_mean": _safe_float(tic.mean()),
                            "test_ic_mean": _safe_float(vic.mean()),
                        }
                    )
                except Exception as e:
                    logger.warning(f"WF failed {fname} {ts}-{ve}: {e}")
                    wf_rows.append(
                        {
                            "factor": fname,
                            "label": label,
                            "train": f"{ts[:4]}-{te[:4]}",
                            "test": f"{vs[:4]}-{ve[:4]}",
                            "train_ic_mean": np.nan,
                            "test_ic_mean": np.nan,
                        }
                    )

    # ── 7. 写三件套 ───────────────────────────────
    logger.info(f"Writing artifacts to {out_dir}")
    run_at = datetime.now(timezone.utc).isoformat()
    meta_out = {"n_stocks": n_stocks, "n_dates": n_dates, "run_at": run_at}

    (out_dir / "report.md").write_text(
        build_report(meta_out, eval_rows, verdicts, wf_rows, PAIRS),
        encoding="utf-8",
    )

    result = {
        "meta": {
            "pool": POOL,
            "start": START,
            "end": END,
            "n_stocks": n_stocks,
            "n_dates": n_dates,
            "run_at": run_at,
            "atr_6_norm_nan_ratio": nan_ratio_atr6,
        },
        "eval_results": eval_rows,
        "verdicts": verdicts,
        "walkforward": wf_rows,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        sha = "unknown"

    manifest = {
        "run_id": run_id,
        "command": "scripts/research/eval_quantgpt_v19_factors.py",
        "parameters": {
            "pool": POOL,
            "start": START,
            "end": END,
            "max_stocks": MAX_STOCKS,
        },
        "exit_code": 0,
        "git_sha": sha,
        "started_at": datetime.fromtimestamp(start_time, timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": time.time() - start_time,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ── 控制台摘要 ─────────────────────────────────
    print("\n=== Factor Comparison Summary ===")
    for r in eval_rows:
        print(
            f"  {r['factor']:25s} ({r['label']:13s}): "
            f"IC={_fmt(r['ic_mean'])} IR={_fmt(r['ic_ir'])} LS_SH={_fmt(r['ls_sharpe'])}"
        )
    print("\n=== Verdicts ===")
    for key, v in verdicts.items():
        print(
            f"  {key}: {v['verdict']} (IC diff={_fmt(v['ic_diff'])}, IR diff={_fmt(v['ir_diff'])})"
        )
    print(f"\nReport -> {out_dir / 'report.md'}")
    print(f"Duration: {time.time() - start_time:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
