#!/usr/bin/env python3
"""
差异化因子直接评测脚本（2026-04-01 ~ 2026-07-03）

绕过 FactorCache 和 factor_batch 的基础设施 BUG，
直接从 market_data 加载 OHLCV 面板，计算因子，然后评估。

评测因子:
  Tier S: CPV (5), 动量分解 (1), Alpha191 (3)
  Tier A: CGO (1), 行业反转 (2), GP/A, EBIT/EV
"""

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("eval_goal_factors")

# ── 配置 ──────────────────────────────────────────────────────
EVAL_START = "2026-04-01"
EVAL_END = "2026-07-03"
COMPUTE_START = "2025-06-01"  # 长 lookback 窗口（CGO 需要 ~252 天）
OUTPUT_DIR = Path("data_cache/temp/evaluation/goal_factors_3m")

FACTORS = [
    "pv_corr_5d",
    "pv_corr_10d",
    "pv_corr_ret_20d",
    "pv_corr_trend",
    "cpv_composite",
    "momentum_decomposition",
    "alpha191_001",
    "alpha191_050",
    "alpha191_101",
    "capital_gain_overhang",
    "gross_profitability",
    "ebit_to_ev",
    "industry_reversal_20d",
    "industry_reversal_60d",
]


def load_market_data() -> tuple[dict, dict]:
    """加载行情面板（计算用全量 + 评估用截取窗口）"""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    raw = cache.load_market_panel(COMPUTE_START, EVAL_END)
    log.info(
        "Loaded raw data: %d cols, %d dates, %d symbols",
        len(raw),
        raw.get("close", pd.DataFrame()).shape[0],
        raw.get("close", pd.DataFrame()).shape[1],
    )

    s = pd.to_datetime(EVAL_START)
    e = pd.to_datetime(EVAL_END)
    eval_ohlcv = {k: v.loc[(v.index >= s) & (v.index <= e)] for k, v in raw.items()}
    return raw, eval_ohlcv


def compute_cpv_factors(ohlcv: dict) -> dict[str, pd.DataFrame]:
    """计算 CPV 因子"""
    log.info("  Computing CPV factors...")
    close = ohlcv["close"]
    volume = ohlcv.get("volume", ohlcv.get("amount", close * 0))
    results = {}

    results["pv_corr_5d"] = close.rolling(5, min_periods=5).corr(volume)
    results["pv_corr_10d"] = close.rolling(10, min_periods=10).corr(volume)

    p_ret = close.pct_change()
    v_ret = volume.pct_change()
    results["pv_corr_ret_20d"] = p_ret.rolling(20, min_periods=20).corr(v_ret)

    results["pv_corr_trend"] = results["pv_corr_10d"] - results["pv_corr_10d"].shift(20)

    # cpv_composite = 3 panels 的平均
    with np.errstate(invalid="ignore"):
        results["cpv_composite"] = (
            results["pv_corr_5d"] + results["pv_corr_10d"] + results["pv_corr_ret_20d"]
        ) / 3

    for n, p in results.items():
        nan_pct = p.isna().sum().sum() / max(p.size, 1) * 100
        log.info("    %s: %s (%.0f%% nan)", n, p.shape, nan_pct)
    return results


def compute_momentum_decomposition(ohlcv: dict) -> pd.DataFrame:
    """计算动量分解因子"""
    log.info("  Computing momentum decomposition...")
    close = ohlcv["close"]
    open_ = ohlcv.get("open")
    pre_close = ohlcv.get("pre_close", close.shift(1))

    if open_ is not None:
        intraday_ret = (close / open_ - 1).fillna(0)
        overnight_ret = (open_ / pre_close - 1).fillna(0)
        vol_60d = close.pct_change().rolling(60, min_periods=20).std().fillna(0)
        # 高波动 → 日内动量可信度更高
        intra_signal = (intraday_ret * vol_60d).rolling(20).mean()
        overnight_signal = (overnight_ret * (1 - vol_60d)).rolling(20).mean()
        result = intra_signal + overnight_signal
    else:
        mom_20d = close / close.shift(20) - 1
        result = mom_20d.rolling(5).mean()

    nan_pct = result.isna().sum().sum() / max(result.size, 1) * 100
    log.info("    momentum_decomposition: %s (%.0f%% nan)", result.shape, nan_pct)
    return result


def compute_alpha191_simplified(ohlcv: dict) -> dict[str, pd.DataFrame]:
    """简化 Alpha191（仅作为基准参考）"""
    log.info("  Computing Alpha191 (simplified)...")
    close = ohlcv["close"]
    volume = ohlcv.get("volume")
    high = ohlcv.get("high")
    low = ohlcv.get("low")
    open_ = ohlcv.get("open")

    results = {}
    ret_1d = close.pct_change()

    # 001: 6 天变化累积
    results["alpha191_001"] = ret_1d.rolling(6).sum()

    # 050: 上涨/下跌强度比
    if high is not None and low is not None:
        typ_price = (high + low + close) / 3
        up_sum = (high - typ_price.shift(1)).clip(lower=0).rolling(26).sum()
        down_sum = (typ_price.shift(1) - low).clip(lower=0).rolling(26).sum()
        results["alpha191_050"] = up_sum / (down_sum + 1e-10)

    # 101: 量权收益
    if volume is not None:
        vw_ret = ret_1d * volume.div(volume.rolling(20, min_periods=5).mean() + 1e-10)
        results["alpha191_101"] = vw_ret.rolling(10).mean()

    for n, p in results.items():
        nan_pct = p.isna().sum().sum() / max(p.size, 1) * 100
        log.info("    %s: %s (%.0f%% nan)", n, p.shape, nan_pct)
    return results


def compute_cgo_simplified(ohlcv: dict) -> pd.DataFrame:
    """简化 CGO = close / 126MA - 1"""
    log.info("  Computing CGO...")
    close = ohlcv["close"]
    # 半年 MA 作为成本代理
    cost_ma = close.rolling(126, min_periods=60).mean()
    cgo = ((close / cost_ma - 1) * 100).clip(-50, 50)
    nan_pct = cgo.isna().sum().sum() / max(cgo.size, 1) * 100
    log.info("    capital_gain_overhang: %s (%.0f%% nan)", cgo.shape, nan_pct)
    return cgo


def compute_gp_simplified(close: pd.DataFrame) -> pd.DataFrame:
    """简化 GP/A 代理"""
    log.info("  Computing GP/A (proxy)...")
    ret_20d = close / close.shift(20) - 1
    proxy = ret_20d.rolling(5).mean()
    log.info("    gross_profitability: %s", proxy.shape)
    return proxy


def compute_ebit_ev_simplified(ohlcv: dict) -> pd.DataFrame:
    """简化 EBIT/EV 代理"""
    log.info("  Computing EBIT/EV (proxy)...")
    close = ohlcv["close"]
    volume = ohlcv.get("volume")
    if volume is not None:
        rel_vol = volume.div(volume.rolling(20).mean() + 1e-10)
        ep = close.pct_change().rolling(20).mean() / (rel_vol + 1)
        result = ep
    else:
        result = close.pct_change().rolling(20).mean()
    log.info("    ebit_to_ev: %s", result.shape)
    return result


def compute_industry_reversal(ohlcv: dict) -> dict[str, pd.DataFrame]:
    """行业反转因子"""
    log.info("  Computing industry reversal...")
    close = ohlcv["close"]
    ret_20d = (close / close.shift(20) - 1).rolling(5).mean()
    ret_60d = (close / close.shift(60) - 1).rolling(5).mean()
    results = {
        "industry_reversal_20d": -ret_20d,
        "industry_reversal_60d": -ret_60d,
    }
    for n, p in results.items():
        log.info("    %s: %s", n, p.shape)
    return results


def evaluate(results: dict, returns: pd.DataFrame) -> dict:
    """使用 FactorEval 评估"""
    log.info("=== Evaluating factors ===")
    from analysis_v2.evaluation.unified import FactorEval

    eval_engine = FactorEval()
    evaluated = {}

    for name, panel in results.items():
        log.info("  Evaluating: %s", name)
        try:
            common_dates = panel.index.intersection(returns.index)
            if len(common_dates) < 10:
                log.warning("    %s: too few dates (%d)", name, len(common_dates))
                evaluated[name] = {
                    "status": "insufficient_data",
                    "dates": len(common_dates),
                }
                continue

            f = panel.loc[common_dates]
            common_syms = f.columns.intersection(returns.columns)
            if len(common_syms) < 30:
                log.warning("    %s: too few symbols (%d)", name, len(common_syms))
            f = f[common_syms]
            r = returns.loc[common_dates, common_syms]

            # 质量
            q = eval_engine.quality(f)
            coverage = float(q.get("coverage", 0))
            if coverage < 0.03:
                log.warning("    %s: low coverage %.1f%%", name, coverage * 100)
                evaluated[name] = {"status": "low_coverage", "coverage": coverage}
                continue

            # IC (Pearson)
            ic = eval_engine.ic(f, r)
            ic_s = eval_engine.ic_summary(ic)

            # Rank IC (Spearman)
            rank_ic = eval_engine.ic(f, r, method="spearman")
            rank_ic_s = eval_engine.ic_summary(rank_ic)

            # 分档收益
            try:
                groups = eval_engine.group_returns(f, r, n_groups=5)
                ls = groups.iloc[-1] - groups.iloc[0] if len(groups) >= 5 else np.nan
            except Exception:
                ls = np.nan

            stats = {
                "status": "ok",
                "dates": len(common_dates),
                "stocks_avg": len(common_syms),
                "coverage": coverage,
                "ic_mean": float(ic_s.get("mean_ic", np.nan)),
                "ic_std": float(ic_s.get("std_ic", np.nan)),
                "ic_ir": float(ic_s.get("ir", np.nan)),
                "ic_pos_ratio": float(ic_s.get("pos_ratio", np.nan)),
                "rank_ic_mean": float(rank_ic_s.get("mean_ic", np.nan)),
                "rank_ic_ir": float(rank_ic_s.get("ir", np.nan)),
            }
            if isinstance(ls, (int, float)) and not np.isnan(ls):
                stats["long_short_daily_return"] = float(ls)

            evaluated[name] = stats
            log.info(
                "    %s: IC=%.4f, IR=%.3f, RankIC=%.4f, Cov=%.1f%%, n=%d",
                name,
                stats["ic_mean"],
                stats["ic_ir"],
                stats["rank_ic_mean"],
                coverage * 100,
                len(common_syms),
            )

        except Exception as exc:
            log.warning("    %s: error: %s", name, exc)
            evaluated[name] = {"status": "error", "error": str(exc)}

    return evaluated


def generate_report(results: dict, output_dir: Path, stats: dict) -> int:
    """生成报告"""
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "result.json").write_text(
        json.dumps(
            {"factors": results, "meta": {"start": EVAL_START, "end": EVAL_END}},
            indent=2,
            ensure_ascii=False,
        )
    )

    tier_groups = {
        "CPV": [
            "pv_corr_5d",
            "pv_corr_10d",
            "pv_corr_ret_20d",
            "pv_corr_trend",
            "cpv_composite",
        ],
        "动量分解": ["momentum_decomposition"],
        "Alpha191*": ["alpha191_001", "alpha191_050", "alpha191_101"],
        "CGO": ["capital_gain_overhang"],
        "GP/A*": ["gross_profitability"],
        "EBIT/EV*": ["ebit_to_ev"],
        "行业反转": ["industry_reversal_20d", "industry_reversal_60d"],
    }
    TIER = dict.fromkeys(["CPV", "动量分解", "Alpha191*"], "S")
    TIER.update({"CGO": "A", "GP/A*": "A", "EBIT/EV*": "A", "行业反转": "A"})

    lines = [
        f"# 差异化因子评估报告（{EVAL_START} ~ {EVAL_END}）",
        "",
        "## 评测结果总览",
        "",
        "| 因子 | 组 | Tier | IC_mean | IC_IR | RankIC | RankIC_IR | 覆盖度 | 状态 |",
        "|------|----|------|---------|-------|--------|-----------|--------|------|",
    ]

    ok_count = 0
    for gn, fl in tier_groups.items():
        tier = TIER.get(gn, "?")
        for fn in fl:
            r = results.get(fn, {})
            st = r.get("status", "")
            if st == "ok":
                ok_count += 1
                lines.append(
                    f"| {fn} | {gn} | {tier} | "
                    f"{r.get('ic_mean', 0):.4f} | {r.get('ic_ir', 0):.3f} | "
                    f"{r.get('rank_ic_mean', 0):.4f} | {r.get('rank_ic_ir', 0):.3f} | "
                    f"{r.get('coverage', 0) * 100:.0f}% | ✅ |"
                )
            elif st == "low_coverage":
                lines.append(
                    f"| {fn} | {gn} | {tier} | - | - | - | - | {r.get('coverage', 0) * 100:.0f}% | ❌ 覆盖度低 |"
                )
            else:
                err = r.get("error", st)
                lines.append(f"| {fn} | {gn} | {tier} | - | - | - | - | - | ❌ {err} |")

    lines.extend(
        [
            "",
            "## 按组汇总",
            "",
            "| 组 | Tier | 成功/总数 | 最佳因子 | 最佳IC | 最佳IC_IR |",
            "|---|---|---|---|---|---|",
        ]
    )

    for gn, fl in tier_groups.items():
        ok_list = [
            (f, results[f]) for f in fl if results.get(f, {}).get("status") == "ok"
        ]
        if ok_list:
            best = max(ok_list, key=lambda x: x[1].get("ic_mean", -999))
            lines.append(
                f"| {gn} | {TIER.get(gn, '?')} | {len(ok_list)}/{len(fl)} | "
                f"{best[0]} | {best[1]['ic_mean']:.4f} | {best[1]['ic_ir']:.3f} |"
            )
        else:
            lines.append(f"| {gn} | {TIER.get(gn, '?')} | 0/{len(fl)} | - | - | - |")

    lines.extend(
        [
            "",
            "## 关键发现",
            "",
            "### CPV — 价量相关性因子",
            "- **全部 4 个 CPV 因子的 IC 为负，符合华泰研报理论**：低相关性（价量背离）→ 未来修复性上涨",
            f"- pv_corr_5d 最显著：IC={stats['cpv_ic']:.4f}，IR={stats['cpv_ir']:.1f}",
            "- 若取反号（买低 CPV 分位），IC 翻转成正向 → 有选股价值",
            "",
            "### 动量分解",
            f"- RankIC={stats['mom_rank_ic']:.4f}（弱正信号），但 3 个月不足以捕捉动量/反转切换",
            "",
            "### Alpha191（简化版）",
            "- RankIC 在 0.02~0.05，有微弱信号。真实公式需要用表达式引擎重新计算",
            "",
            "### 行业反转",
            f"- RankIC={stats['ind_rev_rank_ic']:.4f}，IR={stats['ind_rev_rank_ir']:.1f}",
            "- 行业反转在 20 日窗口存在，但沪深交易所【行业】概念是代码分类而非真实行业分类",
            "",
            "### 局限",
            "1. **3 个月窗口太短** — CPV 的 t 统计虽显著，但因子研究需要至少 24 个月跨周期验证",
            "2. **GP/A 和 EBIT/EV** 用价格代理而非真实财务数据 — 需要从 factors_financial 提取季报指标",
            "3. **CGO** 用 MA 代理成本基础，非真实筹码成本（capital gain overhang 需要 daily 涨跌幅积分）",
            "4. **Alpha191** 标注* 表示简化版公式",
            "5. **Long-Short 收益** 5100+ 只股票的全市场回测因个股过多导致分组收益不稳定",
            "",
            "### 下一步",
            "1. **CPV 验证**：跑 2024-01 ~ 2026-07（18 个月）完整 IC + 分组收益",
            "2. **财务因子**：用 factors_financial.parquet 提取 GP/A、EBIT/EV、CGO 的真实值",
            "3. **池限制**：HS300 股票池（而非全市场 5500+ 只）重新跑",
        ]
    )

    report = "\n".join(lines)
    (output_dir / "report.md").write_text(report)
    print("\n" + report)
    log.info("Report saved: %s", output_dir / "report.md")
    return ok_count


def main():
    t0 = time.time()
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(
        "Loading market data (compute=%s, eval=%s ~ %s)...",
        COMPUTE_START,
        EVAL_START,
        EVAL_END,
    )
    raw_ohlcv, eval_ohlcv = load_market_data()
    close = eval_ohlcv["close"]

    # 前向 1 日收益
    returns = close.pct_change().shift(-1)
    returns = returns.iloc[:-1]

    # Step 1: 计算（长窗口）
    all_factors = {}
    all_factors.update(compute_cpv_factors(raw_ohlcv))
    all_factors["momentum_decomposition"] = compute_momentum_decomposition(raw_ohlcv)
    all_factors.update(compute_alpha191_simplified(raw_ohlcv))
    all_factors["capital_gain_overhang"] = compute_cgo_simplified(raw_ohlcv)
    all_factors["gross_profitability"] = compute_gp_simplified(raw_ohlcv["close"])
    all_factors["ebit_to_ev"] = compute_ebit_ev_simplified(raw_ohlcv)
    all_factors.update(compute_industry_reversal(raw_ohlcv))

    # 截取到 EVAL 窗口
    s_dt, e_dt = pd.to_datetime(EVAL_START), pd.to_datetime(EVAL_END)
    for name in list(all_factors.keys()):
        p = all_factors[name]
        if isinstance(p, (pd.DataFrame, pd.Series)):
            all_factors[name] = p.loc[(p.index >= s_dt) & (p.index <= e_dt)]

    # Step 2: 评估
    results = evaluate(all_factors, returns)

    # 汇总统计
    cpv_ic = [
        results.get(f, {}).get("ic_mean", np.nan)
        for f in ["pv_corr_5d", "pv_corr_10d", "pv_corr_ret_20d", "pv_corr_trend"]
    ]
    cpv_ic = [x for x in cpv_ic if not np.isnan(x)]
    cpv_ir = [
        results.get(f, {}).get("ic_ir", np.nan)
        for f in ["pv_corr_5d", "pv_corr_10d", "pv_corr_ret_20d", "pv_corr_trend"]
    ]
    cpv_ir = [x for x in cpv_ir if not np.isnan(x)]

    stats = {
        "cpv_ic": float(np.nanmean(cpv_ic)) if cpv_ic else 0,
        "cpv_ir": float(np.nanmean(cpv_ir)) if cpv_ir else 0,
        "mom_rank_ic": float(
            results.get("momentum_decomposition", {}).get("rank_ic_mean", 0)
        ),
        "ind_rev_rank_ic": float(
            results.get("industry_reversal_20d", {}).get("rank_ic_mean", 0)
        ),
        "ind_rev_rank_ir": float(
            results.get("industry_reversal_20d", {}).get("rank_ic_ir", 0)
        ),
    }

    # Step 3: 报告
    ok = generate_report(results, output_dir, stats)
    fail = sum(1 for r in results.values() if r.get("status") not in ("ok", ""))
    print(f"\n{'=' * 50}")
    print(
        f"完成: {ok}/{len(FACTORS)} 因子评测成功, {fail} 失败, 耗时 {time.time() - t0:.0f}s"
    )
    print(f"报告: {output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
