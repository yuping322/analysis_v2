"""
Phase 0-Q3b: 状态切换前的信号检测

核心问题：在 UP/DOWN/QUIET/HIGH_VOL 切换发生前 1-3 天，
是否存在可观测的提前信号？

方法：
1. 标注所有状态切换事件（按类型）
2. 对齐到 T-5 到 T+5 窗口，看特征演变
3. 找提前量：T-3, T-2, T-1 上各特征的区分度
4. 看能不能构建简单触发条件
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase0_q3b")

OUT_DIR = Path("data_cache/temp/research/phase0_q3")

# CSI 300 数据 + 状态标签
FACTORS_DIR = Path("data_cache/ml_data/factors")

# 特征名（与 Q3 保持一致）
FEATURES = ["ret_5d", "ret_10d", "ret_20d", "ret_60d",
            "vol_5d", "vol_10d", "vol_20d", "vol_60d",
            "skew_20d", "kurt_20d", "atr_ratio", "price_position"]


def load_csi300_with_regime() -> pd.DataFrame:
    """加载 CSI 300 + 状态标签（复用 Q3 缓存）。"""
    df = pd.read_parquet(OUT_DIR / "csi300.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return compute_features_and_regime(df)


def compute_features_and_regime(df: pd.DataFrame) -> pd.DataFrame:
    """计算滚动特征 + 状态标签（复用 Q3 逻辑）。"""
    df = df.copy().sort_values("date")
    df["return"] = df["close"].pct_change()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    for w in [5, 10, 20, 60]:
        df[f"ret_{w}d"] = df["close"].pct_change(w)
        df[f"vol_{w}d"] = df["return"].rolling(w).std() * np.sqrt(252)
        df[f"skew_{w}d"] = df["return"].rolling(w).skew()
        df[f"kurt_{w}d"] = df["return"].rolling(w).kurt()

    df["tr"] = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1)),
        ),
    )
    df["atr_14"] = df["tr"].rolling(14).mean()
    df["atr_ratio"] = df["atr_14"] / df["tr"].rolling(60).mean()
    df["price_position"] = (df["close"] - df["low"].rolling(20).min()) / (
        df["high"].rolling(20).max() - df["low"].rolling(20).min() + 1e-10
    )

    # 状态定义（与 Q3 完全一致）
    vol_70pct = df["vol_20d"].quantile(0.70)
    median_vol = df["vol_20d"].median()

    def _regime(row):
        if pd.isna(row["vol_20d"]) or pd.isna(row["ret_20d"]):
            return None
        if row["vol_20d"] > vol_70pct:
            return "HIGH_VOL"
        if row["ret_20d"] > 0.03 and row["vol_20d"] <= median_vol:
            return "TRENDING_UP"
        if row["ret_20d"] < -0.03 and row["vol_20d"] <= median_vol:
            return "TRENDING_DOWN"
        return "QUIET"

    df["regime"] = df.apply(_regime, axis=1)

    # 压缩命名
    df["regime_short"] = df["regime"].map({
        "TRENDING_UP": "UP",
        "TRENDING_DOWN": "DN",
        "HIGH_VOL": "HV",
        "QUIET": "QT",
    })

    return df


def find_transitions(df: pd.DataFrame) -> pd.DataFrame:
    """标注所有状态切换事件。"""
    df = df.copy()
    df["prev_regime"] = df["regime_short"].shift(1)
    df["transition"] = None

    # 有切换的行
    trans_mask = (df["regime_short"] != df["prev_regime"]) & df["prev_regime"].notna() & df["regime_short"].notna()
    df.loc[trans_mask, "transition"] = (
        df.loc[trans_mask, "prev_regime"] + "→" + df.loc[trans_mask, "regime_short"]
    )

    return df


def analyze_event_study(df: pd.DataFrame) -> dict:
    """事件分析：对齐每个切换事件，看切换前后的特征演变。

    对每种切换类型，计算 T-5 到 T+5 各特征均值。
    """
    ews = df.dropna(subset=["transition"]).copy()

    trans_types = sorted(ews["transition"].unique())
    logger.info("切换事件类型（按频次排序）：")

    trans_counts = ews["transition"].value_counts()
    for tt, cnt in trans_counts.items():
        logger.info("  %s: %d 次 (%.1f%%)", tt, cnt, cnt / len(ews) * 100)

    # 对每种切换类型做事件对齐
    results = {}

    for tt in trans_types:
        # 找到该类型的切换日期
        event_dates = ews[ews["transition"] == tt]["date"].values
        n_events = len(event_dates)

        if n_events < 3:
            logger.info("  跳过 %s（仅 %d 次，样本不足）", tt, n_events)
            continue

        logger.info("\n=== %s (%d 次) ===", tt, n_events)

        # 对每个事件，提取 T-5 到 T+5 窗口的特征
        window_features = {f: [] for f in FEATURES}

        for ev_date in event_dates:
            idx = df[df["date"] == ev_date].index[0]
            window = df.loc[max(0, idx - 5) : min(len(df) - 1, idx + 5)]

            if len(window) < 11:
                continue

            for f in FEATURES:
                if f in window.columns:
                    window_features[f].append(window[f].values[:11])

        if not window_features[FEATURES[0]]:
            continue

        # 计算各特征的均值 + 标准差
        summary = {}
        for f in FEATURES:
            if window_features[f]:
                arr = np.array(window_features[f])
                summary[f] = {
                    "mean": [float(v) for v in np.nanmean(arr, axis=0)],
                    "std": [float(v) for v in np.nanstd(arr, axis=0)],
                    "direction_t3_to_t0": float(np.nanmean(arr[:, 3] - arr[:, 0])),
                    "direction_t2_to_t0": float(np.nanmean(arr[:, 2] - arr[:, 0])),
                    "direction_t1_to_t0": float(np.nanmean(arr[:, 1] - arr[:, 0])),
                }
            else:
                summary[f] = None

        results[tt] = {
            "n_events": n_events,
            "features": summary,
        }

        # 打印关键特征
        print(f"\n--- T-5 → T+5 特征均值（{tt}, N={n_events}）---")
        print(f"{'特征':<25s} {'T-5':>8s} {'T-3':>8s} {'T-1':>8s} {'T=0':>8s} {'T+1':>8s} {'T+3':>8s} {'T+5':>8s}")
        print("-" * 80)
        for f in FEATURES:
            s = summary.get(f)
            if s and s["mean"]:
                mn = s["mean"]
                print(f"{f:<25s} {mn[0]:>8.3f} {mn[2]:>8.3f} {mn[4]:>8.3f} {mn[5]:>8.3f} {mn[6]:>8.3f} {mn[8]:>8.3f} {mn[10]:>8.3f}")

        # 提前量统计
        print(f"\n--- 提前量（切换前 1-3 天的特征变化方向）---")
        print(f"{'特征':<25s} {'T-3→T0':>10s} {'T-2→T0':>10s} {'T-1→T0':>10s}")
        print("-" * 60)
        for f in FEATURES:
            s = summary.get(f)
            if s and s["direction_t3_to_t0"] is not None:
                print(f"{f:<25s} {s['direction_t3_to_t0']:>+10.4f} {s['direction_t2_to_t0']:>+10.4f} {s['direction_t1_to_t0']:>+10.4f}")

    # 切换前的特征区分度
    print("\n\n" + "=" * 80)
    print("切换前 T-1 的特征区分度：哪种切换最容易被识破？")
    print("=" * 80)

    # 收集切换前 1 天的特征值 vs 非切换日的特征值
    non_transition_days = df[df["transition"].isna() & df["regime_short"].notna()].copy()

    for tt in trans_types:
        event_dates = ews[ews["transition"] == tt]["date"].values
        if len(event_dates) < 3:
            continue

        # 切换前 1 天
        t1_df = pd.DataFrame()
        for ev_date in event_dates:
            idx = df[df["date"] == ev_date].index[0]
            if idx > 0:
                t1_row = df.loc[idx - 1, FEATURES].copy()
                t1_row["date"] = df.loc[idx - 1, "date"]
                t1_df = pd.concat([t1_df, t1_row.to_frame().T], ignore_index=True)

        if len(t1_df) < 3:
            continue

        # 对比：非切换日的特征
        baseline = non_transition_days[FEATURES].dropna()

        print(f"\n--- {tt}（N={len(event_dates)}）---")
        print(f"  {'特征':<25s} {'切换前均值':>10s} {'正常日均值':>10s} {'差异':>10s} {'区分度':>8s}")
        print("  " + "-" * 65)
        for f in FEATURES:
            if f not in t1_df.columns or t1_df[f].isna().all():
                continue
            trans_mean = t1_df[f].mean()
            base_mean = baseline[f].mean()
            base_std = baseline[f].std()
            diff = trans_mean - base_mean
            # Cohen's d
            if base_std > 0:
                cohens_d = diff / base_std
            else:
                cohens_d = 0
            print(f"  {f:<25s} {trans_mean:>10.4f} {base_mean:>10.4f} {diff:>+10.4f} {cohens_d:>+7.2f}")

    return results


def find_threshold_triggers(df: pd.DataFrame) -> list[dict]:
    """找切换前的阈值触发条件。

    对每种切换类型，试各特征在不同阈值下能抓到的切换比例。
    目标是找到"当 X 特征超过阈值 Y 时，有 > Z% 概率发生切换"的规则。
    """
    ews = df.dropna(subset=["transition"]).copy()
    non_trans = df[df["transition"].isna() & df["regime_short"].notna()].copy()

    triggers = []
    trans_types = sorted(ews["transition"].unique())

    for tt in trans_types:
        event_dates = ews[ews["transition"] == tt]["date"].values
        n = len(event_dates)
        if n < 3:
            continue

        t1_df = pd.DataFrame()
        for ev_date in event_dates:
            idx = df[df["date"] == ev_date].index[0]
            if idx > 0:
                t1_row = df.loc[idx - 1, FEATURES].copy()
                t1_row["date"] = df.loc[idx - 1, "date"]
                t1_df = pd.concat([t1_df, t1_row.to_frame().T], ignore_index=True)

        if len(t1_df) < 3:
            continue

        # 对每个特征，尝试找切换前与其他状态差异最大的阈值
        for f in FEATURES:
            if f not in t1_df.columns or t1_df[f].isna().all():
                continue
            trans_vals = t1_df[f].dropna().values
            base_vals = non_trans[f].dropna().values

            if len(trans_vals) < 3 or len(base_vals) < 10:
                continue

            # 用四分位数试不同阈值
            qs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
            for q in qs:
                threshold = np.quantile(base_vals, q)
                # 如果切换前均值 > baseline均值, 取 > threshold 作为触发条件
                direction = 1 if np.mean(trans_vals) > np.mean(base_vals) else -1

                if direction > 0:
                    triggered_trans = np.mean(trans_vals > threshold)
                    triggered_base = np.mean(base_vals > threshold)
                else:
                    triggered_trans = np.mean(trans_vals < threshold)
                    triggered_base = np.mean(base_vals < threshold)

                if triggered_trans > 0.6 and triggered_base < 0.3:
                    lifts = triggered_trans / max(triggered_base, 0.01)
                    triggers.append({
                        "transition": tt,
                        "feature": f,
                        "threshold": float(round(threshold, 4)),
                        "direction": ">" if direction > 0 else "<",
                        "trigger_rate_on_transition": float(round(triggered_trans, 3)),
                        "trigger_rate_normal": float(round(triggered_base, 3)),
                        "lift": float(round(lifts, 2)),
                        "n_events": n,
                    })

    # 排序：按 lift 降序
    triggers.sort(key=lambda x: x["lift"], reverse=True)

    if triggers:
        print("\n\n" + "=" * 80)
        print("阈值触发条件（切换前特征值在外尾端时触发）")
        print("=" * 80)
        print(f"{'切换类型':<12s} {'特征':<22s} {'阈值':>8s} {'触发方向':>8s} {'切换日触发率':>12s} {'正常日触发率':>12s} {'lift':>6s} {'N'}")
        print("-" * 80)
        for tgr in triggers[:30]:
            print(f"{tgr['transition']:<12s} {tgr['feature']:<22s} "
                  f"{tgr['threshold']:>8.4f} {tgr['direction']:>8s} "
                  f"{tgr['trigger_rate_on_transition']:>11.0%} "
                  f"{tgr['trigger_rate_normal']:>11.0%} "
                  f"{tgr['lift']:>5.1f}x {tgr['n_events']}")

    # 汇总最有效触发条件
    print("\n\n=== 最有效的切换预警信号 ===")
    for tt in trans_types:
        tt_triggers = [t for t in triggers if t["transition"] == tt and t["lift"] > 2]
        tt_triggers.sort(key=lambda x: x["trigger_rate_on_transition"], reverse=True)
        if tt_triggers:
            best = tt_triggers[0]
            print(f"  {tt:12s}: 当 {best['feature']} {best['direction']} {best['threshold']:.3f} 时 "
                  f"切换发生概率提升 {best['lift']:.1f}x "
                  f"（抓{best['trigger_rate_on_transition']:.0%}的切换，正常日误报{best['trigger_rate_normal']:.0%}）")

    return triggers


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Phase 0-Q3b: 状态切换前的信号检测")
    print("=" * 80)

    # 1. 加载数据 + 计算状态
    df = load_csi300_with_regime()
    logger.info("数据加载完成：%d 行", len(df))

    # 2. 标注切换
    df = find_transitions(df)

    # 3. 切换统计
    ews = df.dropna(subset=["transition"])
    logger.info("切换事件总数：%d（%.1f%% 的交易日）", len(ews), len(ews) / len(df) * 100)

    # 4. 事件分析（特征演变）
    results = analyze_event_study(df)

    # 5. 阈值触发条件
    triggers = find_threshold_triggers(df)

    # 6. 具体场景分析：从 LOW_VOL QUIET 进入趋势/高波
    #    这是 "拐点进场" 最有价值的时间窗口
    print("\n\n" + "=" * 80)
    print("重点关注：QUIET → 趋势/高波的提前信号")
    print("=" * 80)

    for from_state, to_states in [("QT→UP", ["UP"]), ("QT→DN", ["DN"]), ("QT→HV", ["HV"])]:
        trans_name = from_state
        tt_triggers = [t for t in triggers if t["transition"] == trans_name]
        tt_triggers.sort(key=lambda x: x["trigger_rate_on_transition"], reverse=True)

        if tt_triggers:
            n_ev = tt_triggers[0]["n_events"]
            print(f"\n{trans_name} (N={n_ev}):")
            for t in tt_triggers[:5]:
                print(f"  当 {t['feature']:<22s} {t['direction']:>1s}{t['threshold']:>8.4f}: "
                      f"抓{t['trigger_rate_on_transition']:.0%}的切换 "
                      f"(误报{t['trigger_rate_normal']:.0%}, lift={t['lift']:.1f}x)")

    # 7. 日期级别的切换标记表
    print("\n\n" + "=" * 80)
    print("切换日期明细（最近 60 个切换事件）")
    print("=" * 80)
    recent = ews[["date", "transition", "prev_regime", "regime_short",
                  "close", "ret_20d", "vol_20d", "price_position"]].tail(60)
    for _, row in recent.iterrows():
        print(f"  {row['date'].date():12s} {row['transition']:8s}  "
              f"close={row['close']:.0f}  ret20d={row['ret_20d']:+.3f}  "
              f"vol20d={row['vol_20d']:.3f}  pos={row['price_position']:.2f}")

    # 保存结果
    output = {
        "n_transition_events": int(len(ews)),
        "transition_rate": float(len(ews) / len(df)),
        "transition_type_counts": ews["transition"].value_counts().to_dict(),
        "best_triggers": [
            {
                "transition": t["transition"],
                "feature": t["feature"],
                "threshold": t["threshold"],
                "direction": t["direction"],
                "trigger_rate_on_transition": t["trigger_rate_on_transition"],
                "trigger_rate_normal": t["trigger_rate_normal"],
                "lift": t["lift"],
            }
            for t in triggers[:20]
        ],
    }

    with open(OUT_DIR / "q3b_transition_triggers.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    # 保存含切换标记的完整数据
    out_cols = ["date", "close", "return", "regime", "regime_short",
                "prev_regime", "transition"] + FEATURES
    df[[c for c in out_cols if c in df.columns]].to_csv(
        OUT_DIR / "csi300_with_transitions.csv", index=False
    )
    logger.info("数据已保存：%s", OUT_DIR)

    return df, results, triggers


if __name__ == "__main__":
    main()
