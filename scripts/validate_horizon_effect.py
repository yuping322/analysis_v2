"""验证不同 horizon 下动量信号的表现

多日期多窗口交叉验证，看哪个时间窗口最优。
"""

import re

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
from analysis_v2.core.theme_config import ThemeRegistry

# ── 配置 ──
MOMENTUM_LOOKBACK = 20
BREAKOUT_THRESHOLD = 1.00
VOLUME_CONFIRMATION = 1.00
MARKET_DATA_GLOB = "data_cache/market_data/daily/stock_daily/*/*.parquet"

JUDGMENT_DATES = ["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"]
HORIZONS = [20, 60, 120]

print("=" * 72)
print("  动量信号 — 多日期多窗口交叉验证")
print("=" * 72)

reg = ThemeRegistry()
concept_themes = [t for t in reg.list_themes() if not t.startswith("行业_")]
baskets = {t: [s.lower() for s in reg.get_basket(t)] for t in concept_themes}
print(f"  概念主题: {len(concept_themes)} 个\n")

all_results = []

for jd in JUDGMENT_DATES:
    year = jd[:4]
    raw_path = f"data_cache/factors/{year}/{jd}/factors_raw_daily.parquet"

    try:
        raw_df = duckdb.sql(
            f"SELECT * FROM read_parquet('{raw_path}') WHERE symbol IS NOT NULL"
        ).fetchdf()
    except Exception:
        print(f"  ⚠️ {jd}: raw_daily 不可用")
        continue

    raw_df["symbol"] = raw_df["symbol"].str.lower()

    # 解析 lag 列: 按 lag 序号排序
    close_cols = sorted(
        [c for c in raw_df.columns if re.match(r"^raw_daily_close_lag\d+$", c)],
        key=lambda x: int(re.search(r"(\d+)", x).group(1)),
    )
    vol_cols = sorted(
        [c for c in raw_df.columns if re.match(r"^raw_daily_volume_lag\d+$", c)],
        key=lambda x: int(re.search(r"(\d+)", x).group(1)),
    )

    # 需要 lag0 (当天) + lag1~lag20 (回溯)
    needed_close = close_cols[: MOMENTUM_LOOKBACK + 1]  # lag0 + lag1..lagMOMENTUM
    needed_vol = vol_cols[: MOMENTUM_LOOKBACK + 1]

    if (
        len(needed_close) < MOMENTUM_LOOKBACK + 1
        or len(needed_vol) < MOMENTUM_LOOKBACK + 1
    ):
        print(f"  ⚠️ {jd}: 数据不足 (close={len(needed_close)}, vol={len(needed_vol)})")
        continue

    close_vals = raw_df[needed_close].values
    vol_vals = raw_df[needed_vol].values

    # 动量信号: 当前价 (lag0) 超过过去20天 (lag1..lag20) 最高价
    current_close = close_vals[:, 0]
    past_close = close_vals[:, 1:]
    max_20d = np.nanmax(past_close, axis=1)

    current_vol = vol_vals[:, 0]
    past_vol = vol_vals[:, 1:]
    avg_vol_20d = np.nanmean(past_vol, axis=1)

    mask = (current_close > max_20d * BREAKOUT_THRESHOLD) & (
        current_vol > avg_vol_20d * VOLUME_CONFIRMATION
    )
    momentum_stocks = raw_df[mask]["symbol"].tolist()

    n_total = len(raw_df)
    n_momentum = len(momentum_stocks)
    print(
        f"  📅 {jd}: {n_total} stocks, {n_momentum} momentum ({n_momentum / n_total * 100:.1f}%)"
    )

    # 生成判断
    judgments = []
    seen_syms = set()
    for sym in momentum_stocks:
        for theme, basket in baskets.items():
            if sym in basket:
                key = f"{sym}|{theme}"
                if key not in seen_syms:
                    judgments.append(
                        JudgmentRecord(
                            run_id=f"horizon_test_{jd}",
                            date=jd,
                            symbol=sym,
                            theme=theme,
                            exposure="long",
                            causal_chain="momentum_breakout",
                            confidence=0.5,
                            action="buy",
                        )
                    )
                    seen_syms.add(key)
                break

    if not judgments:
        print("    → 无主题内信号")
        continue

    print(f"    → {len(judgments)} judgments")

    log = JudgmentLog()
    log._conn.execute(f"DELETE FROM judgments WHERE run_id = 'horizon_test_{jd}'")
    log._conn.execute(
        "DELETE FROM outcomes WHERE judgment_id NOT IN (SELECT id FROM judgments)"
    )
    log.record(judgments)

    ids = (
        log._conn.execute(
            f"SELECT id FROM judgments WHERE run_id = 'horizon_test_{jd}' ORDER BY id"
        )
        .fetchdf()["id"]
        .tolist()
    )

    outcomes = log.compute_outcomes(
        horizon_days=HORIZONS, judgment_ids=ids, market_data_glob=MARKET_DATA_GLOB
    )

    if outcomes.empty:
        print("    → ⚠️ 无 outcomes")
        continue

    print(f"    → {len(outcomes)} outcomes")

    for h in HORIZONS:
        sub = outcomes[outcomes["horizon_days"] == h]
        if sub.empty:
            continue
        n_pos = (sub["excess_return"] > 0).sum()
        n = len(sub)
        hr = n_pos / n
        ae = sub["excess_return"].mean()
        prec = n_pos / n
        f1 = 2 * prec * 1.0 / (prec + 1.0)

        all_results.append(
            {
                "date": jd,
                "horizon": h,
                "n": n,
                "precision": round(prec, 3),
                "f1": round(f1, 3),
                "avg_excess": round(ae, 4),
                "hit_rate": round(hr, 3),
            }
        )

        print(
            f"    h={h:3d}: n={n:3d} prec={prec:.3f} hit={hr:.3f} excess={ae:+.4f} f1={f1:.3f}"
        )

# 汇总
print(f"\n{'=' * 72}")
print("  汇总")
print(f"{'=' * 72}")

if all_results:
    summary = pd.DataFrame(all_results)
    for h in HORIZONS:
        sub = summary[summary["horizon"] == h]
        if not sub.empty:
            w_avg = (sub["n"] * sub["avg_excess"]).sum() / sub["n"].sum()
            print(
                f"\n  Horizon={h:3d}: total_judgments={sub['n'].sum():4d}  "
                f"avg_precision={sub['precision'].mean():.3f}  "
                f"avg_f1={sub['f1'].mean():.3f}  "
                f"wavg_excess={w_avg:+.4f}  "
                f"avg_hit={sub['hit_rate'].mean():.3f}"
            )

    print(f"\n{'─' * 60}")
    for _, r in summary.iterrows():
        print(
            f"  {r['date']:<12} h={int(r['horizon']):>3d}  n={int(r['n']):>3d}  "
            f"prec={r['precision']:.3f}  f1={r['f1']:.3f}  "
            f"excess={r['avg_excess']:+.4f}  hit={r['hit_rate']:.3f}"
        )

print("\n✅ 完成")
