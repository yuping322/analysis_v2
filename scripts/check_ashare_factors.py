#!/usr/bin/env python3
"""A股因子有效性快速验证（最小代码版）

用法:
  uv run python3 scripts/check_ashare_factors.py
  uv run python3 scripts/check_ashare_factors.py --factors qlib_alpha158_MA5,qlib_alpha158_MA20
  uv run python3 scripts/check_ashare_factors.py --start 2022-01-01 --end 2026-07-06
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

import pandas as pd
import numpy as np
from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default="2026-07-06")
    p.add_argument("--factors", default=None,
                   help="逗号分隔的因子名；不传则自动挑 30 个代表性因子")
    p.add_argument("--fwd", type=int, default=5, help="前瞻收益天数")
    p.add_argument("--min_dates", type=int, default=10)
    p.add_argument("--top", type=int, default=15, help="展示前 N 强因子")
    args = p.parse_args()

    t0 = time.time()
    cache = FactorCache()
    evaluator = FactorEval()

    # 1. 选因子
    if args.factors:
        factors = [f.strip() for f in args.factors.split(",")]
    else:
        # 自动挑 30 个代表性 A 股因子（覆盖主流类别）
        candidates = [
            # 量价动量
            "qlib_alpha158_MA5", "qlib_alpha158_MA10", "qlib_alpha158_MA20", "qlib_alpha158_MA60",
            "qlib_alpha158_MACD", "qlib_alpha158_RSI_6", "qlib_alpha158_RSI_12",
            # 动量类
            "alpha101_001", "alpha101_002", "alpha101_004", "alpha101_005",
            "alpha191_001", "alpha191_002",
            # 量价
            "qlib_alpha158_CORR5", "qlib_alpha158_CORR10", "qlib_alpha158_CORD5",
            "qlib_alpha158_IMAX5", "qlib_alpha158_IMIN5",
            # 波动
            "qlib_alpha158_VOL5", "qlib_alpha158_VOL10", "qlib_alpha158_VOL20",
            "qlib_alpha158_BETA20",
            # 估值/质量
            "pb_ratio", "pe_ratio", "market_cap",
            # 资金流
            "northbound_hold_share", "northbound_hold_market_value",
            # AI 另类数据
            "ai_val_upside_pct", "ai_reg_riskoff_prob", "ai_flow_quality",
        ]
        available = cache.list_available(args.start, args.end)
        factors = [f for f in candidates if f in available]
        if not factors:
            print("ERROR: 无可用因子"); return
        print(f"自动挑选 {len(factors)}/{len(candidates)} 个候选因子（数据已就绪）")

    print(f"加载因子 + 行情 ({args.start} ~ {args.end})...")
    try:
        # 用 with_returns 一次性对齐
        panels_dict, returns_panel = cache.with_returns(factors, args.start, args.end,
                                                          forward=args.fwd)
    except TypeError:
        # 旧版 API 不支持 forward 参数 → 手动构造
        panels_dict = {f: cache.get(f, args.start, args.end) for f in factors}
        ohlcv = cache.load_market_panel(args.start, args.end)
        close = ohlcv["close"]
        returns_panel = -close.pct_change(-args.fwd)
    except Exception as e:
        print(f"ERROR: 加载失败 - {e}"); return

    print(f"  加载耗时 {time.time()-t0:.1f}s, returns panel shape={returns_panel.shape}")

    # 2. 逐因子算 IC
    print(f"\n计算 IC (forward={args.fwd}d)...")
    rows = []
    for name, panel in panels_dict.items():
        if panel is None or panel.empty:
            continue
        try:
            ic_series = evaluator.ic(panel, returns_panel)
            if ic_series is None or len(ic_series) == 0:
                continue
            ic_clean = ic_series.replace([np.inf, -np.inf], np.nan).dropna()
            if len(ic_clean) < args.min_dates:
                continue
            rows.append({
                "factor": name,
                "ic_mean": ic_clean.mean(),
                "ic_std": ic_clean.std(),
                "ic_ir": ic_clean.mean() / (ic_clean.std() + 1e-10),
                "ic_pos_pct": (ic_clean > 0).mean(),
                "n_dates": len(ic_clean),
            })
        except Exception as e:
            print(f"  WARN: {name} IC 失败 - {e}")

    if not rows:
        print("ERROR: 无有效 IC 结果"); return

    df = pd.DataFrame(rows).sort_values("ic_mean", ascending=False, key=lambda s: s.abs(), ascending=False) if False else pd.DataFrame(rows)
    df["abs_ic"] = df["ic_mean"].abs()
    df = df.sort_values("abs_ic", ascending=False).reset_index(drop=True)

    # 3. 输出
    print(f"\n=== Top {min(args.top, len(df))} 因子 by |IC| ===")
    print(df.head(args.top).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n=== 全部统计 ===")
    print(f"  评估因子数: {len(df)}")
    print(f"  IC > 0.02: {(df['ic_mean'].abs() > 0.02).sum()}")
    print(f"  IR > 0.3:  {(df['ic_ir'].abs() > 0.3).sum()}")
    print(f"  IC 一致性 > 60%: {(df['ic_pos_pct'] > 0.6).sum()}")

    # 4. 保存
    from analysis_v2.core.config import TEMP_DIR
    out = Path(TEMP_DIR) / "ashare_factor_check"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "ic_results.parquet")
    print(f"\n已保存: {out / 'ic_results.parquet'}")
    print(f"总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
