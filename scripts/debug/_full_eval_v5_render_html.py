"""从 full_eval.csv 重新生成 HTML（无需重跑评估）。

支持可选 trend CSV，注入前/后半段 IC-IR 列。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _full_eval_v5_run_full import fmt, render_html  # type: ignore


def fmt_int(v) -> str:  # local fallback (fmt_int 不在 _full_eval_v5_run_full)
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except Exception:
        pass
    try:
        return str(int(v))
    except Exception:
        return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=None,
                    help="HTML 输出路径（默认 = <csv_dir>/full_eval.html）")
    ap.add_argument("--gate-csv", default=None)
    ap.add_argument("--champ-csv", default=None)
    ap.add_argument("--trend-csv", default=None,
                    help="可选 trend_half_split.csv (cols: factor, ic_h1, ir_h1, "
                         "ic_h2, ir_h2, delta_ir, n_h1, n_h2)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")

    if args.gate_csv:
        gate = pd.read_csv(args.gate_csv)
        if "gate_pass" in gate.columns:
            df = df.merge(gate[["factor", "gate_pass"]], on="factor", how="left")
    if args.champ_csv:
        champ = pd.read_csv(args.champ_csv)
        if "kept" in champ.columns:
            kept = set(champ["kept"].dropna().tolist())
            df["is_champion"] = df["factor"].isin(kept)
            if "dropped" in champ.columns:
                dropped = set(champ["dropped"].dropna().tolist())
                df["dedup_dropped"] = df["factor"].isin(dropped)

    trend_df = None
    if args.trend_csv:
        trend_df = pd.read_csv(args.trend_csv)
        print(f"Loaded trend: {len(trend_df)} rows from {args.trend_csv}")

    out_path = Path(args.out) if args.out else csv_path.parent / "full_eval.html"
    html = render_html(df, trend_df=trend_df)
    out_path.write_text(html, encoding="utf-8")
    print(f"HTML → {out_path} ({len(html)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
