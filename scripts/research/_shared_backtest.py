"""共享回测引擎 + 报告工具 — task06/07/08 复用."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

MIN_STOCKS = 200


def load_market(cache: FactorCache, start: str, end: str) -> dict[str, pd.DataFrame]:
    ohlcv = cache.load_market_panel(start, end)
    if not ohlcv or "close" not in ohlcv:
        msg = "No market data"
        raise RuntimeError(msg)
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    amount = ohlcv.get("amount", volume)
    returns = close.pct_change(fill_method=None)
    fwd_ret = returns.shift(-1)
    adv20 = volume.rolling(20, min_periods=5).mean()
    print(f"  [行情] {close.shape[1]} stocks, {len(close)} dates", flush=True)
    return {
        "close": close,
        "volume": volume,
        "amount": amount,
        "returns": returns,
        "fwd_ret": fwd_ret,
        "adv20": adv20,
    }


def safe_get(
    cache: FactorCache, name: str, start: str, end: str, ffill_days: int = 0
) -> pd.DataFrame:
    try:
        p = cache.get(name, start, end)
        if p is not None and not p.empty and p.notna().sum().sum() > 0:
            if ffill_days > 0:
                p = p.ffill(limit=ffill_days)
            print(f"    {name}: {p.shape}", flush=True)
            return p
    except Exception as e:
        print(f"    {name}: ERROR {e}", flush=True)
    return pd.DataFrame()


def rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True)


def rank_std(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True) - 0.5


def build_weighted_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    min_stocks: int = MIN_STOCKS,
) -> pd.DataFrame:
    ps = []
    for name, w in weights.items():
        p = factor_panels.get(name)
        if p is None or p.empty:
            continue
        ranked = rank_pct(p)
        ps.append(w * ranked)
    if not ps:
        return pd.DataFrame()
    common_idx = ps[0].index
    common_cols = set(ps[0].columns)
    for p in ps[1:]:
        common_idx = common_idx.intersection(p.index)
        common_cols = common_cols.intersection(p.columns)
    if len(common_idx) < 10 or len(common_cols) < min_stocks:
        return pd.DataFrame()
    common_cols = sorted(common_cols)
    result = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for p in ps:
        result += p.reindex(index=common_idx, columns=common_cols).fillna(0.0)
    return result


def topk_backtest(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    top_k: int = 30,
    rebalance_days: int = 20,
    cost_bp: int = 3,
    min_days: int = 60,
) -> dict:
    if composite.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": 0,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
        }
    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < min_days:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": len(dates),
            "win_rate": 0.0,
            "avg_turnover": 0.0,
        }
    cpb = cost_bp / 10000.0
    daily_ret = pd.Series(0.0, index=dates, dtype=float)
    pos: set[str] | None = None
    rebal_cnt = 0
    turnover_sum = 0.0
    for i, dt in enumerate(dates):
        is_rebal = i % rebalance_days == 0
        if is_rebal:
            fv = composite.loc[dt].dropna()
            rv = returns.loc[dt]
            common = fv.index.intersection(rv.dropna().index)
            if len(common) < top_k:
                daily_ret[dt] = np.nan
                pos = None
                continue
            new_pos = set(fv[common].nlargest(top_k).index)
            if pos is not None:
                turnover_sum += (
                    len(new_pos.symmetric_difference(pos)) / 2 / max(top_k, 1)
                )
            pos = new_pos
            rebal_cnt += 1
        if pos is None or len(pos) == 0:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt]
        holders = [s for s in pos if s in rv.index and not np.isnan(rv[s])]
        if len(holders) == 0:
            daily_ret[dt] = 0.0
            continue
        gross = float(rv[holders].mean())
        if is_rebal and rebal_cnt > 1:
            avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
            gross -= 2 * cpb * avg_turn
        daily_ret[dt] = gross
    ret = daily_ret.dropna()
    n = len(ret)
    if n < min_days:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": n,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
        }
    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
    }


def market_benchmark(returns: pd.DataFrame, cost_bp: int = 0) -> dict:
    daily = returns.mean(axis=1).dropna()
    n = len(daily)
    if n < 20:
        return {"ann_ret": 0.0, "sharpe": 0.0, "mdd": 0.0, "n_days": n, "win_rate": 0.0}
    ann = float(np.exp(np.log1p(daily).sum() * 252 / n) - 1)
    std = float(daily.std())
    sharpe = float(daily.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + daily.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((daily > 0).mean())
    return {"ann_ret": ann, "sharpe": sharpe, "mdd": mdd, "n_days": n, "win_rate": win}


def evaluate_ic(composite: pd.DataFrame, fwd_ret: pd.DataFrame) -> dict:
    if composite.empty:
        return {"ic_mean": 0.0, "ir": 0.0, "ic_pos": 0.0}
    ev = FactorEval()
    common_c = composite.columns.intersection(fwd_ret.columns)
    common_d = composite.index.intersection(fwd_ret.index)
    if len(common_c) < 50 or len(common_d) < 50:
        return {"ic_mean": 0.0, "ir": 0.0, "ic_pos": 0.0}
    f = composite.loc[common_d, common_c]
    r = fwd_ret.loc[common_d, common_c]
    ic = ev.ic(f, r, min_stocks=MIN_STOCKS)
    s = ev.ic_summary(ic)
    return {
        "ic_mean": s.get("mean_ic", 0.0),
        "ir": s.get("ir", 0.0),
        "t_stat": s.get("t_stat", 0.0),
        "p_value": s.get("p_value", 1.0),
        "ic_pos": s.get("pos_pct", 0.0),
    }


def position_turnover(prev_pos, new_pos) -> float:
    """Fraction of portfolio that changes at a rebalance.

    Use this in rebalance loops where prev_pos is the position held BEFORE
    the rebalance and new_pos is the position selected AT the rebalance.
    Symmetric difference / 2 = number of stocks that changed (one side).
    Normalized by |new_pos| (clamped to >= 1 to avoid div-by-zero).

    Returns 0.0 when either side is empty (first rebalance or full exit).
    """
    if not prev_pos or not new_pos:
        return 0.0
    n_changed = len(new_pos.symmetric_difference(prev_pos)) / 2
    return n_changed / max(len(new_pos), 1)


def write_report(
    results: dict[str, dict], out_dir: Path, title: str, note: str = ""
) -> None:
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r.get('ann_ret', 0):.2%}",
                "Sharpe": f"{r.get('sharpe', 0):.3f}",
                "MDD": f"{r.get('mdd', 0):.2%}",
                "WinRate": f"{r.get('win_rate', 0):.1%}",
                "N_days": r.get("n_days", 0),
                "Turnover": f"{r.get('avg_turnover', 0):.1%}",
                "IC1d": f"{r.get('ic_mean', 0):.4f}",
                "IR1d": f"{r.get('ir', 0):.2f}",
            }
        )
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)
    md_lines = [
        f"# {title}\n\n",
        f"**时间**: {datetime.now().isoformat()}\n\n",
        note + "\n" if note else "",
        "| Rank | Strategy | AnnRet | Sharpe | MDD | WinRate | Turnover | IC | IR |\n",
        "|:---:|:---|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for i, r in enumerate(rows):
        ann = float(r["AnnRet"].strip("%"))
        mdd = float(r["MDD"].strip("%"))
        calmar = ann / abs(mdd) if abs(mdd) > 1e-6 else 0.0
        md_lines.append(
            f"| {i + 1} | {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | "
            f"{r['WinRate']} | {r['Turnover']} | {r['IC1d']} | {r['IR1d']} |\n"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("".join(md_lines), encoding="utf-8")
    print(f"  Report: {out_dir / 'report.md'}", flush=True)
    (out_dir / "result.json").write_text(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
