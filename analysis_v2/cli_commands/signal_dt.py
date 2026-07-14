"""Signal dt 子命令组 — 龙虎榜事件预测 / 截面回测 / regime-aware alpha。

简化实现：
- predict: T 日 close/amount/etc 特征 → T+1 龙虎榜 net buy topk 标签，XGBoost 训练。
- backtest: DT net_amount 截面因子 + FactorEval.long_short/group_returns 基础评估。
- alpha: regime-aware IC（按涨停数分 ice/normal/hot 三档）。

数据入口: FactorCache.load_meta_panel("dragon_tiger", ...) + FactorCache.load_market_panel(...)
恢复性原则: 所有指标计算走 FactorEval，不重新实现 IC / 累计收益。
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache, cli_output
from analysis_v2.core.cli_utils import _print_table
from analysis_v2.evaluation.statistics import FactorEval

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)


# ── 路径常量 ────────────────────────────────────────────────────

LIMIT_UP_THRESHOLD = 9.5  # 涨停阈值 (change_pct, %)


# ── 数据加载辅助 ────────────────────────────────────────────────


def _load_dt_panel(start: str, end: str) -> pd.DataFrame:
    """加载龙虎榜面板，返回长 DataFrame(date, symbol, net_amount, ...)。

    通过 FactorCache.load_meta_panel("dragon_tiger", start, end) 拿到
    {date_str: DataFrame} 后合并。
    """
    cache = FactorCache()
    panels = cache.load_meta_panel("dragon_tiger", start=start, end=end)
    if isinstance(panels, pd.DataFrame):
        if panels.empty:
            logger.warning("DT panel empty for %s -> %s", start, end)
            return pd.DataFrame()
        return panels
    if not panels:
        logger.warning("DT panel empty for %s -> %s", start, end)
        return pd.DataFrame()
    chunks = []
    for d_str, raw_df in panels.items():
        if raw_df is None or raw_df.empty:
            continue
        chunk = raw_df.copy()
        chunk["date"] = pd.to_datetime(d_str)
        chunks.append(chunk)
    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    if "symbol" in out.columns:
        out["symbol"] = out["symbol"].astype(str).str.lower()
    if "net_amount" in out.columns:
        out["net_amount"] = pd.to_numeric(out["net_amount"], errors="coerce")
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def _load_daily_panel(
    start: str,
    end: str,
    cols: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """加载 stock_daily 面板，{col: DataFrame(date×symbol)}。"""
    cache = FactorCache()
    if cols is None:
        cols = [
            "close",
            "open",
            "high",
            "low",
            "volume",
            "amount",
            "change_pct",
            "turnover_rate",
        ]
    return cache.load_market_panel(start, end, columns=cols)


# ── 共用：DT 截面因子 ──────────────────────────────────────────


def _build_dt_factor_panel(dt_df: pd.DataFrame) -> pd.DataFrame:
    """从 DT 长表构造 date×symbol 的 net_amount 截面面板。"""
    if dt_df.empty:
        return pd.DataFrame()
    sub = dt_df[["date", "symbol", "net_amount"]].dropna()
    sub = sub[sub["net_amount"] > 0]  # 仅净买入
    panel = sub.pivot_table(
        index="date",
        columns="symbol",
        values="net_amount",
        aggfunc="first",
    )
    return panel.sort_index()


# ── predict 子命令 ─────────────────────────────────────────────


_PREDICT_FEATURES = [
    "close",
    "open",
    "high",
    "low",
    "amount",
    "volume",
    "turnover_rate",
    "change_pct",
]


def _build_feat_long(daily: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """把宽 OHLCV 面板合并为长表 (feat_date, symbol) × features。"""
    feat_long = []
    for col in _PREDICT_FEATURES:
        if col not in daily:
            continue
        panel = daily[col]
        long_df = (
            panel.reset_index()
            .melt(
                id_vars="date",
                var_name="symbol",
                value_name=col,
            )
            .rename(columns={"date": "feat_date"})
        )
        feat_long.append(long_df.set_index(["feat_date", "symbol"])[col])
    if not feat_long:
        return None
    feat_df = pd.concat(feat_long, axis=1).reset_index()
    feat_df["symbol"] = feat_df["symbol"].astype(str).str.lower()
    return feat_df


def _make_model(n_estimators: int, max_depth: int, pos_rate: float):
    """构造分类模型：优先 xgboost；不可用回退 sklearn GradientBoostingClassifier。"""
    try:
        import xgboost as xgb

        scale = (1 - pos_rate) / max(pos_rate, 1e-6)
        return xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            scale_pos_weight=scale,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=4,
            random_state=42,
        ), "xgboost"
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier

        logger.warning("xgboost 不可用，回退 sklearn GradientBoostingClassifier")
        return GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        ), "sklearn_gbdt"


def _emit_predict_output(
    args: argparse.Namespace,
    top_pred: pd.DataFrame,
    target_date: str,
    topk: int,
    n_train: int,
    n_pred: int,
    pos_rate: float,
    model_name: str,
) -> None:
    if args.json:
        out = {
            "target_date": target_date,
            "topk": topk,
            "n_train": n_train,
            "n_pred": n_pred,
            "pos_rate_train": pos_rate,
            "model": model_name,
            "top_predictions": top_pred[["symbol", "proba", "pred_rank"]].to_dict(
                orient="records",
            ),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        cli_output.subheader(
            f"Top-{topk} 预测上榜 (model={model_name})",
        )
        rows = []
        for _, r in top_pred.iterrows():
            close_val = r.get("close", float("nan"))
            rows.append(
                {
                    "rank": int(r["pred_rank"]),
                    "symbol": r["symbol"],
                    "proba": round(float(r["proba"]), 4),
                    "close": round(float(close_val), 2)
                    if pd.notna(close_val)
                    else None,
                }
            )
        _print_table(pd.DataFrame(rows))


def _cmd_predict(args: argparse.Namespace) -> int:
    """预测 T+1 日龙虎榜 net buy top-K 上榜。

    简化做法：
    - 标签: T+1 日 DT net_amount > 0 且在 T+1 的 net_amount 排名 <= topk
    - 特征: T 日的 close/open/high/low/amount/volume/turnover_rate/change_pct
    - 模型: XGBoost 二分类（如可用），否则 sklearn GradientBoostingClassifier
    """
    target_date = args.date
    topk = int(args.topk)
    max_depth = int(args.max_depth)
    n_estimators = int(args.n_estimators)

    window_start = (pd.to_datetime(target_date) - pd.Timedelta(days=720)).strftime(
        "%Y-%m-%d"
    )
    window_end = target_date

    cli_output.header(f"DT predict — target {target_date}, topk={topk}")
    print(f"训练窗: {window_start} → {window_end}")

    dt_df = _load_dt_panel(window_start, window_end)
    if dt_df.empty:
        print("Error: 无龙虎榜数据")
        return 1
    dt_df["date"] = pd.to_datetime(dt_df["date"])

    # 标签构造：T+1 的 DT topk
    dt_buy = dt_df[dt_df["net_amount"] > 0].copy()
    dt_buy["rank"] = dt_buy.groupby("date")["net_amount"].rank(
        ascending=False,
        method="dense",
    )
    dt_buy["is_top"] = (dt_buy["rank"] <= topk).astype(int)
    label_t1 = dt_buy[["date", "symbol", "is_top"]].rename(
        columns={"date": "label_date"},
    )
    # 特征日 = label_date - 1
    label_t1["feat_date"] = label_t1["label_date"] - pd.Timedelta(days=1)
    label_t1 = label_t1.drop_duplicates(subset=["feat_date", "symbol"])

    daily = _load_daily_panel(window_start, window_end, cols=_PREDICT_FEATURES)
    if not daily or "close" not in daily:
        print("Error: 无行情面板")
        return 1
    feat_df = _build_feat_long(daily)
    if feat_df is None:
        print("Error: 特征构造失败")
        return 1
    label_t1["symbol"] = label_t1["symbol"].astype(str).str.lower()

    merged = label_t1.merge(feat_df, on=["feat_date", "symbol"], how="inner")
    merged = merged.dropna(subset=[*_PREDICT_FEATURES, "is_top"])
    if len(merged) < 200:
        print(f"Error: 样本不足 ({len(merged)} < 200)")
        return 1

    # 切分：target_date 当日特征 → 预测；之前作为训练
    train = merged[merged["feat_date"] < pd.to_datetime(target_date)]
    predict_pool = merged[merged["feat_date"] == pd.to_datetime(target_date)]
    if train.empty or predict_pool.empty:
        # 退回到 80/20 切分
        n = len(merged)
        cut = int(n * 0.8)
        train = merged.iloc[:cut]
        predict_pool = merged.iloc[cut:]
        if train.empty or predict_pool.empty:
            print("Error: 切分后某段为空")
            return 1

    x_train = train[_PREDICT_FEATURES].values
    y_train = train["is_top"].values
    x_pred = predict_pool[_PREDICT_FEATURES].values

    pos_rate = float(y_train.mean())
    print(
        f"训练样本: {len(train)}, 预测样本: {len(predict_pool)}, 正样本率: {pos_rate:.4f}"
    )

    model, model_name = _make_model(n_estimators, max_depth, pos_rate)
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_pred)[:, 1]

    pred_df = predict_pool.reset_index(drop=True).copy()
    pred_df["proba"] = proba
    pred_df["pred_rank"] = pred_df["proba"].rank(ascending=False, method="dense")
    pred_df = pred_df.sort_values("proba", ascending=False).reset_index(drop=True)
    top_pred = pred_df.head(topk)

    _emit_predict_output(
        args,
        top_pred,
        target_date,
        topk,
        len(train),
        len(predict_pool),
        pos_rate,
        model_name,
    )
    return 0


# ── backtest 子命令 ─────────────────────────────────────────────


def _compute_long_only_returns(
    dt_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    n_groups: int = 10,
) -> pd.Series:
    """仅顶 quintile 等权日收益序列。"""
    out = []
    common_dates = dt_panel.index.intersection(returns_panel.index)
    common_symbols = dt_panel.columns.intersection(returns_panel.columns)
    f = dt_panel.loc[common_dates, common_symbols]
    r = returns_panel.loc[common_dates, common_symbols]
    for d in common_dates:
        fv = f.loc[d].dropna()
        rv = r.loc[d]
        if len(fv) < n_groups * 2:
            out.append(np.nan)
            continue
        n_per = len(fv) // n_groups
        long_idx = fv.sort_values().index[-n_per:]
        out.append(float(rv[long_idx].mean()))
    return pd.Series(out, index=common_dates, name="long_only").dropna()


def _summarize_returns(series: pd.Series, ann_factor: int = 252) -> dict[str, Any]:
    """计算 daily 序列的统计：mean/std/sharpe/cum/max_DD。

    输入假定为百分数（与 FactorEval.long_short 一致）。"""
    s = series.dropna()
    if s.empty:
        return {
            "mean_daily": float("nan"),
            "std_daily": float("nan"),
            "sharpe": float("nan"),
            "cum_return": float("nan"),
            "max_drawdown": float("nan"),
            "n_days": 0,
        }
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    sharpe = mean / std * math.sqrt(ann_factor) if std > 0 else 0.0
    cum = float((1 + s / 100).prod() - 1)
    equity = (1 + s / 100).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return {
        "mean_daily": round(mean, 4),
        "std_daily": round(std, 4),
        "sharpe": round(sharpe, 4),
        "cum_return": round(cum * 100, 4),
        "max_drawdown": round(float(dd.min()) * 100, 4),
        "n_days": len(s),
    }


def _print_stats_table(stats: dict[str, Any], title: str) -> None:
    cli_output.subheader(title)
    _print_table(
        pd.DataFrame([{"metric": k, "value": v} for k, v in stats.items()]),
    )


def _cmd_backtest(args: argparse.Namespace) -> int:
    """DT 截面因子 long/short 回测。

    用 FactorEval.long_short 生成 LS 日收益序列，再算 Sharpe / max-DD / 累计收益。
    """
    start = args.start
    end = args.end
    strategy = args.strategy

    cli_output.header(f"DT backtest — {start} → {end}, strategy={strategy}")

    dt_df = _load_dt_panel(start, end)
    if dt_df.empty:
        print("Error: 无龙虎榜数据")
        return 1
    dt_df["date"] = pd.to_datetime(dt_df["date"])
    dt_panel = _build_dt_factor_panel(dt_df)
    if dt_panel.empty:
        print("Error: DT 因子面板为空")
        return 1

    daily = _load_daily_panel(start, end, cols=["close"])
    if "close" not in daily:
        print("Error: 无 close 面板")
        return 1
    close = daily["close"]
    returns_panel = close.pct_change().shift(-1) * 100.0  # 次日收益率（%）

    eval_ = FactorEval()
    ls = eval_.long_short(dt_panel, returns_panel, n_groups=10).dropna()
    if ls.empty:
        print("Error: long_short 为空")
        return 1

    ls_stats = _summarize_returns(ls)
    out: dict[str, Any] = {
        "start": start,
        "end": end,
        "strategy": strategy,
        "n_dt_days": len(dt_panel),
        "long_short": ls_stats,
    }

    if strategy == "long_only":
        lo = _compute_long_only_returns(dt_panel, returns_panel)
        out["long_only"] = _summarize_returns(lo)

    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        _print_stats_table(ls_stats, "Long-Short (Q10 - Q1)")
        if strategy == "long_only":
            _print_stats_table(out["long_only"], "Long-only (Q10)")
    return 0


# ── alpha 子命令 ───────────────────────────────────────────────


def _classify_regime(change_pct: pd.DataFrame) -> pd.Series:
    """按每日涨停股数分 ice/normal/hot 三档。返回 Series(date → regime)。"""
    limit_up = (change_pct >= LIMIT_UP_THRESHOLD).sum(axis=1)
    regime = pd.Series(index=change_pct.index, dtype="object")
    regime[limit_up <= 10] = "ice"
    regime[(limit_up > 10) & (limit_up <= 30)] = "normal"
    regime[limit_up > 30] = "hot"
    return regime


def _cmd_alpha(args: argparse.Namespace) -> int:
    """Regime-aware DT 截面因子 IC 分析。

    - 用 stock_daily.change_pct 分日 regime（涨停数 <=10 冰点 / 11-30 常态 / >30 高潮）
    - 全样本 + 各 regime 分层用 FactorEval.ic 算 IC
    - 各 regime 给出 mean_ic / IR / 正率 / n_days
    """
    regime_aware = args.regime_aware
    start = args.start or "2024-01-01"
    end = args.end or "2026-07-01"

    cli_output.header(
        f"DT alpha — {start} → {end}, regime_aware={regime_aware}",
    )

    dt_df = _load_dt_panel(start, end)
    if dt_df.empty:
        print("Error: 无龙虎榜数据")
        return 1
    dt_df["date"] = pd.to_datetime(dt_df["date"])
    dt_panel = _build_dt_factor_panel(dt_df)
    if dt_panel.empty:
        print("Error: DT 因子面板为空")
        return 1

    daily = _load_daily_panel(start, end, cols=["close", "change_pct"])
    if "close" not in daily or "change_pct" not in daily:
        print("Error: 无 close/change_pct 面板")
        return 1
    close = daily["close"]
    change_pct = daily["change_pct"]
    returns_panel = close.pct_change().shift(-1) * 100.0  # 次日 %

    eval_ = FactorEval()
    ic_all = eval_.ic(dt_panel, returns_panel, min_stocks=10)
    summary_all = eval_.ic_summary(ic_all)

    regime_map = _classify_regime(change_pct)
    regime_summary: list[dict[str, Any]] = []
    if regime_aware:
        for r in ["ice", "normal", "hot"]:
            dates = regime_map[regime_map == r].index
            ic_r = ic_all.reindex(dates).dropna()
            if len(ic_r) < 5:
                regime_summary.append(
                    {
                        "regime": r,
                        "mean_ic": np.nan,
                        "ir": np.nan,
                        "pos_pct": np.nan,
                        "n_days": len(ic_r),
                    }
                )
                continue
            mean_ic = float(ic_r.mean())
            std_ic = float(ic_r.std(ddof=1))
            ir_val = mean_ic / std_ic * math.sqrt(len(ic_r)) if std_ic > 0 else 0.0
            pos = float((ic_r > 0).mean())
            regime_summary.append(
                {
                    "regime": r,
                    "mean_ic": round(mean_ic, 6),
                    "ir": round(ir_val, 4),
                    "pos_pct": round(pos, 4),
                    "n_days": len(ic_r),
                }
            )

    if args.json:
        out = {
            "start": start,
            "end": end,
            "regime_aware": regime_aware,
            "n_dt_days": len(dt_panel),
            "overall": summary_all,
            "regimes": regime_summary,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        cli_output.subheader("Overall IC")
        rows = [{"metric": k, "value": v} for k, v in summary_all.items()]
        _print_table(pd.DataFrame(rows))
        if regime_aware and regime_summary:
            cli_output.subheader("Regime-stratified IC")
            _print_table(pd.DataFrame(regime_summary))
    return 0


# ── register ───────────────────────────────────────────────────


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("dt", help="龙虎榜事件预测 / 回测 / regime alpha")
    p.add_argument("--json", action="store_true")
    sub = p.add_subparsers(dest="dt_action", required=True)

    pp = sub.add_parser("predict", help="预测 T+1 龙虎榜 net buy top-K")
    pp.add_argument(
        "--date",
        type=str,
        required=True,
        help="目标日 YYYY-MM-DD（默认训练窗近 720 天）",
    )
    pp.add_argument("--topk", type=int, default=30, help="DT net buy top-K 标签阈值")
    pp.add_argument("--max-depth", type=int, default=6, help="XGBoost max_depth")
    pp.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="XGBoost n_estimators",
    )
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(handler=_cmd_predict)

    pb = sub.add_parser("backtest", help="DT 截面因子 long/short 回测")
    pb.add_argument("--start", type=str, required=True, help="起始 YYYY-MM-DD")
    pb.add_argument("--end", type=str, required=True, help="结束 YYYY-MM-DD")
    pb.add_argument(
        "--strategy",
        type=str,
        choices=["long_short", "long_only"],
        default="long_short",
        help="策略类型",
    )
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(handler=_cmd_backtest)

    pa = sub.add_parser("alpha", help="DT 截面因子 IC + regime-aware 分层")
    pa.add_argument("--start", type=str, help="起始 YYYY-MM-DD（默认 2024-01-01）")
    pa.add_argument("--end", type=str, help="结束 YYYY-MM-DD（默认 2026-07-01）")
    pa.add_argument(
        "--regime-aware",
        action="store_true",
        help="按涨停数目分 ice/normal/hot 计算分层 IC",
    )
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(handler=_cmd_alpha)
