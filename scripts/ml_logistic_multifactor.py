#!/usr/bin/env python3
"""ML 多因子选股回测 — 逻辑回归 walk-forward 验证。

基于 testlixingren/research/ml_multifactor_unified_20260423/code/ 的
完整验证流程，适配 analysis_v2 数据基础设施。

策略:
  - 股票池: CSI500 成分股 (前 100 只, 按市值)
  - 因子: PE_ratio, PB_ratio, log_market_cap
  - 模型: 逻辑回归 (主), SVM, 随机森林 (对比)
  - 标签: 下期相对中证500的超额收益 > 中位数
  - 训练: 滚动窗口 (默认 6 个季度)
  - 调仓: 季度末
  - 持仓: 等权 10 只

数据: data_cache/market_data/daily/{stock_daily,stock_valuation,index_weight}
输出: data_cache/temp/evaluation/<run_id>/{result.json,report.md,manifest.json}

用法:
  uv run python3 scripts/ml_logistic_multifactor.py
  uv run python3 scripts/ml_logistic_multifactor.py \\
      --start 2020-01-01 --end 2025-12-31 --top-n 10 --train-quarters 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# scikit-learn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import PROJECT_ROOT, TEMP_EVALUATION_DIR

# ── 路径 ────────────────────────────────────────────────────────────
STOCK_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
VAL_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"
INDEX_WEIGHT_DIR = (
    PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "index_weight"
)

CSI500_CODE = "000905.SH"
FEATURE_COLS = ["pe_ratio", "pb_ratio", "market_cap"]


# ── 数据加载 ────────────────────────────────────────────────────────


def _scan_partitions(
    data_dir: Path,
    columns: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """扫描 date=YYYY-MM-DD 分区。"""
    records: list[pd.DataFrame] = []
    start_dt = pd.Timestamp(start) if start else pd.Timestamp.min
    end_dt = pd.Timestamp(end) if end else pd.Timestamp.max
    for parquet_path in sorted(data_dir.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        date = pd.Timestamp(date_str)
        if date < start_dt or date > end_dt:
            continue
        try:
            df = pd.read_parquet(parquet_path, columns=columns)
            if not df.empty:
                df["date"] = date
                records.append(df)
        except Exception:
            continue
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def load_index_constituents(index_code: str, at_date: str) -> list[str]:
    """获取某指数在指定日期之前的最近快照成分股列表。"""
    start_dt = pd.Timestamp(at_date)
    best: tuple[int, str] | None = None
    for parquet_path in sorted(INDEX_WEIGHT_DIR.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        snap_date = pd.Timestamp(date_str)
        if snap_date > start_dt:
            continue
        days_diff = (start_dt - snap_date).days
        if best is None or days_diff < best[0]:
            best = (days_diff, str(parquet_path))
    if best is None:
        return []
    try:
        df = pd.read_parquet(best[1], columns=["index_code", "symbol"])
        return df[df["index_code"] == index_code]["symbol"].tolist()
    except Exception:
        return []


def load_stock_returns(
    symbols: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """加载指定股票的日收盘价，返回 (date × symbol)。"""
    raw = _scan_partitions(STOCK_DIR, columns=["symbol", "close"], start=start, end=end)
    if raw.empty:
        return pd.DataFrame()
    sub = raw[raw["symbol"].isin(symbols)]
    if sub.empty:
        return pd.DataFrame()
    wide = sub.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="first"
    )
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.sort_index()


def load_valuation_at(
    symbols: list[str],
    date: str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """加载指定日期、指定股票的估值数据。"""
    cols = (columns or FEATURE_COLS) + ["symbol"]
    dt = pd.Timestamp(date)
    for parquet_path in sorted(VAL_DIR.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        snap_date = pd.Timestamp(date_str)
        if snap_date != dt:
            continue
        try:
            df = pd.read_parquet(parquet_path, columns=cols)
            return df[df["symbol"].isin(symbols)].set_index("symbol")
        except Exception:
            return pd.DataFrame()
    # 如果没有精确匹配，找最近的
    best: tuple[int, str] | None = None
    for parquet_path in sorted(VAL_DIR.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        snap_date = pd.Timestamp(date_str)
        days_diff = abs((snap_date - dt).days)
        if best is None or days_diff < best[0]:
            best = (days_diff, str(parquet_path))
    if best is None:
        return pd.DataFrame()
    try:
        df = pd.read_parquet(best[1], columns=cols)
        return df[df["symbol"].isin(symbols)].set_index("symbol")
    except Exception:
        return pd.DataFrame()


# ── 季度划分工具 ────────────────────────────────────────────────────


def get_quarter_dates(start: str, end: str) -> list[pd.Timestamp]:
    """获取指定区间内每个季度末的交易日列表。"""
    # 从 stock_daily 的分区推导交易日列表
    all_dates: list[pd.Timestamp] = []
    for parquet_path in sorted(STOCK_DIR.glob("date=*/data.parquet")):
        date_str = parquet_path.parent.name.removeprefix("date=")
        d = pd.Timestamp(date_str)
        if d >= pd.Timestamp(start) and d <= pd.Timestamp(end):
            all_dates.append(d)

    all_dates.sort()
    quarter_dates: list[pd.Timestamp] = []
    last_q = -1
    for d in all_dates:
        q = (d.year, (d.month - 1) // 3)
        if q != last_q:
            quarter_dates.append(d)
            last_q = q
    return quarter_dates


# ── 模型训练和预测 ──────────────────────────────────────────────────


def prepare_training_data(
    train_quarter_dates: list[pd.Timestamp],
    symbols_pool: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    """收集训练数据: 因子 + 标签 (下期相对收益 > 中位数)。"""
    X_list: list[pd.DataFrame] = []
    y_list: list[pd.Series] = []

    for i, td in enumerate(train_quarter_dates):
        if i + 1 >= len(train_quarter_dates):
            break
        next_td = train_quarter_dates[i + 1]

        # 当前期因子
        feat = load_valuation_at(symbols_pool, str(td.date()), FEATURE_COLS)
        if feat.empty or len(feat) < 30:
            continue

        # 标准化因子
        feat = feat.replace([np.inf, -np.inf], np.nan).dropna()
        if len(feat) < 30:
            continue

        # 下期收益率
        prices = load_stock_returns(
            feat.index.tolist(), str(td.date()), str(next_td.date())
        )
        if prices.empty:
            continue

        p0 = prices[prices.index >= pd.Timestamp(td.date())]
        p1 = prices[prices.index <= pd.Timestamp(next_td.date())]

        if p0.empty or p1.empty:
            continue

        close0 = p0.iloc[0]
        close1 = p1.iloc[-1]
        ret = (close1 / close0 - 1).dropna()

        common = feat.index.intersection(ret.index)
        if len(common) < 30:
            continue

        label = (ret.loc[common] > ret.loc[common].median()).astype(int)
        X_list.append(feat.loc[common])
        y_list.append(label)

    if not X_list:
        return None
    X_train = pd.concat(X_list).fillna(0)
    y_train = pd.concat(y_list)
    return (X_train.values, y_train.values)


def walkforward_backtest(
    start: str = "2020-01-01",
    end: str = "2026-07-01",
    top_n: int = 10,
    train_quarters: int = 6,
    initial_capital: float = 1_000_000,
    cost: float = 0.002,
    verbose: bool = True,
) -> dict:
    """Walk-forward 多因子选股回测。"""
    t0 = time.time()

    # 获取季度调仓日
    quarter_dates = get_quarter_dates(start, end)
    if verbose:
        print(f"季度调仓日: {len(quarter_dates)} 个")

    # 获取 CSI500 成分股作为股票池 (使用第一个季度的日期)
    csi500_symbols = load_index_constituents(
        CSI500_CODE, str(quarter_dates[0].date()) if quarter_dates else start
    )
    if not csi500_symbols:
        msg = "Failed to load CSI500 constituents"
        raise ValueError(msg)
    if verbose:
        print(f"CSI500 成分股: {len(csi500_symbols)} 只")

    # 按市值排序取前 100 只
    val_at_start = load_valuation_at(
        csi500_symbols,
        str(quarter_dates[0].date()) if quarter_dates else start,
        columns=["symbol", "market_cap"],
    )
    if not val_at_start.empty:
        top100 = val_at_start.nlargest(100, "market_cap").index.tolist()
    else:
        top100 = csi500_symbols[:100]

    results: dict[str, list[float]] = {
        "逻辑回归": [],
        "SVM": [],
        "随机森林": [],
    }
    benchmark_rets: list[float] = []
    quarter_labels: list[str] = []

    for i in range(train_quarters, len(quarter_dates) - 1):
        train_dates = quarter_dates[i - train_quarters : i]
        test_date = quarter_dates[i]
        next_date = quarter_dates[i + 1]

        ql = f"{test_date.year}-Q{(test_date.month - 1) // 3 + 1}"
        quarter_labels.append(ql)

        if verbose:
            print(f"\n--- {ql} ---")
            print(
                f"  训练期: {str(train_dates[0].date())[:7]} → {str(train_dates[-1].date())[:7]}"
            )

        # 训练数据
        train_data = prepare_training_data(train_dates, top100)
        if train_data is None:
            if verbose:
                print("  训练数据不足，跳过")
            continue

        X_train, y_train = train_data
        if verbose:
            print(f"  训练样本: {len(X_train)}")

        # 测试数据
        test_feat = load_valuation_at(top100, str(test_date.date()), FEATURE_COLS)
        if test_feat.empty:
            continue
        test_feat = test_feat.replace([np.inf, -np.inf], np.nan).dropna()
        X_test = test_feat.fillna(0)

        test_stocks = X_test.index.tolist()
        returns = load_stock_returns(
            test_stocks, str(test_date.date()), str(next_date.date())
        )
        if returns.empty:
            continue

        p0 = returns[returns.index >= pd.Timestamp(test_date.date())]
        p1 = returns[returns.index <= pd.Timestamp(next_date.date())]

        if p0.empty or p1.empty:
            continue

        close0 = p1.iloc[0]  # use test_date's close
        close1 = p1.iloc[-1]  # use next_date's close
        # Actually use test_date or next available
        close0 = (
            returns.iloc[0]
            if returns.index[0] >= pd.Timestamp(test_date.date())
            else pd.Series(dtype=float)
        )
        close1 = returns.iloc[-1]
        ret = (
            (close1 / close0 - 1).dropna()
            if not close0.empty
            else pd.Series(dtype=float)
        )

        # 更好的方式：用 test_date 和 next_date 的收盘价
        test_prices = load_stock_returns(
            test_stocks, str(test_date.date()), str(next_date.date())
        )
        if test_prices.empty:
            continue
        if pd.Timestamp(test_date.date()) in test_prices.index:
            c0 = test_prices.loc[pd.Timestamp(test_date.date())]
        else:
            c0 = test_prices.iloc[0]
        if pd.Timestamp(next_date.date()) in test_prices.index:
            c1 = test_prices.loc[pd.Timestamp(next_date.date())]
        else:
            c1 = test_prices.iloc[-1]
        ret = (c1 / c0 - 1).dropna()

        common = X_test.index.intersection(ret.index)
        if len(common) < 5:
            continue
        X_test = X_test.loc[common]
        ret = ret.loc[common]

        # 基准收益 (等权)
        bench_ret = float(ret.mean()) - cost
        benchmark_rets.append(bench_ret)

        # 标准化
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test.values)

        # 模型
        models: dict[str, object] = {
            "逻辑回归": LogisticRegression(C=100, max_iter=200, random_state=42),
            "SVM": SVC(kernel="rbf", probability=True, C=1.0, random_state=42),
            "随机森林": RandomForestClassifier(
                n_estimators=50, max_depth=3, random_state=42
            ),
        }

        for name, model in models.items():
            try:
                model.fit(X_train_s, y_train)
                proba = model.predict_proba(X_test_s)[:, 1]
                selected = pd.Series(proba, index=X_test.index).nlargest(top_n).index
                available = [s for s in selected if s in ret.index]
                if available:
                    net_return = float(ret.loc[available].mean()) - cost
                else:
                    net_return = 0.0
                results[name].append(net_return)
                if verbose:
                    excess = net_return - bench_ret
                    print(
                        f"  {name}: {len(available)}只, 收益={net_return:.2%}, 超额={excess:.2%}"
                    )
            except Exception as e:
                results[name].append(0.0)
                if verbose:
                    print(f"  {name}: 错误 - {e}")

    # ── 汇总 ──
    summary = _summarize_results(
        results, benchmark_rets, quarter_labels, initial_capital, train_quarters, top_n
    )
    summary["run_time_s"] = round(time.time() - t0, 2)
    return summary


def _summarize_results(
    results: dict[str, list[float]],
    benchmark_rets: list[float],
    quarter_labels: list[str],
    initial_capital: float,
    train_quarters: int,
    top_n: int,
) -> dict:
    """汇总回测结果。"""
    bench_series = pd.Series(benchmark_rets)
    bench_cum = (
        float((1 + bench_series).cumprod().iloc[-1] - 1)
        if len(bench_series) > 0
        else 0.0
    )
    bench_win = float((bench_series > 0).mean()) if len(bench_series) > 0 else 0.0

    model_summaries: dict[str, dict] = {}
    for name, rets in results.items():
        if not rets:
            continue
        s = pd.Series(rets)
        total = float((1 + s).cumprod().iloc[-1] - 1)
        ann = float((1 + total) ** (4 / len(s)) - 1) if len(s) > 0 else 0.0
        win = float((s > 0).mean())
        avg = float(s.mean())
        sharpe = float(s.mean() / s.std() * 2) if s.std() > 0 else 0.0
        cumprod = (1 + s).cumprod()
        max_dd = float((cumprod / cumprod.cummax() - 1).min())

        bench_aligned = pd.Series(benchmark_rets[: len(s)])
        excess = s - bench_aligned
        ir = float(excess.mean() / excess.std() * 2) if excess.std() > 0 else 0.0

        model_summaries[name] = {
            "total_return": round(total * 100, 4),
            "annual_return": round(ann * 100, 4),
            "quarter_win_rate": round(win * 100, 2),
            "avg_quarter_return": round(avg * 100, 4),
            "sharpe_ratio": round(sharpe, 4),
            "information_ratio": round(ir, 4),
            "max_drawdown": round(max_dd * 100, 4),
            "n_quarters": len(s),
            "win_quarters": int((s > 0).sum()),
        }

    return {
        "run_id": (
            f"ml_logistic_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        ),
        "status": "ok",
        "strategy": {
            "name": "ML 多因子选股 (逻辑回归)",
            "stock_pool": "CSI500 Top100 by market_cap",
            "features": FEATURE_COLS,
            "top_n": top_n,
            "train_quarters": train_quarters,
            "rebalance": "quarterly",
            "cost": 0.002,
        },
        "benchmark": {
            "name": "CSI500 等权",
            "total_return": round(bench_cum * 100, 4),
            "quarter_win_rate": round(bench_win * 100, 2),
        },
        "models": model_summaries,
        "quarterly_timeline": {
            quarter_labels[i]: {
                "benchmark": round(benchmark_rets[i] * 100, 4),
                **{
                    name: round(results[name][i] * 100, 4)
                    for name in results
                    if i < len(results[name])
                },
            }
            for i in range(min(len(quarter_labels), len(benchmark_rets)))
        },
    }


# ── 输出 ────────────────────────────────────────────────────────────


def write_output(results: dict) -> Path:
    """写 result.json + report.md + manifest.json。"""
    run_id = results["run_id"]
    out_dir = TEMP_EVALUATION_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "result.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str)
    )

    strat = results["strategy"]
    bench = results["benchmark"]

    models_text = ""
    for name, m in results["models"].items():
        models_text += (
            f"\n### {name}\n"
            f"| 指标 | 值 |\n"
            f"|---|---|\n"
            f"| 累计收益 | {m['total_return']:.2f}% |\n"
            f"| 年化收益 | {m['annual_return']:.2f}% |\n"
            f"| 季度胜率 | {m['quarter_win_rate']:.1f}% ({m['win_quarters']}/{m['n_quarters']}) |\n"
            f"| 季均收益 | {m['avg_quarter_return']:.2f}% |\n"
            f"| 夏普比率 | {m['sharpe_ratio']:.3f} |\n"
            f"| 信息比率 | {m['information_ratio']:.3f} |\n"
            f"| 最大回撤 | {m['max_drawdown']:.2f}% |\n"
        )

    timeline_text = ""
    for ql, data in results["quarterly_timeline"].items():
        model_vals = " ".join(
            f"{k}={v:.2f}%" for k, v in data.items() if k != "benchmark"
        )
        timeline_text += f"| {ql} | {data['benchmark']:.2f}% | {model_vals} |\n"

    report = f"""# ML 多因子选股回测报告

## 策略配置
- 股票池: {strat["stock_pool"]}
- 特征因子: {", ".join(strat["features"])}
- 持仓数量: {strat["top_n"]} 只
- 训练窗口: {strat["train_quarters"]} 个季度
- 调仓频率: {strat["rebalance"]}
- 交易成本: {strat["cost"]:.1%} 双边

## 基准 ({bench["name"]})
- 累计收益: {bench["total_return"]:.2f}%
- 季度胜率: {bench["quarter_win_rate"]:.1f}%

## 模型对比
{models_text}

## 季度明细
| 季度 | 基准 | 各模型收益 |
|---|---|---|
{timeline_text}

## 数据来源
- 股票行情: `data_cache/market_data/daily/stock_daily/`
- 估值数据: `data_cache/market_data/daily/stock_valuation/`
- 成分股权重: `data_cache/market_data/daily/index_weight/`
- 回测时间: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
"""
    (out_dir / "report.md").write_text(report)

    manifest = {
        "command": "scripts/ml_logistic_multifactor.py",
        "exit_code": 0,
        "run_time_s": results.get("run_time_s", 0),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n✅ 输出目录: {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="ML 多因子选股 (walk-forward)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--top-n", type=int, default=10, help="持仓数量")
    parser.add_argument("--train-quarters", type=int, default=6, help="训练季度数")
    args = parser.parse_args()

    results = walkforward_backtest(
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        train_quarters=args.train_quarters,
    )
    write_output(results)

    # 打印简易摘要
    print(f"\n{'=' * 55}")
    print("  ML 多因子选股结果汇总")
    print(f"{'=' * 55}")
    for name, m in results["models"].items():
        print(
            f"  {name}: 累计={m['total_return']:.2f}%  "
            f"年化={m['annual_return']:.2f}%  "
            f"夏普={m['sharpe_ratio']:.3f}  "
            f"胜率={m['quarter_win_rate']:.1f}%"
        )
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
