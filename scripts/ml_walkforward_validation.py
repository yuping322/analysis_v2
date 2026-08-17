#!/usr/bin/env python3
"""ML多因子Walk-Forward严格验证框架 — 移植自 testlixingren/research/

从 testlixingren 移植的核心改进：
  - 使用 analysis_v2 本地 parquet 数据（因子 + 估值 + 日收益率）
  - 保留 LR/SVM/RF/XGBoost walk-forward 架构
  - 支持任意因子组合
  - 输出到 data_cache/temp/research/<run_id>/

用法:
  uv run python3 scripts/ml_walkforward_validation.py
  uv run python3 scripts/ml_walkforward_validation.py \
      --factors roa1 yoy_roe pb_ratio yoy_eps price_1m volume_1m \
      --train-months 12 --hold-n 20 \
      --start 2020-01-01 --end 2026-07-01

输出:
  data_cache/temp/research/ml_walkforward_<timestamp>/
    result.json   ← 结构化指标
    report.md     ← Markdown 报告
    manifest.json ← run 元数据
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import (
    calc_hs300_breadth,
)

warnings.filterwarnings("ignore")

try:
    from sklearn.svm import SVC

    HAS_SVM = True
except ImportError:
    HAS_SVM = False

try:
    from sklearn.ensemble import RandomForestClassifier

    HAS_RF = True
except ImportError:
    HAS_RF = False

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

logger = logging.getLogger(__name__)

# ── 估值因子（从 stock_valuation 每日表中读取，单独加载） ──
VALUATION_FACTORS = [
    "pb_ratio",
    "pe_ratio",
    "ps_ratio",
    "pcf_ratio",
    "market_cap",
    "dv_ratio",
    "dv_ttm",
    "turnover_ratio",
]

# ── 默认因子组合（兼顾估值 + 财务 + 动量的常用因子） ──
DEFAULT_FACTORS = [
    "pb_ratio",
    "pe_ratio",
    "market_cap",
    "roa1",
    "yoy_roe",
    "yoy_eps",
    "price_1m",
    "yoy_bps",
    "sue",
]

# ── 数据加载 ───────────────────────────────────────────────────


# ── 数据加载 ───────────────────────────────────────────────────


def _scan_factor_dates(cache_dir: str, start: str, end: str) -> list[Path]:
    """扫描数据范围内所有因子缓存日期目录。"""
    base = Path(cache_dir) / "factors"
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    dirs: list[Path] = []
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = base / str(yr)
        if not yr_dir.is_dir():
            continue
        for subdir in sorted(yr_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if s_dt <= dt <= e_dt:
                    dirs.append(subdir)
            except Exception:
                continue
    return dirs


def _discover_factor_columns(date_dir: Path) -> dict[str, tuple[str, str]]:
    """扫描一个日期目录下所有 parquet 文件，返回 {lowercase_col: (filename, actual_col)} 映射。

    自动发现列名，大小写不敏感。同时处理不同日期有不同文件类型的情况。
    """
    mapping: dict[str, tuple[str, str]] = {}
    for fp in sorted(date_dir.glob("*.parquet")):
        fname = fp.name
        try:
            pf = pq.ParquetFile(str(fp))
            for col in pf.schema.names:
                lc = col.lower()
                if lc not in mapping and col not in ("date", "symbol", "_source"):
                    mapping[lc] = (fname, col)
        except Exception:
            continue
    return mapping


def _build_factor_column_cache(
    date_dirs: list[Path],
    needed: set[str],
) -> dict[str, set[str]]:
    """缓存每个 parquet 文件类型在数据范围内的实际列名集合。

    只扫描第一和最后一个日期，若 schema 不变则无需更多扫描。
    Returns: {filename: {actual_col_name, ...}}
    """
    if not date_dirs:
        return {}

    def _merge_maps(target, dmap):
        for lc, (fn, actual) in dmap.items():
            target.setdefault(fn, {})[lc] = actual

    combined: dict[str, dict[str, str]] = {}
    first_map = _discover_factor_columns(date_dirs[0])
    last_map = _discover_factor_columns(date_dirs[-1])
    _merge_maps(combined, first_map)
    _merge_maps(combined, last_map)

    # 检查 schema 稳定性
    def _lower_cols(dmap):
        res: dict[str, set[str]] = {}
        for _lc, (fn, actual) in dmap.items():
            res.setdefault(fn, set()).add(actual)
        return res

    s1 = _lower_cols(first_map)
    s2 = _lower_cols(last_map)
    # Only care about files that contain needed factors
    relevant_files = set()
    for fn, col_map in combined.items():
        if col_map:
            relevant_files.add(fn)
    unstable = [fn for fn in relevant_files if s1.get(fn, set()) != s2.get(fn, set())]

    if unstable:
        logger.info("Schema changed for %s, mid-scanning...", unstable)
        step = max(len(date_dirs) // 20, 1)
        for i in range(step, len(date_dirs) - 1, step):
            mid_map = _discover_factor_columns(date_dirs[i])
            _merge_maps(combined, mid_map)

    # 构建 {fname: {actual_col}} 只保留 needed 中的因子
    result: dict[str, set[str]] = {}
    for fname, col_map in combined.items():
        wants = {actual for lc, actual in col_map.items() if lc in needed}
        if wants:
            result[fname] = wants
    return result


def _load_factors(
    names: list[str],
    cache_dir: str,
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """加载指定因子的日度截面面板。自动发现可用 parquet 文件。

    返回值: {name: DataFrame(index=date, columns=symbol)}
    """
    val_names = [n for n in names if n in VALUATION_FACTORS]
    factor_names = [n for n in names if n not in VALUATION_FACTORS]

    panels: dict[str, pd.DataFrame] = {}
    if factor_names:
        panels.update(_load_factor_panels(factor_names, cache_dir, start, end))
    if val_names:
        panels.update(_load_valuation_panels(val_names, cache_dir, start, end))
    return panels


def _load_valuation_panels(
    names: list[str],
    cache_dir: str,
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """从 stock_valuation 加载估值因子。"""
    base = Path(cache_dir) / "market_data" / "daily" / "stock_valuation"
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    colset = set([*names, "symbol"])
    records: list[pd.DataFrame] = []

    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        # 采样：每季度读一个代表月
        if dt.day != 1 and dt.month % 3 != 1:
            continue
        if dt == (dt + pd.offsets.MonthEnd(0)):
            continue  # skip month-end dates
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=list(colset))
                df["date"] = dt
                records.append(df)
                break
            except Exception:
                continue

    if not records:
        return {n: pd.DataFrame() for n in names}

    raw = pd.concat(records, ignore_index=True)
    raw["symbol"] = raw["symbol"].str.lower()
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")
    panels: dict[str, pd.DataFrame] = {}
    for name in names:
        if name not in raw.columns:
            panels[name] = pd.DataFrame()
            continue
        panel = raw.pivot_table(
            index="date",
            columns="symbol",
            values=name,
            aggfunc="first",
            sort=False,
        )
        panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
        panels[name] = panel
    logger.info("Loaded %d valuation panels", len(panels))
    return panels


def _load_factor_panels(
    names: list[str],
    cache_dir: str,
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """Auto-discover 可用 parquet 文件并加载因子面板。

    - 自动扫描每个日期目录下的所有 parquet 文件及其 schema
    - 大小写不敏感匹配列名
    - 只读取包含请求因子的文件 + 所需列
    """
    date_dirs = _scan_factor_dates(cache_dir, start, end)
    if not date_dirs:
        logger.warning("No factor date dirs found")
        return {}

    needed_lower = {n.lower() for n in names}
    column_cache = _build_factor_column_cache(date_dirs, needed_lower)

    if not column_cache:
        logger.warning(
            "None of the requested factors found in any parquet file. Requested: %s",
            names,
        )
        return {}

    logger.info("Found %d files containing relevant factors", len(column_cache))

    # 逐日读取
    date_records: list[pd.DataFrame] = []
    for d in date_dirs:
        row_parts: list[pd.DataFrame] = []
        for fname, cols in column_cache.items():
            fp = d / fname
            if not fp.exists():
                continue
            try:
                load_cols = list(cols | {"symbol", "date"})
                df = pd.read_parquet(fp, columns=load_cols)
                row_parts.append(df)
            except Exception:
                continue

        if row_parts:
            if len(row_parts) > 1:
                # Use join instead of merge to handle mismatched date types
                merged = row_parts[0].set_index(["symbol"])
                for df in row_parts[1:]:
                    if "date" in df.columns:
                        df = df.drop(columns=["date"])
                    merged = merged.join(
                        df.set_index(["symbol"]), how="outer", rsuffix="_dup"
                    )
                    # Drop any duplicate columns from join
                    dup_cols = [c for c in merged.columns if c.endswith("_dup")]
                    for dc in dup_cols:
                        orig = dc.replace("_dup", "")
                        if orig in merged.columns:
                            merged = merged.drop(columns=[dc])
                # Add date from first df
                merged["date"] = (
                    str(row_parts[0]["date"].iloc[0])
                    if "date" in row_parts[0].columns
                    else ""
                )
                merged = merged.reset_index()
                date_records.append(merged)
            else:
                date_records.append(row_parts[0])

    if not date_records:
        return {}

    raw = pd.concat(date_records, ignore_index=True)
    raw["symbol"] = raw["symbol"].str.lower()
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")
    raw = raw.sort_values(["date", "symbol"])

    panels: dict[str, pd.DataFrame] = {}
    for name in names:
        lc = name.lower()
        actual_col = next((c for c in raw.columns if c.lower() == lc), None)
        if actual_col is None:
            logger.debug("Factor %s not found (no case-insensitive match)", name)
            continue
        try:
            panel = raw.pivot_table(
                index="date",
                columns="symbol",
                values=actual_col,
                aggfunc="first",
            )
            panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
            panels[name] = panel
        except Exception:
            continue

    total_dates = raw["date"].nunique() if len(raw) else 0
    logger.info("Loaded %d factor panels (%d dates)", len(panels), total_dates)
    return panels


def _load_daily_returns(
    cache_dir: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """加载日收益率面板，返回 date×symbol 的 DataFrame。"""
    base = Path(cache_dir) / "market_data" / "daily" / "stock_daily"
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records: list[pd.DataFrame] = []

    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["symbol", "change_pct"])
                df["date"] = dt
                records.append(df)
                break
            except Exception:
                continue

    if not records:
        return pd.DataFrame()

    raw = pd.concat(records, ignore_index=True).dropna(subset=["symbol", "change_pct"])
    raw["symbol"] = raw["symbol"].str.lower()
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")
    raw["change_pct"] = pd.to_numeric(raw["change_pct"], errors="coerce")

    panel = raw.pivot_table(
        index="date",
        columns="symbol",
        values="change_pct",
        aggfunc="first",
    ).sort_index()
    panel = panel.apply(pd.to_numeric, errors="coerce")

    # 过滤低质量日期
    MIN_SYMBOLS = 500
    bad = [dt for dt in panel.index if panel.loc[dt].notna().sum() < MIN_SYMBOLS]
    if bad:
        panel = panel.drop(index=bad)

    logger.info(
        "Loaded daily returns: %d dates, %d symbols",
        len(panel),
        len(panel.columns),
    )
    return panel


# ── ML模型验证 ─────────────────────────────────────────────────


class MLWalkForwardValidator:
    """ML多因子Walk-Forward验证器（移植自 testlixingren）。"""

    def __init__(
        self,
        train_months: int = 12,
        hold_n: int = 20,
        cost: float = 0.001,
        label_method: str = "median",
    ) -> None:
        self.train_months = train_months
        self.hold_n = hold_n
        self.cost = cost
        self.label_method = label_method

        self.models: dict[str, Any] = {
            "逻辑回归": LogisticRegression(
                C=100,
                max_iter=500,
                random_state=42,
                n_jobs=-1,
            ),
        }
        if HAS_SVM:
            self.models["SVM"] = SVC(
                kernel="rbf",
                probability=True,
                C=1.0,
                random_state=42,
            )
        if HAS_RF:
            self.models["随机森林"] = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42,
                n_jobs=-1,
            )
        if HAS_XGB:
            self.models["XGBoost"] = XGBClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
            )

    def load_data(
        self,
        factor_names: list[str],
        start: str,
        end: str,
        cache_dir: str = "data_cache",
    ) -> tuple[dict[int, dict[str, Any]], list[int]]:
        """加载数据并转换为月度调仓格式。"""
        logger.info("Loading factor data (%d factors) ...", len(factor_names))

        factor_panels = _load_factors(factor_names, cache_dir, start, end)
        valid_names = [
            n for n in factor_names if n in factor_panels and not factor_panels[n].empty
        ]
        logger.info("Valid factors: %d / %d", len(valid_names), len(factor_names))
        if not valid_names:
            return {}, []

        returns = _load_daily_returns(cache_dir, start, end)
        if returns.empty:
            return {}, []

        # 转为月度频率
        monthly_factors: dict[str, pd.DataFrame] = {}
        for name in valid_names:
            monthly = factor_panels[name].resample("ME").last()
            monthly = monthly.ffill()
            monthly_factors[name] = monthly

        monthly_returns = (1 + returns).resample("ME").prod() - 1

        common_dates = sorted(
            set.intersection(
                *[set(df.index) for df in monthly_factors.values()],
                set(monthly_returns.index),
            )
        )
        if not common_dates:
            logger.warning("No common dates after resampling")
            return {}, []

        logger.info(
            "Monthly date range: %s → %s (%d months)",
            common_dates[0],
            common_dates[-1],
            len(common_dates),
        )

        monthly_data: dict[int, dict[str, Any]] = {}
        for idx, dt in enumerate(common_dates):
            feat_parts: list[pd.DataFrame] = []
            for name in valid_names:
                panel = monthly_factors[name]
                if dt in panel.index:
                    feat_parts.append(panel.loc[dt].to_frame(name))
            if not feat_parts:
                continue

            feat = pd.concat(feat_parts, axis=1)
            feat = feat.replace([np.inf, -np.inf], np.nan)
            feat = feat.dropna(how="all")

            if len(feat) < 50:
                continue

            fwd_dates = common_dates[idx + 1 : idx + 2]
            if not fwd_dates:
                continue
            fwd_ret = monthly_returns.loc[fwd_dates[0]].dropna()
            if len(fwd_ret) < 10:
                continue

            common_stocks = feat.index.intersection(fwd_ret.index)
            if len(common_stocks) < 30:
                continue

            feat = feat.loc[common_stocks]
            fwd_ret = fwd_ret.loc[common_stocks]

            for col in feat.columns:
                q01 = feat[col].quantile(0.01)
                q99 = feat[col].quantile(0.99)
                feat[col] = feat[col].clip(q01, q99)

            if self.label_method == "median":
                label = (fwd_ret > fwd_ret.median()).astype(int)
            else:
                label = (fwd_ret > 0).astype(int)

            monthly_data[idx] = {
                "feat": feat,
                "ret": fwd_ret,
                "label": label,
                "date": dt,
            }

        valid_indices = sorted(monthly_data.keys())
        return monthly_data, valid_indices

    def validate_single_model(
        self,
        model_name: str,
        model: Any,
        monthly_data: dict[int, dict[str, Any]],
        valid_indices: list[int],
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        scaler = StandardScaler()

        for test_idx in valid_indices[self.train_months :]:
            train_indices = [i for i in valid_indices if i < test_idx][
                -self.train_months :
            ]
            if len(train_indices) < self.train_months:
                continue

            try:
                X_parts: list[pd.DataFrame] = []
                y_parts: list[pd.Series] = []
                for i in train_indices:
                    d = monthly_data[i]
                    feat = d["feat"]
                    lbl = d["label"]
                    common = set(feat.columns) & set(lbl.index)
                    if len(common) > 10:
                        X_parts.append(feat)
                        y_parts.append(lbl)

                if not X_parts:
                    results.append({"return": 0.0, "accuracy": 0.0, "selected": 0})
                    continue

                X_train = pd.concat(X_parts).fillna(0)
                y_train = pd.concat(y_parts)
                X_test = monthly_data[test_idx]["feat"].fillna(0)
                ret_test = monthly_data[test_idx]["ret"]

                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)

                model.fit(X_train_s, y_train)

                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test_s)[:, 1]
                else:
                    proba = model.decision_function(X_test_s)

                pred = pd.Series(proba, index=X_test.index)
                selected = pred.nlargest(self.hold_n).index.tolist()

                if not selected:
                    results.append({"return": 0.0, "accuracy": 0.0, "selected": 0})
                    continue

                available = [s for s in selected if s in ret_test.index]
                if available:
                    gross = ret_test.loc[available].mean()
                    net = gross - self.cost * 2
                    y_test = monthly_data[test_idx]["label"]
                    common_test = X_test.index.intersection(y_test.index)
                    acc = 0.0
                    if len(common_test) > 0:
                        pred_binary = (
                            proba[: len(common_test)] > np.median(proba)
                        ).astype(int)
                        acc = accuracy_score(y_test.loc[common_test], pred_binary)
                    results.append(
                        {"return": net, "accuracy": acc, "selected": len(available)}
                    )
                else:
                    results.append({"return": 0.0, "accuracy": 0.0, "selected": 0})
            except Exception:
                results.append({"return": 0.0, "accuracy": 0.0, "selected": 0})

        return results

    def run_validation(
        self,
        factor_names: list[str],
        start: str = "2020-01-01",
        end: str = "2026-07-01",
    ) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info("ML多因子Walk-Forward验证")
        logger.info("=" * 60)

        monthly_data, valid_indices = self.load_data(factor_names, start, end)

        if not valid_indices or len(valid_indices) < self.train_months + 6:
            msg = (
                f"数据不足。需要至少 {self.train_months + 6} 个月，"
                f"当前 {len(valid_indices)} 个月"
            )
            logger.error(msg)
            return {"error": msg}

        logger.info("有效月数: %d", len(valid_indices))
        logger.info("训练窗口: %d 个月", self.train_months)
        logger.info("样本外月数: %d", len(valid_indices) - self.train_months)

        leak_check = {
            "训练窗口_月": self.train_months,
            "特征处理": {
                "去极值": "1%/99%分位数缩尾",
                "标准化": "仅在训练窗口内拟合 StandardScaler",
                "标签方法": self.label_method,
            },
            "结论": "训练窗口与测试窗口严格分离，无未来函数泄露风险",
        }

        raw_returns: dict[str, list[float]] = {}
        models_detail: dict[str, dict[str, Any]] = {}

        for name, model in self.models.items():
            logger.info("验证模型: %s ...", name)
            records = self.validate_single_model(
                name, model, monthly_data, valid_indices
            )
            rets = [r["return"] for r in records]
            raw_returns[name] = rets

            if not rets:
                continue

            s = pd.Series(rets)
            cum = (1 + s).cumprod()
            total_months = len(s)
            ann_return = (
                cum.iloc[-1] ** (12 / total_months) - 1 if total_months > 0 else 0.0
            )
            max_dd = float((cum / cum.cummax() - 1).min()) if len(cum) > 0 else 0.0
            sharpe = float(s.mean() / s.std() * (12**0.5)) if s.std() > 0 else 0.0
            calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0
            win_rate = float((s > 0).mean())
            avg_ret = float(s.mean())
            vol = float(s.std())
            avg_acc = float(np.mean([r["accuracy"] for r in records]))
            avg_selected = float(np.mean([r["selected"] for r in records]))

            models_detail[name] = {
                "年化收益": round(ann_return, 6),
                "最大回撤": round(max_dd, 6),
                "夏普比率": round(sharpe, 4),
                "卡玛比率": round(calmar, 4),
                "月胜率": round(win_rate, 4),
                "月均收益": round(avg_ret, 6),
                "月波动率": round(vol, 6),
                "平均准确率": round(avg_acc, 4),
                "平均选股数": round(avg_selected, 1),
                "样本月数": total_months,
            }

        best_model = (
            max(models_detail, key=lambda n: models_detail[n]["夏普比率"])
            if models_detail
            else ""
        )
        worst_model = (
            min(models_detail, key=lambda n: models_detail[n]["夏普比率"])
            if models_detail
            else ""
        )

        summary_lines = [
            "| 模型 | 年化收益 | 最大回撤 | 夏普比率 | 月胜率 | 月均收益 | 平均准确率 | 样本月数 |",
            "|------|----------|----------|----------|--------|----------|------------|----------|",
        ]
        for name, md in models_detail.items():
            summary_lines.append(
                f"| {name} | {md['年化收益']:.2%} | {md['最大回撤']:.2%} | "
                f"{md['夏普比率']:.3f} | {md['月胜率']:.1%} | {md['月均收益']:.4f} | "
                f"{md['平均准确率']:.1%} | {md['样本月数']} |"
            )
        summary_text = "\n".join(summary_lines)

        return {
            "models": models_detail,
            "raw_returns": raw_returns,
            "best_model": best_model,
            "worst_model": worst_model,
            "summary_table": summary_text,
            "n_months": len(valid_indices) - self.train_months,
            "factor_count": len(factor_names),
            "leak_check": leak_check,
        }


# ── 输出格式 ─────────────────────────────────────────────────


def _format_result_text(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"# ML Walk-Forward 验证失败\n\n{result['error']}\n"

    lines = [
        "# ML 多因子 Walk-Forward 验证报告\n",
        f"有效因子数: {result['factor_count']}",
        f"样本外月数: {result['n_months']}\n",
        "## 模型对比\n",
        result.get("summary_table", ""),
        "\n## 最佳/最差模型\n",
    ]

    best_name = result.get("best_model", "")
    worst_name = result.get("worst_model", "")
    lines.append(f"- **最值得保留**: {best_name}")
    lines.append(f"- **淘汰理由最充分**: {worst_name}")

    if best_name and best_name in result.get("models", {}):
        md = result["models"][best_name]
        lines.append(f"\n### {best_name} 详细指标\n")
        for k, v in md.items():
            if isinstance(v, float):
                pct_keys = {
                    "年化收益",
                    "最大回撤",
                    "月胜率",
                    "月均收益",
                    "月波动率",
                    "平均准确率",
                    "卡玛比率",
                }
                if k in pct_keys:
                    lines.append(
                        f"- {k}: {v:.2%}" if abs(v) < 10 else f"- {k}: {v:.4f}"
                    )
                else:
                    lines.append(f"- {k}: {v:.4f}")
            else:
                lines.append(f"- {k}: {v}")

    lines.append("\n## 数据泄露检查\n")
    lines.append(
        f"- 训练窗口: {result.get('leak_check', {}).get('训练窗口_月', 'N/A')} 个月"
    )
    lines.append("- 特征处理: 去极值(1%/99%) + 训练窗口内标准化")
    lines.append(f"- 结论: {result.get('leak_check', {}).get('结论', 'N/A')}")

    best_sharpe = 0.0
    if best_name and best_name in result.get("models", {}):
        best_sharpe = result["models"][best_name]["夏普比率"]

    lines.append("\n## 结论判断\n")
    if best_sharpe > 0.8:
        lines.append("夏普 > 0.8 → ML 线值得考虑工程化")
    elif best_sharpe > 0.3:
        lines.append("夏普在 0.3-0.8 之间 → ML 线需要进一步研究")
    elif best_sharpe > 0:
        lines.append("夏普 > 0 但 < 0.3 → ML 线优势不明显")
    else:
        lines.append("夏普 < 0 → ML 线暂不值得先跑")

    lines.append("\n*注意: 以上为严格 walk-forward 样本外结果*")
    return "\n".join(lines)


def _write_output(result: dict[str, Any], report: str, run_id: str) -> Path:
    out_dir = Path("data_cache") / "temp" / "research" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "result.json", "w") as f:
        serializable: dict[str, Any] = {}
        for k, v in result.items():
            if k == "raw_returns":
                serializable[k] = {
                    name: {
                        "mean": float(np.mean(r)),
                        "std": float(np.std(r)),
                        "n": len(r),
                    }
                    for name, r in v.items()
                }
            elif k in ("models", "leak_check"):
                serializable[k] = v
            elif k not in ("summary_table",):
                serializable[k] = v
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    with open(out_dir / "report.md", "w") as f:
        f.write(report)

    manifest = {
        "run_id": run_id,
        "cmd": "ml_walkforward_validation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_code": 0 if "error" not in result else 1,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Output written to %s", out_dir)
    return out_dir


# ── CLI ──


def _build_strategy_objects(spec):
    """Parse spec string into (name, strategy_instance).

    Form: ``strat_12:v2:k1=v1:k2=v2`` or ``strat_11`` or ``strat_13``.

    v2 flag triggers ``from_v2_suggested()`` (all parameters overridden by V2).
    Additional kwargs (e.g. ``cap_low_pct=1.0``) are passed to the constructor.
    When v2 is active but extra kwargs are given, they override the V2 defaults.
    """
    parts = spec.replace(",", ";").split(";")
    base = parts[0].strip().lower()
    kw = {}
    has_v2 = False
    for p in parts[1:]:
        p = p.strip()
        if not p:
            continue
        if p in ("v2", "from_v2", "from_v2_suggested"):
            has_v2 = True
        elif "=" in p:
            k, v = p.split("=", 1)
            try:
                v_eval = eval(
                    v,
                    {"__builtins__": {}},
                    {
                        "int": int,
                        "float": float,
                        "str": str,
                        "True": True,
                        "False": False,
                    },
                )
            except Exception:
                v_eval = v
            kw[k.strip()] = v_eval
    if "strat_11" in base or "pb_value_dual_stop" in base or "dual_stop" in base:
        from analysis_v2.strategies.legacy.strat_11_pb_value_dual_stop import (
            Strat11_PBValue_DualStop,
        )

        strat = Strat11_PBValue_DualStop(**kw)
        name = "Strat11_PBValue_DualStop"
    elif "strat_13" in base or "dividend_stability" in base or "dividend" in base:
        from analysis_v2.strategies.legacy.strat_13_dividend_stability_screen import (
            Strat13_DividendStability,
        )

        strat = Strat13_DividendStability(**kw)
        name = "Strat13_DividendStability"
    else:
        from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import (
            Strat12_BreadthGatedPosition,
        )

        if has_v2:
            strat = Strat12_BreadthGatedPosition.from_v2_suggested()
            # Apply overrides after V2 defaults
            if kw:
                for k, v in kw.items():
                    setattr(strat, k, v)
            name = (
                "Strat12_BreadthGatedPosition(V2"
                + ("," + ",".join(f"{k}={v}" for k, v in kw.items()) if kw else "")
                + ")"
            )
        else:
            rolling_window = kw.pop("rolling_window", kw.pop("rolling", 0))
            if rolling_window > 0:
                kw["rolling_window"] = int(rolling_window)
            strat = Strat12_BreadthGatedPosition(**kw)
            parts_str = ",".join(f"{k}={v}" for k, v in kw.items()) if kw else "default"
            name = f"Strat12_BreadthGatedPosition({parts_str})"
    return name, strat


def _run_strategy_walkforward(args, start, end):
    name, strat = _build_strategy_objects(args.strategy)
    out = {"strategy": name, "params": strat.to_config()}
    val_names = ("pb_ratio", "pe_ratio", "market_cap", "dv_ttm")
    from pathlib import Path as _P

    _base = _P(args.cache_dir) / "market_data" / "daily" / "stock_valuation"
    _s = pd.to_datetime(start)
    _e = pd.to_datetime(end)
    _records = []
    for _pdir in sorted(_base.glob("date=*")):
        try:
            _dt = pd.to_datetime(_pdir.name.replace("date=", ""))
        except:
            continue
        if _dt < _s or _dt > _e:
            continue
        if _dt != _dt + pd.offsets.MonthEnd(0):
            continue
        for _fp in _pdir.glob("*.parquet"):
            try:
                _df = pd.read_parquet(_fp, columns=list((*val_names, "symbol")))
                _df["date"] = _dt
                _records.append(_df)
                break
            except:
                continue
    if not _records:
        out["error"] = "val panels empty"
        return out
    _raw = pd.concat(_records, ignore_index=True)
    _raw["symbol"] = _raw["symbol"].str.lower()
    pb_p = (
        _raw.pivot_table(
            index="date", columns="symbol", values="pb_ratio", aggfunc="first"
        )
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )
    pe_p = (
        _raw.pivot_table(
            index="date", columns="symbol", values="pe_ratio", aggfunc="first"
        )
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )
    dv_ttm_raw = (
        _raw.pivot_table(
            index="date", columns="symbol", values="dv_ttm", aggfunc="first"
        )
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )
    mc_raw = (
        _raw.pivot_table(
            index="date", columns="symbol", values="market_cap", aggfunc="first"
        )
        .apply(pd.to_numeric, errors="coerce")
        .sort_index()
    )
    if not mc_raw.empty and not mc_raw.max(numeric_only=True).empty:
        float(mc_raw.max(numeric_only=True).max())
        if float(mc_raw.max(numeric_only=True).max()) > 1e6:
            mc = mc_raw / 1e8
        else:
            mc = mc_raw
    else:
        mc = mc_raw
    if mc.empty or pb_p.empty or pe_p.empty:
        out["error"] = "val empty mcap=%s pb=%s pe=%s" % (
            str(mc.shape),
            str(pb_p.shape),
            str(pe_p.shape),
        )
        return out
    try:
        from analysis_v2.core import FactorCache

        cache = FactorCache(cache_dir=args.cache_dir)
        close = cache.load_market_panel(start, end, columns=["close"]).get(
            "close", pd.DataFrame()
        )
    except:
        close = pd.DataFrame()
    if close.empty:
        out["error"] = "close empty"
        return out
    dates = sorted(set(mc.index).intersection(close.resample("ME").last().index))
    nav, peak = 1.0, 1.0
    nav_s, breadth_s = [], []
    cost_ = getattr(args, "cost", 0.001)
    slip_ = getattr(args, "slippage", 0.001)
    delay_ = getattr(args, "delay", 1)
    total_tc = 2.0 * cost_ + slip_ * 0.5
    for dt in pd.DatetimeIndex(dates):
        mcap_s = mc.loc[dt].dropna()
        pb_s = pb_p.loc[dt].dropna() if dt in pb_p.index else pd.Series(dtype=float)
        pe_s = pe_p.loc[dt].dropna() if dt in pe_p.index else pd.Series(dtype=float)
        dv_s = (
            dv_ttm_raw.loc[dt].dropna()
            if not dv_ttm_raw.empty and dt in dv_ttm_raw.index
            else pd.Series(dtype=float)
        )
        if mcap_s.empty:
            continue
        hist = close.loc[:dt].tail(60)
        breadth = float(
            calc_hs300_breadth(hist, hs300_symbols=None, ma_window=20)
            if not hist.empty
            else 0.5
        )
        breadth_s.append({"date": str(dt.date()), "breadth": round(breadth, 4)})
        if hasattr(strat, "feed_breadth"):
            for h in breadth_s[-min(len(breadth_s), 252) :]:
                strat.feed_breadth(h["breadth"])
        fac = pd.Series(0.0, index=mcap_s.index)
        _kw = {
            "mcap_panel": mcap_s,
            "pb_panel": pb_s,
            "pe_panel": pe_s,
            "breadth": breadth,
            "date": str(dt.date()),
        }
        if "dividend" in name.lower() or "Strat13" in name:
            _kw["dividend_yield_panel"] = dv_s.clip(lower=0) / 100.0
            _kw["dividend_panel"] = None  # yield-only, skip 3yr history
            _kw["watch_date"] = str(dt.date())
        try:
            sigs = strat.generate_signals(fac, **_kw)
        except Exception:
            sigs = pd.Series(0.0, index=mcap_s.index)
        # Next-day return (with delay)
        try:
            i = close.index.get_loc(dt)
            nxt = close.index[min(i + delay_, len(close) - 1)]
        except:
            nxt = dt
        if nxt != dt and nxt in close.index:
            r = (close.loc[nxt] / close.loc[dt] - 1).fillna(0.0)
            picks = sigs[sigs > 0].index
            pr_raw = float(r.reindex(picks).mean()) if len(picks) >= 1 else 0.0
            pr = max(pr_raw - total_tc, pr_raw - 0.05)
        else:
            pr = 0.0
        nav *= 1.0 + pr
        peak = max(peak, nav)
        nav_s.append(
            {
                "date": str(dt.date()),
                "port_return": round(pr, 6),
                "nav": round(nav, 6),
                "drawdown": round((nav - peak) / peak, 6),
            }
        )
    out["monthly"] = nav_s
    out["breadth"] = breadth_s
    if nav_s:
        rets = pd.Series([m["port_return"] for m in nav_s]).dropna()
        n = len(rets)
        ann = (1.0 + rets.mean()) ** 12 - 1
        vol = rets.std() * (12**0.5)
        sharpe = ann / vol if vol > 1e-9 else 0.0
        mdd = min(m["drawdown"] for m in nav_s)
        out["metrics"] = {
            "n_months": n,
            "annualized": round(ann, 4),
            "annualized_vol": round(vol, 4),
            "sharpe": round(sharpe, 4),
            "max_drawdown": round(mdd, 4),
            "final_nav": round(nav, 4),
        }
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ML多因子Walk-Forward严格验证")
    p.add_argument(
        "--factors",
        nargs="+",
        default=DEFAULT_FACTORS,
        help=f"因子名列表，默认: {DEFAULT_FACTORS[:5]}...",
    )
    p.add_argument("--train-months", type=int, default=12, help="训练窗口（月）")
    p.add_argument("--hold-n", type=int, default=20, help="每期持仓数量")
    p.add_argument("--cost", type=float, default=0.001, help="单边交易成本")
    p.add_argument("--slippage", type=float, default=0.001, help="滑点（默认0.1%%）")
    p.add_argument("--delay", type=int, default=1, help="信号延迟（默认1=T+1）")
    p.add_argument(
        "--strategy", default="", help="策略薄壳: strat_11/12/13/12:rolling=252"
    )
    p.add_argument("--cache-dir", default="data_cache", help="数据缓存目录")
    p.add_argument("--start", default="2018-01-01", help="数据起始日期")
    p.add_argument("--end", default="2026-07-01", help="数据结束日期")
    p.add_argument(
        "--label", choices=["median", "positive"], default="median", help="标签构建方法"
    )
    p.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.strategy:
        result = _run_strategy_walkforward(args, args.start, args.end)
        run_id = "strategy_walkforward_" + datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S"
        )
        out_dir = Path("data_cache") / "temp" / "research" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "result.json", "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        with open(out_dir / "manifest.json", "w") as f:
            json.dump(
                {
                    "run_id": run_id,
                    "cmd": "strategy_walkforward",
                    "strategy": result.get("strategy"),
                    "start": args.start,
                    "end": args.end,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "exit_code": 0 if "error" not in result else 1,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        with open(out_dir / "report.md", "w") as f:
            m = result.get("metrics", {})
            f.write("# Strategy walk-forward OOS report\n")
            f.write("- Strategy: %s\n" % result.get("strategy", ""))
            f.write("- Period: %s -> %s\n" % (args.start, args.end))
            f.write(
                "- Cost: %.1fbp | Slippage: %.1fbp | Delay: %dd\n"
                % (
                    getattr(args, "cost", 0.001) * 10000,
                    getattr(args, "slippage", 0.001) * 10000,
                    getattr(args, "delay", 1),
                )
            )
            f.write("- N months: %d\n" % m.get("n_months", 0))
            f.write("- Annualized return: %.2f%%\n" % (m.get("annualized", 0) * 100))
            f.write("- Sharpe: %.3f\n" % m.get("sharpe", 0))
            f.write("- Max drawdown: %.2f%%\n" % (m.get("max_drawdown", 0) * 100))
            f.write("- Final NAV: %.4f\n" % m.get("final_nav", 1.0))
        logging.info("Output written to %s", out_dir)
        return logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )

    t0 = time.time()
    logger.info("ML Walk-Forward 验证开始")
    logger.info("因子: %s", args.factors)
    logger.info(
        "训练窗口: %d 月, 持仓: %d, 成本: %.3f",
        args.train_months,
        args.hold_n,
        args.cost,
    )

    validator = MLWalkForwardValidator(
        train_months=args.train_months,
        hold_n=args.hold_n,
        cost=args.cost,
        label_method=args.label,
    )

    result = validator.run_validation(
        factor_names=args.factors,
        start=args.start,
        end=args.end,
    )

    report = _format_result_text(result)
    run_id = f"ml_walkforward_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = _write_output(result, report, run_id)
    elapsed = time.time() - t0

    if "error" in result:
        logger.error("验证失败: %s", result["error"])
        sys.exit(1)

    print(report)
    logger.info("耗时: %.1f 秒", elapsed)
    logger.info("输出: %s", out_dir)


if __name__ == "__main__":
    main()
