"""Lookahead bias audit — 单因子级 API.

跟 pit_audit.py 同风格：给定 (factor_panel, close_panel) 与一些上下文，
返回 LookaheadAuditResult，告诉调用者该因子是否有未来函数嫌疑。

四个 detector (d1, d2, d3, d4 中的 d3 留给批量 runner，单因子 API 不跑):
  D1 (expr lookahead)         — expr 字符串里是否含 shift(-n)/lead/forward 等
  D2 (t-vs-t / t-vs-t+1 IC)   — 同日收益相关是否远强于次日收益
  D4 (IR vs n_dates 匹配)     — IR 异常高与样本量是否匹配
  D5 (经济含义合理性)          — subclass + IR 是否合乎因子的先验类别

总评分 0-100，分级 critical/high/medium/low。

参考: docs/plans/audit_lookahead_fullscan_20260723.md
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# ─────────────────── 常量 ───────────────────

# 检测器权重 (与 docs/plans §3 一致)
W_D1 = 30
W_D2 = 25
W_D4 = 20
W_D5 = 10

# 薄样本门槛
MIN_DATES_IC_RELIABLE = 30

# d1 lookahead 正则
_RE_LOOKAHEAD = re.compile(
    r"shift\(\s*-\d|\.lead\(|forward|lead\s*\(|next_day|t\+1|tomorrow"
)

# label 列白名单：不参与 IC 评分
LABEL_NAMES = {
    "future_return_1d",
    "future_return_5d",
    "future_return_10d",
    "returns",
    "returns_5d",
    "returns_10d",
    "ret_1d",
    "ret_5d",
    "fwd_return_1d",
    "fwd_return_5d",
    "fwd_return_10d",
    "log_return_1d",
    "log_returns",
}

# 元数据列：直接 class=meta_data
META_NAMES = {
    "symbol",
    "name",
    "ann_date",
    "end_date",
    "report_type",
    "industry",
    "sw_industry",
    "concept",
    "date",
    "trade_date",
    "list_date",
    "delist_date",
    "stock_code",
    "ts_code",
}

# d5 子类先验分数
_DEF5_PRIOR = {
    "production_pool": 2,
    "dragon_tiger": 2,
    "money_flow": 2,
    "raw_today": 2,
    "raw_pv_lag": 2,
    "raw_amount_lag": 2,
    "raw_volume_lag": 2,
    "raw_close_lag": 2,
    "raw_open_lag": 2,
    "alpha101": 0,
    "qlib_alpha158": 0,
    "talib": 0,
    "emac": 0,
    "cr": 0,
    "classic_ta": 0,
    "valuation": 1,
    "fundamental": 1,
    "other": 1,
    "macro": 1,
}

# 风险分级阈值
LEVEL_CRITICAL = 70
LEVEL_HIGH = 40
LEVEL_MEDIUM = 20


# ─────────────────── 结果 dataclass ───────────────────


@dataclass
class LookaheadAuditResult:
    """单因子 lookahead 审计结果。与 PITAuditResult 同风格。"""

    factor_name: str
    factor_class: str  # label / meta_data / raw_price_volume / event_flow / derived_alpha / macro_factor
    subclass: str
    d1_score: int  # 0/1/2
    d2_score: int  # 0/1/2
    d4_score: int  # 0/1/2
    d5_score: int  # 0/1/2
    lookahead_score: float
    level: str  # critical / high / medium / low
    ic_correct_mean: float  # t vs t+1
    ic_wrong_mean: float  # t vs t
    sign_flip: bool
    n_dates_ic: float
    ic_ir: float
    coverage: float
    failure_reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "factor_class": self.factor_class,
            "subclass": self.subclass,
            "d1_score": self.d1_score,
            "d2_score": self.d2_score,
            "d4_score": self.d4_score,
            "d5_score": self.d5_score,
            "lookahead_score": self.lookahead_score,
            "level": self.level,
            "ic_correct_mean": self.ic_correct_mean,
            "ic_wrong_mean": self.ic_wrong_mean,
            "sign_flip": self.sign_flip,
            "n_dates_ic": self.n_dates_ic,
            "ic_ir": self.ic_ir,
            "coverage": self.coverage,
            "failure_reasons": self.failure_reasons,
            "details": self.details,
        }


# ─────────────────── 公开 API ───────────────────


def classify_factor(  # noqa: PLR0911
    name: str,
    registry_meta: dict | None = None,
) -> tuple[str, str]:
    """根据因子名字与 registry meta 归 class / subclass。"""
    # 1. label
    if name in LABEL_NAMES or name.startswith(("label_", "target_")):
        return "label", name.split("_", maxsplit=1)[0] if "_" in name else "label"
    # 2. meta_data
    if name in META_NAMES:
        return "meta_data", name
    # 3. event_flow
    if name.startswith(("dt_", "block_deal_", "dragon_tiger_")):
        return "event_flow", "dragon_tiger" if name.startswith("dt_") else "block_deal"
    if name.startswith("raw_money_flow_"):
        return "event_flow", "money_flow"
    # 4. raw_price_volume (lag + today)
    if re.match(r"^raw_[a-z_]+_lag\d+$", name):
        base = re.match(r"^raw_(.*?)_lag\d+$", name)
        return "raw_price_volume", f"raw_{base.group(1)}_lag" if base else "raw_pv_lag"
    if name in _RAW_TODAY_NAMES:
        return "raw_price_volume", "raw_today"
    # 5. derived_alpha (按 prefix 分)
    cls_sub, matched = _classify_derived_alpha_by_prefix(name)
    if matched:
        return cls_sub
    # 6. macro_factor
    if (
        name.startswith(
            ("gold_", "oil_", "fx_", "agriculture_", "cpi_", "pmi_", "gdp_")
        )
        or name in _MACRO_NAMES
    ):
        return "macro_factor", "macro"
    # 7. registry_meta 兜底
    cat = (registry_meta or {}).get("category", "")
    if cat == "defense_event":
        return "event_flow", "defense_event"
    if cat == "alpha101":
        return "derived_alpha", "alpha101"
    if cat in {"valuation", "fundamental"}:
        return "derived_alpha", cat
    return "derived_alpha", "other"


_RAW_TODAY_NAMES = frozenset(
    {
        "close",
        "open",
        "high",
        "low",
        "amount",
        "volume",
        "vwap",
        "pe",
        "pb",
        "ps",
        "pcf",
        "market_cap",
        "circulating_cap",
        "capitalization",
        "total_share",
    }
)

_MACRO_NAMES = frozenset(
    {
        "gold_vol",
        "gold_ts_momentum",
        "fx_vol",
        "oil_vol",
        "agriculture_forestry_fishery",
        "cpi_yoy",
        "pmi",
    }
)

_DERIVED_PREFIX_MAP: tuple[tuple[str, str, str], ...] = (
    ("alpha101_", "derived_alpha", "alpha101"),
    ("qlib_alpha158_", "derived_alpha", "qlib_alpha158"),
    ("talib_", "derived_alpha", "talib"),
    ("prod_", "derived_alpha", "production_pool"),
    ("emac_", "derived_alpha", "emac"),
    ("cr_", "derived_alpha", "cr"),
)


def _classify_derived_alpha_by_prefix(name: str) -> tuple[tuple[str, str], bool]:
    """按 prefix 归 derived_alpha 的 subclass；matched=False 表示未命中."""
    for prefix, cls, sub in _DERIVED_PREFIX_MAP:
        if name.startswith(prefix):
            return (cls, sub), True
    # mac10/mac20/mac26/mac60/mac120 → emac
    if name in {"mac60", "mac120", "mac20", "mac26"}:
        return ("derived_alpha", "emac"), True
    if name in {"cr10", "cr20", "cr60"}:
        return ("derived_alpha", "cr"), True
    if name in {"rsi", "mfi14", "mfi", "obv_slope"} or name.startswith("rsi"):
        return ("derived_alpha", "classic_ta"), True
    return ("derived_alpha", "other"), False


def run_lookahead_audit(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    *,
    factor_name: str = "factor",
    expr_str: str | None = None,
    registry_meta: dict | None = None,
    n_dates_ic: float | None = None,
    ic_ir: float | None = None,
    coverage: float | None = None,
    factor_class: str | None = None,
    subclass: str | None = None,
    ic_method: str = "spearman",
) -> LookaheadAuditResult:
    """对单个因子跑 lookahead 审计。

    Args:
        factor_panel: date × symbol DataFrame
        close_panel:   date × symbol DataFrame, 用来算 rets_t / rets_t+1
        factor_name:   因子名（用于 classify_factor 取 class / subclass）
        expr_str:      表达式字符串（如果有），用于 d1
        registry_meta: FactorRegistry.get_meta(name) 的返回值
        n_dates_ic:    full_eval 算出的有效截面数（如果 None 则用面板内非全 NaN 行数）
        ic_ir:         full_eval 算出的 IR，None 则从面板自己算（保守，不算 d4=2）
        coverage:      factor 面板覆盖率（用于报告）
        factor_class:  强制 class，None 则 classify_factor 推断
        subclass:      强制 subclass，None 则 classify_factor 推断
        ic_method:     "spearman" (默认) 或 "pearson"

    Returns:
        LookaheadAuditResult

    Note:
        d3 (lag 家族方向性) 需要批量上下文，单因子 API 不跑，score 中性，由批量
        runner 在后处理中填充。
    """
    cls = factor_class or classify_factor(factor_name, registry_meta)[0]
    sub = subclass or classify_factor(factor_name, registry_meta)[1]

    # 默认 n_dates_ic / coverage 用面板估算
    if n_dates_ic is None:
        n_dates_ic = float((factor_panel.notna().any(axis=1)).sum())
    if coverage is None and factor_panel.size > 0:
        coverage = float(factor_panel.notna().sum().sum() / factor_panel.size)

    # label / meta_data：跳过 IC 检测
    if cls in ("label", "meta_data"):
        d1, d1_reason = _detector_1(factor_name, expr_str)
        return LookaheadAuditResult(
            factor_name=factor_name,
            factor_class=cls,
            subclass=sub,
            d1_score=d1,
            d2_score=0,
            d4_score=0,
            d5_score=0,
            lookahead_score=d1 * W_D1,
            level=_level(d1 * W_D1),
            ic_correct_mean=float("nan"),
            ic_wrong_mean=float("nan"),
            sign_flip=False,
            n_dates_ic=float(n_dates_ic),
            ic_ir=float("nan") if ic_ir is None else float(ic_ir),
            coverage=0.0 if coverage is None else float(coverage),
            failure_reasons=[d1_reason] if d1_reason else [],
            details={"expr_str": expr_str or ""},
        )

    # 准备 close 衍生的 rets
    rets_t1 = close_panel.shift(-1) / close_panel - 1
    rets_t0 = close_panel.pct_change()

    # Detector 1
    d1, d1_reason = _detector_1(factor_name, expr_str)

    # Detector 2
    d2, ic_c, ic_w, sign_flip = _detector_2(
        factor_panel, rets_t1, rets_t0, n_dates_ic, ic_method
    )

    # Detector 4
    d4 = _detector_4(ic_ir, n_dates_ic) if ic_ir is not None else 0

    # Detector 5 (单因子级用子类先验+该因子自身 IR；缺 IR 时置 0)
    d5 = _detector_5(sub, ic_ir, family_median_ir=1.0) if ic_ir is not None else 0

    total = d1 * W_D1 + d2 * W_D2 + d4 * W_D4 + d5 * W_D5
    level = _level(total)

    failures: list[str] = []
    if d1 == 2:
        failures.append(d1_reason or "expression contains lookahead pattern")
    if d2 == 2:
        failures.append(f"t-vs-t IC ({ic_w:.4f}) dominates t-vs-t+1 IC ({ic_c:.4f})")
    if d2 == 1 and sign_flip:
        failures.append(f"IC sign flip: t+1={ic_c:.4f} vs t={ic_w:.4f}")
    if d4 == 2 and ic_ir is not None and n_dates_ic is not None:
        failures.append(
            f"abnormal |IR|={abs(ic_ir):.2f} with n_dates={int(n_dates_ic)}"
        )

    return LookaheadAuditResult(
        factor_name=factor_name,
        factor_class=cls,
        subclass=sub,
        d1_score=d1,
        d2_score=d2,
        d4_score=d4,
        d5_score=d5,
        lookahead_score=float(total),
        level=level,
        ic_correct_mean=_safe_float(ic_c),
        ic_wrong_mean=_safe_float(ic_w),
        sign_flip=bool(sign_flip),
        n_dates_ic=float(n_dates_ic) if n_dates_ic is not None else float("nan"),
        ic_ir=float(ic_ir) if ic_ir is not None else float("nan"),
        coverage=float(coverage) if coverage is not None else 0.0,
        failure_reasons=failures,
        details={"expr_str": expr_str or ""},
    )


# ─────────────────── 内部 detector ───────────────────


def _detector_1(name: str, expr_str: str | None) -> tuple[int, str]:
    """返回 (0/1/2, reason)."""
    if expr_str and _RE_LOOKAHEAD.search(expr_str):
        return 2, f"expr contains lookahead pattern: {expr_str[:80]}"
    if re.match(r"^(future_|next_|forward_|lead_|fwd_)", name):
        return 1, f"factor name starts with future prefix: {name}"
    return 0, ""


def _detector_2(
    factor_panel: pd.DataFrame,
    rets_t1: pd.DataFrame,
    rets_t0: pd.DataFrame,
    n_dates_ic: float,
    ic_method: str = "spearman",
    min_obs: int = 5,
) -> tuple[int, float, float, bool]:
    """返回 (d2_score 0/1/2, ic_correct_mean, ic_wrong_mean, sign_flip)."""
    if n_dates_ic < MIN_DATES_IC_RELIABLE:
        return 2, float("nan"), float("nan"), False

    common_d = factor_panel.index.intersection(rets_t1.index)
    common_s = factor_panel.columns.intersection(rets_t1.columns)
    if len(common_d) < min_obs or len(common_s) < 10:
        return 2, float("nan"), float("nan"), False

    f_a = factor_panel.loc[common_d, common_s]
    r_a1 = rets_t1.loc[common_d, common_s]
    r_a0 = rets_t0.loc[common_d, common_s]

    ic_c = _series_ic(f_a, r_a1, ic_method)
    ic_w = _series_ic(f_a, r_a0, ic_method)

    if np.isnan(ic_c) or np.isnan(ic_w):
        return 2, ic_c, ic_w, False

    sign_flip = (ic_c > 0) != (ic_w > 0)
    abs_c, abs_w = abs(ic_c), abs(ic_w)

    if abs_w > abs_c * 1.5 and not sign_flip:
        return 2, ic_c, ic_w, sign_flip
    if sign_flip or abs_w > abs_c:
        return 1, ic_c, ic_w, sign_flip
    return 0, ic_c, ic_w, sign_flip


def _detector_4(ic_ir: float | None, n_dates_ic: float | None) -> int:
    if ic_ir is None or n_dates_ic is None or pd.isna(ic_ir) or pd.isna(n_dates_ic):
        return 0
    abs_ir = abs(float(ic_ir))
    if abs_ir >= 5 and n_dates_ic >= MIN_DATES_IC_RELIABLE * 2:  # 60
        return 2
    if abs_ir >= 5 and n_dates_ic < MIN_DATES_IC_RELIABLE:
        return 2  # 薄样本灌水
    if 3 <= abs_ir < 5 and n_dates_ic >= MIN_DATES_IC_RELIABLE * 2:
        return 1
    if abs_ir >= 3 and n_dates_ic < MIN_DATES_IC_RELIABLE:
        return 2  # 薄样本灌水也算可疑
    return 0


def _detector_5(subclass: str, ic_ir: float | None, family_median_ir: float) -> int:
    if ic_ir is None or pd.isna(ic_ir):
        return 0
    prior = _DEF5_PRIOR.get(subclass, 1)
    median = max(family_median_ir, 0.5)
    if prior >= 2 and abs(ic_ir) > median * 2:
        return 2
    if prior >= 2 and abs(ic_ir) > median:
        return 1
    if prior == 1 and abs(ic_ir) > median * 2:
        return 1
    return 0


# ─────────────────── helpers ───────────────────


def _level(score: float) -> str:
    if score >= LEVEL_CRITICAL:
        return "critical"
    if score >= LEVEL_HIGH:
        return "high"
    if score >= LEVEL_MEDIUM:
        return "medium"
    return "low"


def _safe_float(x: float) -> float:
    if isinstance(x, float) and np.isnan(x):
        return float("nan")
    return float(x)


def _series_ic(
    factor: pd.DataFrame,
    rets: pd.DataFrame,
    method: str = "spearman",
) -> float:
    """逐截面算 IC，返回均值。就地用 scipy/pandas (避免 FactorEval 循环依赖)."""
    corr_func = pearsonr if method == "pearson" else spearmanr
    ic_series = _cross_sectional_corr(factor, rets, corr_func)
    if ic_series.empty:
        return float("nan")
    return float(np.nanmean(ic_series))


def _cross_sectional_corr(
    factor: pd.DataFrame,
    rets: pd.DataFrame,
    corr_func,
) -> pd.Series:
    """逐行算截面 IC。"""
    common = factor.index.intersection(rets.index)
    out_vals: list[float] = []
    out_idx: list = []
    for d in common:
        f_arr = factor.loc[d].values
        r_arr = rets.loc[d].values
        mask = ~(np.isnan(f_arr) | np.isnan(r_arr))
        if mask.sum() < 5:
            continue
        try:
            c, _ = corr_func(f_arr[mask], r_arr[mask])
            out_vals.append(float(c) if np.isfinite(c) else float("nan"))
            out_idx.append(d)
        except Exception:
            out_vals.append(float("nan"))
            out_idx.append(d)
    return pd.Series(out_vals, index=out_idx)
