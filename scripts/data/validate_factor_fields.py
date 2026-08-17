"""因子数据全面扫描检查

校验目标:
  1. 字段命名合规性 - raw_* 列名是否与 abstract_data_source.py 统一规范一致
  2. 归一化状态 - 区分 raw / 归一化 / 未归一化列
  3. 跨日期一致性 - 同一 pipeline era 内，列集合是否一致
  4. 数据类型合规 - date=str, symbol=str, factor_cols=float64
  5. 文件完整性 - 能否正常读取、是否有空文件、残留文件

用法:
  python scripts/data/validate_factor_fields.py [--report output/report.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

# ── 项目根目录 ──
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACTOR_CACHE_DIR = PROJECT_ROOT / "data_cache" / "factors"


# ═══════════════════════════════════════════════════════════════
# 预期 Schema — 从 abstract_data_source.py + schemas 提取
# ═══════════════════════════════════════════════════════════════

# raw_{source}_{field} 中 field 的预期值
# 来源: analysis_v2/schemas/__init__.py → build_flatten_config()
EXPECTED_RAW_FIELDS: dict[str, list[str]] = {
    "daily": [
        "close",
        "pre_close",
        "change",
        "change_pct",
        "open",
        "high",
        "low",
        "volume",
        "amount",
    ],
    "valuation": [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "market_cap",
        "circulating_market_cap",
        "dv_ratio",
        "dv_ttm",
        "turnover_ratio",
    ],
    "money_flow": [
        "net_inflow",
        "super_large_net_inflow",
        "large_net_inflow",
    ],
    "finance_indicators": [
        "roe",
        "roa",
        "gross_profit_margin",
        "net_profit_margin",
        "debt_to_asset",
        "current_ratio",
        "quick_ratio",
        "eps",
        "eps_weighted",
        "eps_adjusted",
        "eps_deducted",
        "eps_kc",
        "eps_diluted",
        "eps_yoy",
        "bps",
        "revenue",
        "net_profit",
        "operating_revenue_yoy",
        "net_profit_yoy",
        "net_profit_cut",
        "net_profit_cut_yoy",
        "operating_profit_yoy",
        "ebit",
        "ebitda",
    ],
    "shareholder": [
        "num_shareholders",
        "num_shareholders_change",
        "num_shareholders_change_pct",
    ],
    "analyst_forecast": [
        "eps_mean",
        "num_analysts",
    ],
    "restricted_release": [
        "release_shares",
        "release_ratio",
        "release_market_value",
    ],
    "performance_forecast": [
        "net_profit_lower",
        "net_profit_upper",
        "change_ratio_lower",
        "change_ratio_upper",
    ],
    "audit_opinion": [
        "opinion_type",
    ],
    "industry": [
        "industry",
        "industry_code",
    ],
    "north_holdings": [
        "hold_shares",
        "hold_ratio",
        "hold_amount",
    ],
    "financial_income": [
        "operating_revenue",
        "total_revenue",
        "operating_profit",
        "net_profit",
        "total_profit",
        "income_tax_expense",
        "net_profit_parent",
        "adjusted_net_profit",
        "operating_cost",
        "sale_expense",
        "admin_expense",
        "financial_expense",
        "eps",
        "diluted_eps",
        "interest_expense",
        "interest_income",
        "non_operating_income",
        "non_operating_expense",
        "fair_value_change_income",
        "invest_income",
        "asset_impairment_loss",
    ],
    "financial_balance": [
        "total_assets",
        "current_assets",
        "cash_equivalents",
        "notes_receivable",
        "accounts_receivable",
        "inventory",
        "fixed_assets",
        "total_liabilities",
        "current_liabilities",
        "short_term_loan",
        "equity_parent",
        "total_shares",
        "capital_reserve",
        "surplus_reserve",
        "undistributed_profit",
        "long_term_debt",
        "bonds_payable",
    ],
    "financial_cashflow": [
        "operating_cf",
        "investing_cf",
        "financing_cf",
        "net_increase_cash",
        "goods_service_cash",
        "employee_cash",
        "tax_cash",
        "free_cash_flow",
        "capex",
        "depreciation_amortization",
    ],
}

# raw 列前缀到 source 的映射（多词 source 如 money_flow → raw_money_flow）
RAW_SOURCE_PREFIXES: dict[str, str] = {
    "raw_daily_": "daily",
    "raw_valuation_": "valuation",
    "raw_money_flow_": "money_flow",
    "raw_finance_indicators_": "finance_indicators",
    "raw_shareholder_": "shareholder",
    "raw_analyst_forecast_": "analyst_forecast",
    "raw_restricted_release_": "restricted_release",
    "raw_performance_forecast_": "performance_forecast",
    "raw_audit_opinion_": "audit_opinion",
    "raw_industry_": "industry",
    "raw_north_holdings_": "north_holdings",
    "raw_financial_": "financial",  # financial_{table}_{field}
}


# pipeline era 定义（基于文件名集合）
def classify_era(files: list[str]) -> str:
    """根据目录中 parquet 文件名判断 pipeline era"""
    fnames = {f for f in files if f.endswith(".parquet")}
    if "factors_raw.parquet" in fnames:
        return "new_split"  # 2026 新版三分格式
    if "macro_factors.parquet" in fnames and not any(
        f.startswith("factors_") for f in fnames if f != "factors.parquet"
    ):
        # 只有 factors.parquet + macro_factors.parquet → 可能是 mid/old
        return "mid"
    if "macro_factors.parquet" in fnames:
        return "multi_file"  # 多文件分组格式
    return "legacy"  # 只有 factors.parquet


# ═══════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════


@dataclass
class ColumnCheck:
    name: str
    dtype: str
    is_raw: bool = False
    is_normalized: bool | None = None  # None = uncertain, True/False
    normalization_note: str = ""
    mean: float | None = None
    std: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    nan_ratio: float = 0.0


@dataclass
class FileCheckResult:
    filepath: str
    date: str
    year: str
    filetype: str
    era: str
    readable: bool = True
    n_rows: int = 0
    n_cols: int = 0
    required_cols_ok: bool = True
    required_cols_issues: list[str] = field(default_factory=list)
    dtype_issues: list[str] = field(default_factory=list)
    raw_field_issues: list[str] = field(default_factory=list)
    normalization_issues: list[str] = field(default_factory=list)
    other_issues: list[str] = field(default_factory=list)
    columns: list[ColumnCheck] = field(default_factory=list)
    error_msg: str = ""


@dataclass
class CrossDateCheck:
    year: str
    era: str
    filetype: str
    n_dates: int = 0
    stable: bool = True
    added_cols: set[str] = field(default_factory=set)
    removed_cols: set[str] = field(default_factory=set)
    common_cols: list[str] = field(default_factory=list)
    issue_dates: list[str] = field(default_factory=list)


@dataclass
class Report:
    summary: dict = field(default_factory=dict)
    file_results: list[FileCheckResult] = field(default_factory=list)
    cross_date_results: list[CrossDateCheck] = field(default_factory=list)
    era_summary: dict = field(default_factory=dict)
    normalization_summary: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════
# 文件发现
# ═══════════════════════════════════════════════════════════════


def discover_files(base_dir: Path) -> list[dict]:
    """遍历 data_cache/factors/，返回所有 parquet 文件元信息"""
    files = []
    if not base_dir.exists():
        print(f"FATAL: {base_dir} 不存在", file=sys.stderr)
        return files

    for root, _dirs, entries in os.walk(base_dir):
        rel = os.path.relpath(root, base_dir)
        if rel == ".":
            continue
        parts = rel.split(os.sep)
        if len(parts) < 2:
            continue
        year, date_str = parts[0], parts[1]
        for entry in entries:
            if not entry.endswith(".parquet"):
                continue
            files.append(
                {
                    "filepath": os.path.join(root, entry),
                    "year": year,
                    "date": date_str,
                    "filename": entry,
                    "filetype": entry.replace(".parquet", ""),
                }
            )
    return files


# ═══════════════════════════════════════════════════════════════
# 单文件校验
# ═══════════════════════════════════════════════════════════════


def parse_raw_field_name(col: str) -> tuple[str | None, str | None]:
    """解析 raw_ 列名 → (source, field)

    例: raw_daily_close_lag0 → ("daily", "close")
        raw_money_flow_net_inflow_lag0 → ("money_flow", "net_inflow")
        raw_financial_income_net_profit → ("financial", "income_net_profit")
        raw_shareholder_num_shareholders → ("shareholder", "num_shareholders")
    """
    for prefix, source in RAW_SOURCE_PREFIXES.items():
        if col.startswith(prefix):
            rest = col[len(prefix) :]
            if source == "financial":
                # raw_financial_{table}_{field}
                parts = rest.split("_", 1)
                if len(parts) >= 2:
                    return source, f"{parts[0]}_{parts[1]}"
                return source, rest
            # raw_{source}_{field}(_lag{N})?
            # 去掉可能的 _lag 后缀
            field = rest.split("_lag")[0] if "_lag" in rest else rest
            return source, field
    return None, None


def check_file(filepath: str, era: str) -> FileCheckResult:
    """校验单个 parquet 文件"""
    fp = filepath
    date_str = fp.split(os.sep)[-2]
    year = fp.split(os.sep)[-3]
    fname = os.path.basename(fp)
    ftype = fname.replace(".parquet", "")

    result = FileCheckResult(
        filepath=fp,
        date=date_str,
        year=year,
        filetype=ftype,
        era=era,
    )

    try:
        df = pd.read_parquet(fp)
    except Exception as e:
        result.readable = False
        result.error_msg = str(e)
        return result

    result.n_rows = len(df)
    result.n_cols = len(df.columns)

    # ── 必需列检查 ──
    for req_col in ("date", "symbol"):
        if req_col not in df.columns:
            result.required_cols_issues.append(f"MISSING_REQUIRED_COL: {req_col}")
            result.required_cols_ok = False

    # ── 数据类型检查 + 逐列分析 ──
    for col in df.columns:
        col_dtype = str(df[col].dtype)
        cc = ColumnCheck(name=col, dtype=col_dtype)

        if col in ("date", "symbol"):
            # date/symbol 必须是字符串
            if "object" not in col_dtype and "str" not in col_dtype:
                result.dtype_issues.append(
                    f"WRONG_DTYPE: {col} is {col_dtype}, expected str/object"
                )
                cc.normalization_note = f"WRONG_DTYPE: {col_dtype}"
            continue

        # factor 列必须是 float64
        if "float" not in col_dtype and "int" not in col_dtype:
            result.dtype_issues.append(
                f"WRONG_DTYPE: {col} is {col_dtype}, expected float64"
            )
            cc.normalization_note = f"WRONG_DTYPE: {col_dtype}"

        # 检查 raw_ 列
        is_raw = col.startswith("raw_")
        cc.is_raw = is_raw

        if is_raw:
            source, field = parse_raw_field_name(col)
            if source and field:
                if source in EXPECTED_RAW_FIELDS:
                    expected = EXPECTED_RAW_FIELDS[source]
                    if field not in expected and "_" in field:
                        # 对于 financial，field 是 {table}_{field}
                        # 检查 field 是否以任何预期 field 结尾
                        if not any(
                            field.endswith(f) or field.startswith(f) for f in expected
                        ):
                            if source == "financial":
                                check_field = (
                                    field.split("_", 1)[1] if "_" in field else field
                                )
                                if check_field not in expected:
                                    result.raw_field_issues.append(
                                        f"UNEXPECTED_RAW_FIELD: {col} (source={source}, "
                                        f"field={field}, expected one of {expected})"
                                    )
                            else:
                                result.raw_field_issues.append(
                                    f"UNEXPECTED_RAW_FIELD: {col} (source={source}, "
                                    f"field={field}, not in expected)"
                                )
                    elif field not in expected:
                        result.raw_field_issues.append(
                            f"UNEXPECTED_RAW_FIELD: {col} (source={source}, "
                            f"field={field}, not in {expected})"
                        )
                # 未知 source 的 raw 列 — 可能是新加入的
            else:
                # 解析失败的 raw 列名
                result.raw_field_issues.append(f"UNPARSABLE_RAW_COL: {col}")

        # ── 归一化检测 ──
        if len(df) > 5 and col not in ("date", "symbol"):
            s = df[col].dropna()
            if len(s) > 5:
                mean, std = float(s.mean()), float(s.std())
                min_v, max_v = float(s.min()), float(s.max())
                cc.mean = mean
                cc.std = std
                cc.min_val = min_v
                cc.max_val = max_v
                cc.nan_ratio = float(df[col].isna().mean())

                if is_raw:
                    # raw 列不要求归一化
                    cc.is_normalized = False
                    cc.normalization_note = "RAW_DATA"
                elif std == 0:
                    # 常数列
                    cc.is_normalized = None
                    cc.normalization_note = f"CONSTANT: all={mean:.4f}"
                elif (
                    all(v in (0, 1) for v in (min_v, max_v))
                    and max_v == 1
                    and min_v == 0
                ):
                    # 哑变量 (0/1)
                    cc.is_normalized = False
                    cc.normalization_note = "DUMMY(0/1)"
                elif -0.5 < mean < 0.5 and 0.5 < std < 3.0:
                    # 很可能是 z-score 归一化
                    cc.is_normalized = True
                    cc.normalization_note = (
                        f"ZSCORE_LIKE: mean={mean:.4f}, std={std:.4f}"
                    )
                elif 0 < min_v and max_v <= 1:
                    # 可能是 rank 归一化 (0, 1]
                    cc.is_normalized = True
                    cc.normalization_note = (
                        f"RANK_LIKE: range=({min_v:.4f}, {max_v:.4f}]"
                    )
                elif abs(mean) > 100 and std > 10:
                    # 量级很大的值，肯定未归一化
                    cc.is_normalized = False
                    cc.normalization_note = (
                        f"RAW_MAGNITUDE: mean={mean:.2f}, std={std:.2f}"
                    )
                elif abs(mean) > 1 and std > 1:
                    # 量级不像是 z-score，可能是 raw ratio 或 price
                    cc.is_normalized = False
                    cc.normalization_note = (
                        f"NOT_NORMALIZED: mean={mean:.4f}, std={std:.4f}"
                    )
                else:
                    # 不确定
                    cc.is_normalized = None
                    cc.normalization_note = f"UNCERTAIN: mean={mean:.4f}, std={std:.4f}"

                if not cc.is_raw and cc.is_normalized is False:
                    result.normalization_issues.append(
                        f"NOT_NORMALIZED: {col} (mean={mean:.4f}, std={std:.4f})"
                    )

        result.columns.append(cc)

    # ── 空数据检查 ──
    if len(df) == 0:
        result.other_issues.append("EMPTY_FILE: 0 rows")

    return result


# ═══════════════════════════════════════════════════════════════
# 跨日期一致性检查
# ═══════════════════════════════════════════════════════════════


def check_cross_date_consistency(
    files_by_key: dict,
    all_results: list[FileCheckResult],
) -> list[CrossDateCheck]:
    """检查同一 year × era × filetype 的列集合是否稳定"""
    # 按 (year, era, filetype) 分组
    groups: dict[tuple[str, str, str], list[FileCheckResult]] = defaultdict(list)
    for r in all_results:
        groups[(r.year, r.era, r.filetype)].append(r)

    results = []
    for (year, era, ftype), rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        # 找列集合完全一致的日期
        col_sets = [(r.date, {c.name for c in r.columns}) for r in rs]
        _ref_date, ref_set = col_sets[0]
        added: set[str] = set()
        removed: set[str] = set()
        issue_dates: list[str] = []
        for date, cols in col_sets[1:]:
            if cols != ref_set:
                issue_dates.append(date)
                added |= cols - ref_set
                removed |= ref_set - cols

        result = CrossDateCheck(
            year=year,
            era=era,
            filetype=ftype,
            n_dates=len(rs),
            stable=len(issue_dates) == 0,
            added_cols=added,
            removed_cols=removed,
            common_cols=sorted(ref_set),
            issue_dates=issue_dates,
        )
        results.append(result)

    return results


# ═══════════════════════════════════════════════════════════════
# 报告生成
# ═══════════════════════════════════════════════════════════════


def normalize_val(v):
    """Make value JSON-serializable"""
    if isinstance(v, set):
        return sorted(v)
    if isinstance(v, Path):
        return str(v)
    return v


def generate_report(
    file_results: list[FileCheckResult],
    cross_date_results: list[CrossDateCheck],
) -> Report:
    """汇总所有检查结果"""
    report = Report(file_results=file_results, cross_date_results=cross_date_results)

    # 汇总统计
    total = len(file_results)
    readable = sum(1 for r in file_results if r.readable)
    unreadable = total - readable
    has_issues = sum(
        1
        for r in file_results
        if not r.readable
        or not r.required_cols_ok
        or r.dtype_issues
        or r.raw_field_issues
        or r.normalization_issues
        or r.other_issues
    )
    total_issues = sum(
        len(r.required_cols_issues)
        + len(r.dtype_issues)
        + len(r.raw_field_issues)
        + len(r.normalization_issues)
        + len(r.other_issues)
        for r in file_results
    )

    # 按问题类型分组统计
    issue_counts: dict[str, int] = defaultdict(int)
    for r in file_results:
        for issue in r.required_cols_issues:
            issue_counts[issue.split(":")[0]] += 1
        for issue in r.dtype_issues:
            issue_counts[issue.split(":")[0]] += 1
        for issue in r.raw_field_issues:
            issue_counts[issue.split(":")[0]] += 1
        for issue in r.normalization_issues:
            issue_counts[issue.split(":")[0]] += 1
        for issue in r.other_issues:
            issue_counts[issue.split(":")[0]] += 1

    # 归一化汇总
    norm_counts: dict[str, int] = defaultdict(int)
    for r in file_results:
        for cc in r.columns:
            if cc.name in ("date", "symbol"):
                continue
            if not cc.is_raw:
                if cc.is_normalized is True:
                    norm_counts["normalized_ok"] += 1
                elif cc.is_normalized is False:
                    norm_counts["not_normalized"] += 1
                else:
                    norm_counts["uncertain"] += 1
        raw_count = sum(1 for cc in r.columns if cc.is_raw)
        if raw_count:
            norm_counts["raw_cols"] += raw_count

    # era 汇总
    era_counts: dict[str, dict] = defaultdict(
        lambda: {"files": 0, "dates": set(), "years": set()}
    )
    for r in file_results:
        era_counts[r.era]["files"] += 1
        era_counts[r.era]["dates"].add(r.date)
        era_counts[r.era]["years"].add(r.year)
    era_summary = {}
    for era, v in era_counts.items():
        era_summary[era] = {
            "files": v["files"],
            "dates": len(v["dates"]),
            "years": sorted(v["years"]),
        }

    report.summary = {
        "total_files": total,
        "readable": readable,
        "unreadable": unreadable,
        "files_with_issues": has_issues,
        "total_issues": total_issues,
        "issue_counts": dict(issue_counts),
        "norm_counts": dict(norm_counts),
        "era_summary": era_summary,
        "cross_date_groups": len(cross_date_results),
        "cross_date_unstable": sum(1 for r in cross_date_results if not r.stable),
    }
    report.era_summary = era_summary
    report.normalization_summary = dict(norm_counts)

    return report


def print_terminal_report(report: Report):
    """终端输出检查报告"""
    s = report.summary
    print("=" * 70)
    print("  因子数据全面扫描检查报告")
    print("=" * 70)

    print("\n📊 概览")
    print(f"  总文件数:         {s['total_files']}")
    print(f"  可读文件:         {s['readable']}")
    print(f"  不可读文件:       {s['unreadable']}")
    print(f"  有问题的文件:     {s['files_with_issues']}")
    print(f"  问题总数:         {s['total_issues']}")
    print(f"  跨日期检查组:     {s['cross_date_groups']}")
    print(f"  列不稳定的分组:   {s['cross_date_unstable']}")

    print("\n🔄 Pipeline Era 分布")
    for era, info in sorted(s["era_summary"].items()):
        print(
            f"  {era:15s}: {info['files']:4d} 文件, {info['dates']:3d} 日期, years={info['years']}"
        )

    print("\n⚠️  问题类型统计")
    for issue_type, count in sorted(s["issue_counts"].items()):
        print(f"  {issue_type:35s}: {count:4d}")

    print("\n📐 归一化统计 (非 raw 列)")
    nc = s["norm_counts"]
    print(f"  raw 列:           {nc.get('raw_cols', 0):6d}")
    print(f"  已归一化:         {nc.get('normalized_ok', 0):6d}")
    print(f"  未归一化:         {nc.get('not_normalized', 0):6d}")
    print(f"  不确定:           {nc.get('uncertain', 0):6d}")

    # ── 不可读文件 ──
    bad_files = [r for r in report.file_results if not r.readable]
    if bad_files:
        print(f"\n❌ 不可读文件 ({len(bad_files)})")
        for r in bad_files:
            print(f"  {r.filepath}")
            print(f"    错误: {r.error_msg}")

    # ── 必需列缺失 ──
    missing_cols = [r for r in report.file_results if not r.required_cols_ok]
    if missing_cols:
        print(f"\n❌ 缺失必需列 ({len(missing_cols)})")
        for r in missing_cols:
            for issue in r.required_cols_issues:
                print(f"  {r.filepath}: {issue}")

    # ── 数据类型问题 ──
    dtype_issues = [r for r in report.file_results if r.dtype_issues]
    if dtype_issues:
        print(f"\n❌ 数据类型问题 ({len(dtype_issues)} 文件)")
        for r in dtype_issues[:10]:
            for issue in r.dtype_issues[:3]:
                print(f"  {r.filepath}: {issue}")
        if len(dtype_issues) > 10:
            print(f"  ... 还有 {len(dtype_issues) - 10} 个文件")

    # ── 原始字段命名问题 ──
    raw_issues = [r for r in report.file_results if r.raw_field_issues]
    if raw_issues:
        print(f"\n❌ Raw 字段命名问题 ({len(raw_issues)} 文件)")
        # 合并去重展示
        seen_issues: dict[str, list[str]] = defaultdict(list)
        for r in raw_issues:
            for issue in r.raw_field_issues:
                seen_issues[issue].append(f"{r.year}/{r.date}/{r.filetype}")
        for issue, locs in sorted(seen_issues.items()):
            print(f"  {issue}")
            print(f"    出现: {len(locs)} 次 (例: {locs[0]})")

    # ── 归一化问题 ──
    norm_issues = [r for r in report.file_results if r.normalization_issues]
    if norm_issues:
        print(f"\n❌ 归一化问题 ({len(norm_issues)} 文件)")
        for r in norm_issues[:10]:
            for issue in r.normalization_issues[:5]:
                print(f"  {r.filepath}: {issue}")
        if len(norm_issues) > 10:
            print(f"  ... 还有 {len(norm_issues) - 10} 个文件")

    # ── 其他问题 ──
    other_issues = [r for r in report.file_results if r.other_issues]
    if other_issues:
        print(f"\n❌ 其他问题 ({len(other_issues)} 文件)")
        for r in other_issues:
            for issue in r.other_issues:
                print(f"  {r.filepath}: {issue}")

    # ── 跨日期不一致 ──
    unstable = [r for r in report.cross_date_results if not r.stable]
    if unstable:
        print(f"\n❌ 跨日期列不一致 ({len(unstable)} 分组)")
        for r in unstable:
            print(f"  {r.year}/{r.era}/{r.filetype}: {r.n_dates} 日期")
            print(f"    列不稳定的日期数: {len(r.issue_dates)}")
            if r.added_cols:
                print(
                    f"    新增列 ({(len(r.added_cols))}): {sorted(r.added_cols)[:10]}"
                )
            if r.removed_cols:
                print(
                    f"    消失列 ({(len(r.removed_cols))}): {sorted(r.removed_cols)[:10]}"
                )

    print("\n" + "=" * 70)


def save_json_report(report: Report, output_path: str):
    """保存 JSON 格式详细报告"""
    data = {
        "summary": {k: normalize_val(v) for k, v in report.summary.items()},
        "file_results": [],
        "cross_date_results": [],
    }

    # 只保存有问题的文件详情（完整数据太大）
    for r in report.file_results:
        entry = asdict(r)
        entry["filepath"] = str(entry["filepath"])
        # 只保留有问题的文件
        if (
            not r.readable
            or not r.required_cols_ok
            or r.dtype_issues
            or r.raw_field_issues
            or r.normalization_issues
            or r.other_issues
        ):
            # 清理 columns 只保留异常列
            bad_cols = []
            for cc in r.columns:
                cc_d = asdict(cc)
                if (
                    not cc.is_raw and cc.is_normalized is False
                ) or cc.normalization_note:
                    bad_cols.append(cc_d)
            entry["columns"] = bad_cols
            data["file_results"].append(entry)

    for r in report.cross_date_results:
        entry = asdict(r)
        entry["added_cols"] = sorted(entry["added_cols"])
        entry["removed_cols"] = sorted(entry["removed_cols"])
        entry["common_cols"] = list(entry["common_cols"])
        data["cross_date_results"].append(entry)

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\n📄 详细报告已保存: {output_path}")


# ═══════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="因子数据全面扫描检查")
    parser.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "output" / "factor_validation_report.json"),
        help="JSON 报告输出路径",
    )
    parser.add_argument(
        "--skip-cross-date",
        action="store_true",
        help="跳过跨日期一致性检查（文件多时较慢）",
    )
    args = parser.parse_args()

    report_path = args.report
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    t0 = time.time()

    # 1. 发现文件
    print("🔍 发现文件...")
    files = discover_files(FACTOR_CACHE_DIR)
    print(f"  发现 {len(files)} 个 parquet 文件")

    if not files:
        print("没有找到任何 parquet 文件")
        return

    # 2. 分类 era
    by_dir: dict[str, list[str]] = defaultdict(list)
    for f in files:
        dir_key = f"{f['year']}/{f['date']}"
        by_dir[dir_key].append(f["filename"])

    # 3. 逐一校验
    print("🔄 校验文件中...")
    file_results: list[FileCheckResult] = []
    n = len(files)
    for i, fmeta in enumerate(files):
        dir_key = f"{fmeta['year']}/{fmeta['date']}"
        era = classify_era(by_dir.get(dir_key, []))
        if (i + 1) % 50 == 0 or i == 0 or i == n - 1:
            print(
                f"  [{i + 1}/{n}] {fmeta['year']}/{fmeta['date']}/{fmeta['filename']} (era={era})"
            )
        result = check_file(fmeta["filepath"], era)
        file_results.append(result)

    # 4. 跨日期一致性
    cross_date_results: list[CrossDateCheck] = []
    if not args.skip_cross_date:
        print("🔗 检查跨日期一致性...")
        cross_date_results = check_cross_date_consistency(None, file_results)
        print(f"  共 {len(cross_date_results)} 个分组")

    # 5. 生成报告
    print("📊 生成报告...")
    report = generate_report(file_results, cross_date_results)
    print_terminal_report(report)
    save_json_report(report, report_path)

    elapsed = time.time() - t0
    print(f"\n⏱  耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
