"""
数值稳定性与精度审计

审计目标：发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── 测试框架 ────────────────────────────────────────────────────────


class TestResult:
    """存储单个测试用例的结果"""

    def __init__(
        self,
        factor_name: str,
        category: str,
        severity: str,  # "PASS", "WARN", "FAIL"
        scenario: str,
        details: str,
    ):
        self.factor_name = factor_name
        self.category = category
        self.severity = severity
        self.scenario = scenario
        self.details = details

    def __repr__(self):
        return f"[{self.severity}] {self.factor_name}/{self.scenario}: {self.details}"


def run_test(func, *args, **kwargs) -> tuple[object, str]:
    """运行测试函数，捕获异常"""
    try:
        result = func(*args, **kwargs)
        return result, "ok"
    except Exception as e:
        return None, str(e)


def check_nan_propagation(result, scenario, factor_name) -> TestResult:
    """检查NaN传播是否合理"""
    if result is None:
        return TestResult(factor_name, "nan", "FAIL", scenario, "返回None")
    if isinstance(result, pd.Series):
        has_nan = result.isna().any()
        return TestResult(
            factor_name,
            "nan",
            "PASS" if has_nan else "WARN",
            scenario,
            f"包含NaN: {has_nan}",
        )
    return TestResult(factor_name, "nan", "PASS", scenario, "非Series输出")


def check_inf_propagation(result, scenario, factor_name) -> TestResult:
    """检查无穷值传播"""
    if result is None:
        return TestResult(factor_name, "inf", "FAIL", scenario, "返回None")
    if isinstance(result, pd.Series):
        has_inf = np.isinf(result).any()
        return TestResult(
            factor_name,
            "inf",
            "FAIL" if has_inf else "PASS",
            scenario,
            f"包含inf: {has_inf}",
        )
    return TestResult(factor_name, "inf", "PASS", scenario, "非Series输出")


# ── 被测因子函数（内联实现，避免导入依赖）─────────────────────────────


def atr_inline(high, low, close, window=14):
    """ATR计算（内联实现）"""
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    alpha = 1.0 / window
    tr_mod = tr.copy()
    tr_mod.iloc[: window - 1] = np.nan
    if len(tr) > window:
        tr_mod.iloc[window - 1] = tr.iloc[:window].mean()
    return tr_mod.ewm(alpha=alpha, adjust=False, min_periods=1).mean()


def test_atr_norm(high, low, close):
    """ATRNormFactor核心计算"""
    atr_val = atr_inline(high, low, close, 14)
    result = atr_val / close.replace(0, np.nan)
    return result.clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)


def test_volatility(close, window=20):
    """Volatility20Factor核心计算"""
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    return vol * np.sqrt(252)


def test_parkinson_volatility(high, low, window=20):
    """ParkinsonVol20Factor核心计算"""
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result


def test_garman_klass_volatility(open_, high, low, close, window=20):
    """GarmanKlassVol20Factor核心计算"""
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    co_ratio = close / open_.replace(0, np.nan)
    co_ratio = co_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    return result


def test_rsi(close, window=14):
    """RSI核心计算"""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = np.where(loss == 0, np.where(gain == 0, 1.0, np.inf), gain / loss)
    return 100 - (100 / (1 + rs))


def test_mfi(high, low, close, volume, window=14):
    """MFI核心计算"""
    tp = (high + low + close) / 3
    mf = tp * volume
    tp_prev = tp.shift(1)
    positive_mf = mf.where((tp > tp_prev), 0).rolling(window=window).sum()
    negative_mf = mf.where((tp < tp_prev), 0).rolling(window=window).sum()
    ratio = np.where(
        negative_mf == 0,
        np.where(positive_mf == 0, np.nan, np.inf),
        positive_mf / negative_mf,
    )
    return 100 - (100 / (1 + ratio))


def test_sortino_ratio(close, window=20):
    """Sortino比率核心计算"""
    returns = close.pct_change(fill_method=None)
    mean_ret = returns.rolling(window=window, min_periods=window).mean()
    downside = returns.clip(upper=0)
    dd_sq_sum = (downside**2).rolling(window=window, min_periods=2).sum()
    neg_count = (returns < 0).rolling(window=window, min_periods=2).sum()
    dd = np.sqrt(dd_sq_sum / neg_count.replace(0, np.nan))
    ratio = mean_ret / dd.replace(0, np.nan)
    return ratio.replace([np.inf, -np.inf], np.nan) * np.sqrt(252)


def test_var_95(close, window=20):
    """VaR 95%核心计算"""
    returns = np.log(close / close.shift(1).replace(0, np.nan))
    return returns.rolling(window=window, min_periods=window).quantile(0.05)


def test_adx(high, low, close, window=14):
    """ADX核心计算"""
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
    tr_val = atr_inline(high, low, close, 1)
    smoothed_tr = tr_val.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / window, adjust=False).mean()
    plus_di = 100 * smoothed_plus_dm / smoothed_tr.replace(0, np.nan)
    minus_di = 100 * smoothed_minus_dm / smoothed_tr.replace(0, np.nan)
    di_sum = plus_di + minus_di
    dx = 100 * abs(plus_di - minus_di) / di_sum.replace(0, np.nan)
    return dx.rolling(window=window).mean()


def test_efficiency_ratio(close, window=20):
    """效率比率核心计算"""
    price_change = (close - close.shift(window)).abs()
    total_movement = close.diff().abs().rolling(window=window).sum()
    return price_change / (total_movement + 1e-12)


# ── 测试场景定义 ────────────────────────────────────────────────────


def create_edge_case_data():
    """创建边界测试数据"""
    dates = pd.date_range("2024-01-01", periods=100, freq="D")

    # 场景1: 分母为0
    df_zero = pd.DataFrame(
        {
            "open": pd.Series([100.0] * 100),
            "high": pd.Series([101.0] * 100),
            "low": pd.Series([0.0] * 100),  # 分母为0
            "close": pd.Series([100.0] * 100),
            "volume": pd.Series(np.ones(100) * 1000000),
        },
        index=dates,
    )

    # 场景2: 接近0的分母 (1e-15)
    df_near_zero = pd.DataFrame(
        {
            "open": pd.Series([100.0] * 100),
            "high": pd.Series([101.0] * 100),
            "low": pd.Series([1e-15] * 100),
            "close": pd.Series([100.0] * 100),
            "volume": pd.Series(np.ones(100) * 1000000),
        },
        index=dates,
    )

    # 场景3: 全0数据
    df_all_zero = pd.DataFrame(
        {
            "open": pd.Series([0.0] * 100),
            "high": pd.Series([0.0] * 100),
            "low": pd.Series([0.0] * 100),
            "close": pd.Series([0.0] * 100),
            "volume": pd.Series([0.0] * 100),
        },
        index=dates,
    )

    # 场景4: 溢出值
    df_overflow = pd.DataFrame(
        {
            "open": pd.Series([1e308] * 100),
            "high": pd.Series([1e308] * 100),
            "low": pd.Series([1.0] * 100),
            "close": pd.Series([1e308] * 100),
            "volume": pd.Series(np.ones(100) * 1000000),
        },
        index=dates,
    )

    # 场景5: NaN数据
    df_nan = pd.DataFrame(
        {
            "open": pd.Series([np.nan] * 30 + list(np.linspace(100, 105, 70))),
            "high": pd.Series([np.nan] * 30 + list(np.linspace(101, 106, 70))),
            "low": pd.Series([np.nan] * 30 + list(np.linspace(99, 104, 70))),
            "close": pd.Series([np.nan] * 30 + list(np.linspace(100, 105, 70))),
            "volume": pd.Series([np.nan] * 30 + list(np.ones(70) * 1000000)),
        },
        index=dates,
    )

    # 场景6: inf数据
    df_inf = pd.DataFrame(
        {
            "open": pd.Series([np.inf] * 30 + list(np.linspace(100, 105, 70))),
            "high": pd.Series([np.inf] * 30 + list(np.linspace(101, 106, 70))),
            "low": pd.Series([-np.inf] * 30 + list(np.linspace(99, 104, 70))),
            "close": pd.Series([np.nan] * 30 + list(np.linspace(100, 105, 70))),
            "volume": pd.Series([np.nan] * 30 + list(np.ones(70) * 1000000)),
        },
        index=dates,
    )

    # 场景7: 全相同值
    df_constant = pd.DataFrame(
        {
            "open": pd.Series([100.0] * 100),
            "high": pd.Series([100.0] * 100),
            "low": pd.Series([100.0] * 100),
            "close": pd.Series([100.0] * 100),
            "volume": pd.Series(np.ones(100) * 1000000),
        },
        index=dates,
    )

    # 场景8: 微小差异
    df_precision = pd.DataFrame(
        {
            "open": pd.Series([1.0000000001 + i * 0.0001 for i in range(100)]),
            "high": pd.Series([1.0000000002 + i * 0.0001 for i in range(100)]),
            "low": pd.Series([0.9999999999 + i * 0.0001 for i in range(100)]),
            "close": pd.Series([1.0000000003 + i * 0.0001 for i in range(100)]),
            "volume": pd.Series(np.ones(100) * 1000000),
        },
        index=dates,
    )

    return {
        "zero_denominator": df_zero,
        "near_zero": df_near_zero,
        "all_zero": df_all_zero,
        "overflow": df_overflow,
        "nan_data": df_nan,
        "inf_data": df_inf,
        "constant": df_constant,
        "precision": df_precision,
    }


# ── 主审计流程 ──────────────────────────────────────────────────────


def audit_factor(factor_name: str, func, scenarios: dict) -> list[TestResult]:
    """审计单个因子的所有场景"""
    results = []
    for scenario_name, df in scenarios.items():
        result, status = run_test(func, df)
        if status != "ok":
            results.append(
                TestResult(
                    factor_name,
                    "exception",
                    "FAIL",
                    scenario_name,
                    f"抛出异常: {status}",
                )
            )
        else:
            # 检查NaN传播
            results.append(check_nan_propagation(result, scenario_name, factor_name))
            # 检查inf传播
            results.append(check_inf_propagation(result, scenario_name, factor_name))
    return results


def generate_report(all_results: list[TestResult], output_path: str) -> str:
    """生成审计报告"""
    unique_factors = set(r.factor_name for r in all_results)
    report_lines = [
        "# 数值稳定性与精度审计报告",
        "",
        f"审计时间: 2026-05-26",
        f"审计因子总数: {len(unique_factors)}",
        f"测试用例总数: {len(all_results)}",
        "",
        "---",
        "",
        "## 审计的因子列表",
        "",
        f"- {', '.join(sorted(unique_factors))}",
        "",
        "---",
        "",
        "## 审计结果汇总",
        "",
    ]

    # 按严重程度分类
    fails = [r for r in all_results if r.severity == "FAIL"]
    warns = [r for r in all_results if r.severity == "WARN"]
    passes = [r for r in all_results if r.severity == "PASS"]

    report_lines.append(f"- **FAIL**: {len(fails)} 个")
    report_lines.append(f"- **WARN**: {len(warns)} 个")
    report_lines.append(f"- **PASS**: {len(passes)} 个")
    report_lines.append("")

    # 失败详情
    if fails:
        report_lines.append("## 发现的数值问题 (FAIL)")
        report_lines.append("")
        for r in fails:
            report_lines.append(f"### {r.factor_name} - {r.scenario}")
            report_lines.append(f"- 类别: {r.category}")
            report_lines.append(f"- 详情: {r.details}")
            report_lines.append("")

    # 警告详情
    if warns:
        report_lines.append("## 需要关注的问题 (WARN)")
        report_lines.append("")
        for r in warns:
            report_lines.append(f"### {r.factor_name} - {r.scenario}")
            report_lines.append(f"- 类别: {r.category}")
            report_lines.append(f"- 详情: {r.details}")
            report_lines.append("")

    # 统计按因子
    report_lines.append("## 按因子统计")
    report_lines.append("")
    factor_stats = {}
    for r in all_results:
        if r.factor_name not in factor_stats:
            factor_stats[r.factor_name] = {"FAIL": 0, "WARN": 0, "PASS": 0}
        factor_stats[r.factor_name][r.severity] += 1

    report_lines.append("| 因子 | FAIL | WARN | PASS |")
    report_lines.append("|------|------|------|------|")
    for fname, stats in sorted(factor_stats.items()):
        report_lines.append(
            f"| {fname} | {stats['FAIL']} | {stats['WARN']} | {stats['PASS']} |"
        )
    report_lines.append("")

    # 修复建议
    report_lines.append("## 修复建议")
    report_lines.append("")
    report_lines.append("### 1. safe_divide 使用确认")
    report_lines.append("- 所有涉及除法的计算都应使用 `core.utils.safe_divide()`")
    report_lines.append("- 当前 `near_zero_threshold=1e-12` 可能需要根据场景调整")
    report_lines.append("")
    report_lines.append("### 2. np.errstate 上下文管理器")
    report_lines.append("- 在涉及对数运算前添加 `np.errstate(divide='ignore', invalid='ignore')`")
    report_lines.append("- 在涉及开方运算前添加 `np.errstate(invalid='ignore')`")
    report_lines.append("")
    report_lines.append("### 3. 滚动计算中的边界处理")
    report_lines.append("- `rolling().std()` 在全相同值时返回0，应捕获并返回NaN")
    report_lines.append("- `rolling().var()` 在样本数不足时可能产生不稳定结果")
    report_lines.append("")
    report_lines.append("### 4. 分位数计算")
    report_lines.append("- VaR等分位数计算应在样本数不足时返回NaN而非抛出异常")
    report_lines.append("")

    return "\n".join(report_lines)


def main():
    """主审计流程"""
    print("开始数值稳定性与精度审计...")
    print("=" * 60)

    # 创建测试数据
    edge_cases = create_edge_case_data()

    all_results: list[TestResult] = []

    # ── ATRNormFactor 审计 ──
    print("\n[1/10] 审计 ATRNormFactor...")
    results = audit_factor(
        "ATRNormFactor",
        lambda df: test_atr_norm(df["high"], df["low"], df["close"]),
        edge_cases,
    )
    all_results.extend(results)

    # ── Volatility20Factor 审计 ──
    print("[2/10] 审计 Volatility20Factor...")
    results = audit_factor(
        "Volatility20Factor",
        lambda df: test_volatility(df["close"], 20),
        edge_cases,
    )
    all_results.extend(results)

    # ── ParkinsonVolatility 审计 ──
    print("[3/10] 审计 ParkinsonVolatility...")
    results = audit_factor(
        "ParkinsonVolatility",
        lambda df: test_parkinson_volatility(df["high"], df["low"], 20),
        edge_cases,
    )
    all_results.extend(results)

    # ── GarmanKlassVolatility 审计 ──
    print("[4/10] 审计 GarmanKlassVolatility...")
    results = audit_factor(
        "GarmanKlassVolatility",
        lambda df: test_garman_klass_volatility(
            df["open"], df["high"], df["low"], df["close"], 20
        ),
        edge_cases,
    )
    all_results.extend(results)

    # ── RSI 审计 ──
    print("[5/10] 审计 RSI...")
    results = audit_factor(
        "RSI",
        lambda df: test_rsi(df["close"], 14),
        edge_cases,
    )
    all_results.extend(results)

    # ── MFI 审计 ──
    print("[6/10] 审计 MFI...")
    results = audit_factor(
        "MFI",
        lambda df: test_mfi(df["high"], df["low"], df["close"], df["volume"], 14),
        edge_cases,
    )
    all_results.extend(results)

    # ── SortinoRatio 审计 ──
    print("[7/10] 审计 SortinoRatio...")
    results = audit_factor(
        "SortinoRatio",
        lambda df: test_sortino_ratio(df["close"], 20),
        edge_cases,
    )
    all_results.extend(results)

    # ── VaR 95% 审计 ──
    print("[8/10] 审计 VaR95...")
    results = audit_factor(
        "VaR95",
        lambda df: test_var_95(df["close"], 20),
        edge_cases,
    )
    all_results.extend(results)

    # ── ADX 审计 ──
    print("[9/10] 审计 ADX...")
    results = audit_factor(
        "ADX",
        lambda df: test_adx(df["high"], df["low"], df["close"], 14),
        edge_cases,
    )
    all_results.extend(results)

    # ── EfficiencyRatio 审计 ──
    print("[10/10] 审计 EfficiencyRatio...")
    results = audit_factor(
        "EfficiencyRatio",
        lambda df: test_efficiency_ratio(df["close"], 20),
        edge_cases,
    )
    all_results.extend(results)

    # 生成报告
    output_path = "/sessions/upbeat-zen-turing/mnt/analysis_v2/docs/numerical-audit-20260526-2303.md"
    report = generate_report(all_results, output_path)
    print("\n" + "=" * 60)

    # 保存报告
    with open(output_path, "w") as f:
        f.write(report)
    print(f"报告已保存到: {output_path}")

    # 打印摘要
    fails = [r for r in all_results if r.severity == "FAIL"]
    warns = [r for r in all_results if r.severity == "WARN"]
    print(f"\n审计完成:")
    print(f"  - FAIL: {len(fails)}")
    print(f"  - WARN: {len(warns)}")
    print(f"  - PASS: {len(all_results) - len(fails) - len(warns)}")

    if fails:
        print("\n失败详情:")
        for r in fails:
            print(f"  - {r}")

    return all_results


if __name__ == "__main__":
    main()
