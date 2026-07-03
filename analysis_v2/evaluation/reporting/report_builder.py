"""Comprehensive HTML report builder for factor analysis.

Assembles all evaluation + backtesting metrics, charts, and data tables
into a single self-contained HTML page with CSS grid layout.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

# 懒加载 visualization 模块，避免 evaluation → visualization 反向依赖
_VIZ_MOD = None


def _viz():
    global _VIZ_MOD
    if _VIZ_MOD is None:
        _VIZ_MOD = importlib.import_module("analysis_v2.visualization.plotly_charts")
    return _VIZ_MOD

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from analysis_v2.evaluation.reporting.factor_report import FactorReportResult

CSS_STYLE = """
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #f5f5f5; color: #333; padding: 20px;
  }
  .header {
    text-align: center; padding: 20px; background: linear-gradient(135deg, #1a1a2e, #16213e);
    color: #fff; border-radius: 8px; margin-bottom: 24px;
  }
  .header h1 { font-size: 28px; margin-bottom: 8px; }
  .header .meta { font-size: 14px; opacity: 0.8; }
  .grade-badge {
    display: inline-block; padding: 4px 16px; border-radius: 20px;
    font-size: 20px; font-weight: bold; margin: 8px;
  }
  .grade-A { background: #006b3e; color: #fff; }
  .grade-B { background: #00a86b; color: #fff; }
  .grade-C { background: #e6b800; color: #333; }
  .grade-D { background: #e74c3c; color: #fff; }
  .grade-F { background: #c0392b; color: #fff; }
  .section {
    background: #fff; border-radius: 8px; margin-bottom: 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08); overflow: hidden;
  }
  .section-title {
    font-size: 18px; font-weight: bold; padding: 14px 20px;
    background: #1a1a2e; color: #fff;
  }
  .section-content {
    display: grid; grid-template-columns: 360px 1fr; gap: 0;
  }
  .section-content.single-col { grid-template-columns: 1fr; }
  .metrics-panel {
    padding: 16px; border-right: 1px solid #e0e0e0; overflow-x: auto;
  }
  .single-col .metrics-panel { border-right: none; border-bottom: 1px solid #e0e0e0; }
  .charts-panel { padding: 12px; overflow-x: hidden; }
  .metrics-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .metrics-table th, .metrics-table td {
    text-align: left; padding: 5px 8px; border-bottom: 1px solid #f0f0f0;
  }
  .metrics-table th {
    background: #f8f9fa; font-weight: 600; color: #555; white-space: nowrap;
  }
  .metrics-table td:last-child { text-align: right; font-variant-numeric: tabular-nums; }
  .metric-positive { color: #006b3e; }
  .metric-negative { color: #b32424; }
  .metric-warn { color: #e6b800; }
  .chart-box { margin-bottom: 16px; }
  .chart-box:last-child { margin-bottom: 0; }
  .alert-box { padding: 12px 16px; border-left: 4px solid; margin: 8px 0; border-radius: 4px; }
  .alert-warning { background: #fff3cd; border-color: #ffc107; }
  .alert-critical { background: #f8d7da; border-color: #dc3545; }
  .alert-info { background: #d1ecf1; border-color: #17a2b8; }
  .section-guide { background: #f0f7ff; border-left: 4px solid #4a90d9; padding: 10px 14px; margin: 8px 12px; border-radius: 4px; font-size: 13px; line-height: 1.7; color: #333; }
  .chart-guide { background: #fafff6; border-left: 4px solid #52c41a; padding: 8px 12px; margin: 0 0 8px 0; border-radius: 4px; font-size: 12px; line-height: 1.6; color: #444; }
  .chart-guide b { color: #222; }
  @@media (max-width: 900px) {
    .section-content { grid-template-columns: 1fr; }
    .metrics-panel { border-right: none; border-bottom: 1px solid #e0e0e0; }
  }
</style>"""

PLOTLY_CDN = (
    '<script src="https://cdn.plot.ly/plotly-3.0.1.min.js" charset="utf-8"></script>'
)


def _build_metrics_table(rows: list[tuple[str, str, Any, str]]) -> str:
    """Build an HTML metrics table.

    Args:
        rows: list of (label, value_as_str, raw_value, css_class)
    """
    if not rows:
        return ""
    html = '<table class="metrics-table"><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>'
    for label, val_str, _raw, css in rows:
        html += f'<tr><td>{label}</td><td class="{css}">{val_str}</td></tr>'
    html += "</tbody></table>"
    return html


def _fmt_float(v: Any, decimals: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v):.{decimals}f}"


def _fmt_pct(v: Any, decimals: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v) * 100:.{decimals}f}%"


def _fmt_int(v: Any) -> str:
    if v is None:
        return "—"
    return f"{int(v)}"


def _fmt_days(v: Any) -> str:
    if v is None:
        return "—"
    return f"{float(v):.0f} days"


def _score_css(grade: str | None) -> str:
    if not grade:
        return ""
    if grade.startswith("A"):
        return "metric-positive"
    if grade.startswith("B"):
        return "metric-positive"
    if grade.startswith("C"):
        return "metric-warn"
    return "metric-negative"


def _pos_css(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return "metric-positive" if float(v) >= 0 else "metric-negative"


def _figure_to_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _empty_chart(msg: str = "Insufficient data") -> str:
    return f'<div class="chart-box" style="text-align:center;padding:40px;color:#999;font-size:14px;">{msg}</div>'


def _build_section_guide(text: str) -> str:
    """Build a compact explanation block shown below the section title."""
    return f'<div class="section-guide">{text}</div>'


def _build_chart_guide(text: str) -> str:
    """Build a per-chart explanation block shown above each chart."""
    return f'<div class="chart-guide">{text}</div>'


# ── Section-level explanations (guides) ─────────────────────────────

_IC_GUIDE = "📊 <b>IC</b>（信息系数，Information Coefficient）衡量因子值对收益的预测能力。IC > 0 说明因子值与未来收益正相关，越大越好。<b>IC IR</b> > 0.5 说明信号稳定可靠。下方的月度热力图红色越多越稳定，连续绿色说明因子阶段性失效。"
_GROUP_GUIDE = "📈 <b>分组收益</b>：把股票按因子值从低到高分成 5 组（Q1 最低，Q5 最高）。好因子的分组收益应该 <b>单调递增</b>（Q1 < Q2 < ... < Q5），多空收益（Q5 - Q1）显著为正。如果倒序，考虑取反。"
_BACKTEST_GUIDE = "💰 <b>回测</b>模拟真实交易效果。重点关注：<b>夏普比率</b>（Sharpe > 1 算好）、<b>最大回撤</b>（MaxDD < 20% 较健康）、<b>收益曲线</b>（应平稳向上而非大起大落）。"
_QUALITY_GUIDE = "🔍 <b>Quality Gates</b> 从多个维度检查因子质量：IC 显著性、稳定性、过拟合风险、换手率等。每个 Gate 标记 <span style='color:#006b3e'>通过</span> / <span style='color:#e6b800'>警告</span> / <span style='color:#b32424'>失败</span>。失败 Gate 越少越好。"
_TRADE_GUIDE = "📋 <b>交易分析</b>展示实际买卖的统计结果。胜率（Win Rate）不一定越高越好，关键是 <b>盈亏比</b>（Payoff Ratio）——赚的时候赚得多，亏的时候亏得少。"

# ── Per-chart explanations (shown above individual charts) ────────

_CHART_IC_TS = "📈 <b>IC 时序图</b>：每日 IC 的走向。红线 = 0 轴，<b>IC > 0（上方）越多越好</b>，说明因子持续有效。若长期处于下方说明因子反向有效（取反后用）。"
_CHART_IC_DIST = "📊 <b>IC 分布直方图</b>：IC 值的分布形态。<b>分布中心越靠右</b>（正值方向）且越集中，因子越稳定有效。宽分布说明 IC 波动大、可靠性低。"
_CHART_IC_DECAY = "📉 <b>IC 衰减图</b>：因子对未来第 1、2、3…天的预测力衰减速度。<b>曲线越平缓</b>，因子有效期越长（信号持续性好）。骤降说明只有短期预测力。"
_CHART_IC_HEATMAP = "🗓️ <b>月度 IC 热力图</b>：按年×月展示平均 IC。红色 = 正 IC（因子有效），蓝色 = 负 IC（反向有效）。<b>连续红色填满</b>说明因子稳定有效；红绿交替说明不稳定。"
_CHART_GROUP_BAR = "📊 <b>分组收益柱状图</b>：Q1（低因子值）→ Q5（高因子值）的分组收益。<b>应单调递增</b>（从左到右逐组走高），否则说明分组能力弱或需取反。"
_CHART_GROUP_CUM = "📈 <b>分组累积收益</b>：各组的净值曲线。理想状态是 Q5 > Q4 > ... > Q1 全年保持分离。<b>差距越大</b>，因子选股能力越强。"
_CHART_GROUP_SPREAD = "📉 <b>多空收益时序</b>：Q5 − Q1 的累积收益。<b>平稳向上</b>说明多空策略稳定赚钱；大起大落说明因子在不同时段表现不稳定。"
_CHART_BT_EQUITY = "💰 <b>净值与回撤</b>：蓝线 = 净值曲线，橙色区域 = 回撤深度。<b>回撤小、恢复快</b>说明风险控制好。下方回撤曲线的尖峰越少越健康。"
_CHART_BT_DAILY = "📊 <b>日收益率分布</b>：集中在 0 附近、<b>极端值少</b>说明风险可控。若出现大尾巴（极端值多），说明策略可能偶尔重亏。"
_CHART_BT_ROLLING = "📈 <b>滚动夏普</b>：60 天滚动计算的夏普比率。<b>持续 > 1</b> 说明策略在各时段都稳健；若经常翻负，策略不稳定。"
_CHART_BT_MONTHLY = "🗓️ <b>月度收益热力图</b>：绿色 = 盈利月，红色 = 亏损月。<b>绿多红少</b>是好事。连续红色几个月说明策略有系统性风险期。"
_CHART_QG_STABILITY = "📈 <b>滚动 IC 稳定性</b>：看 IC 随时间是否稳定。<b>波动小、IC 在零轴上方稳定</b> = 质量可靠。波动大说明因子参数敏感、普适性差。"
_CHART_QG_REGIME = "📊 <b>分市场状态 IC</b>：不同市场环境（牛市、熊市、震荡市）下的 IC 表现。看因子是否<b>全面发展</b>——在各类市场都有效。"

# ── Section builders ──────────────────────────────────────────────


def _build_summary_header(result: FactorReportResult) -> str:
    qg = result.quality_gate
    score = result.score
    bt = result.backtest

    grade_name = score.grade if score and score.grade else "N/A"
    grade_class = ""
    if grade_name.startswith("A"):
        grade_class = "grade-A"
    elif grade_name.startswith("B"):
        grade_class = "grade-B"
    elif grade_name.startswith("C"):
        grade_class = "grade-C"
    elif grade_name.startswith("D"):
        grade_class = "grade-D"
    elif grade_name.startswith("F"):
        grade_class = "grade-F"

    s = f'<div class="header"><h1>Factor Report — {result.factor_name}</h1>'
    s += f'<span class="grade-badge {grade_class}">{grade_name}</span>'
    if score and score.total_score:
        s += f" &nbsp;Score: {score.total_score:.2f}"
    if bt:
        s += f" &nbsp;|&nbsp; Sharpe: {_fmt_float(bt.sharpe_ratio, 2)}"
        s += f" &nbsp;MaxDD: {_fmt_pct(bt.max_drawdown, 1)}"
    if qg and qg.ic_analysis:
        s += f" &nbsp;|&nbsp; IC Mean: {_fmt_float(qg.ic_analysis.ic_mean)}"
        s += f" &nbsp;IC IR: {_fmt_float(qg.ic_analysis.ic_ir, 2)}"
    s += "</div>"
    return s


def _build_ic_section(result: FactorReportResult) -> str:
    qg = result.quality_gate
    if qg is None or qg.ic_analysis is None:
        return ""
    ic = qg.ic_analysis
    rows = [
        ("IC Mean", _fmt_float(ic.ic_mean), ic.ic_mean, _pos_css(ic.ic_mean)),
        ("IC Std", _fmt_float(ic.ic_std), ic.ic_std, ""),
        ("IC IR", _fmt_float(ic.ic_ir, 3), ic.ic_ir, _pos_css(ic.ic_ir)),
        (
            "IC Positive Ratio",
            _fmt_pct(ic.ic_positive_ratio, 1),
            ic.ic_positive_ratio,
            _pos_css(ic.ic_positive_ratio),
        ),
        ("t-statistic", _fmt_float(ic.t_stat, 2), ic.t_stat, ""),
        ("IC Significance", _fmt_float(ic.ic_significance, 4), ic.ic_significance, ""),
        ("NW t-stat", _fmt_float(ic.ic_nw_t_stat, 2), ic.ic_nw_t_stat, ""),
        ("NW p-value", _fmt_float(ic.ic_nw_p_value, 4), ic.ic_nw_p_value, ""),
        ("95% CI Lower", _fmt_float(ic.ic_ci_lower, 4), ic.ic_ci_lower, ""),
        ("95% CI Upper", _fmt_float(ic.ic_ci_upper, 4), ic.ic_ci_upper, ""),
        ("Half-Life", _fmt_days(ic.ic_half_life), ic.ic_half_life, ""),
        ("IC Decay", _fmt_float(ic.ic_decay, 4), ic.ic_decay, ""),
    ]
    metrics = _build_metrics_table(rows)

    charts = ""
    has_any = False
    if (
        ic.rolling_ic is not None
        and not ic.rolling_ic.empty
        and ic.rolling_ic.dropna().nunique() > 1
    ):
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_IC_TS)}{_figure_to_html(_viz().plot_ic_timeseries(ic.rolling_ic.to_frame(name="IC")))}</div>'
        has_any = True
    if (
        ic.rolling_ic is not None
        and not ic.rolling_ic.empty
        and ic.rolling_ic.dropna().nunique() > 1
    ):
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_IC_DIST)}{_figure_to_html(_viz().plot_ic_distribution(ic.rolling_ic))}</div>'
        has_any = True
    if ic.ic_by_period:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_IC_DECAY)}{_figure_to_html(_viz().plot_ic_decay(ic.ic_by_period))}</div>'
        has_any = True
    if ic.rolling_ic is not None and len(ic.rolling_ic.dropna()) > 40:
        df = pd.DataFrame({"ic": ic.rolling_ic.dropna()})
        df["year"] = df.index.year
        df["month"] = df.index.month
        piv = df.pivot_table(values="ic", index="year", columns="month", aggfunc="mean")
        if not piv.empty:
            charts += (
                f'<div class="chart-box">{_build_chart_guide(_CHART_IC_HEATMAP)}{_figure_to_html(_viz().plot_ic_heatmap(piv))}</div>'
            )
            has_any = True
    if not has_any:
        charts = _empty_chart(
            "IC data is constant or insufficient — no charts to display"
        )

    return f"""<div class="section">
    <div class="section-title">§1 IC Analysis — 信息系数分析</div>
    {_build_section_guide(_IC_GUIDE)}
    <div class="section-content">
        <div class="metrics-panel">{metrics}</div>
        <div class="charts-panel">{charts}</div>
    </div></div>"""


def _build_group_section(result: FactorReportResult) -> str:
    qg = result.quality_gate
    if qg is None or qg.group_analysis is None:
        return ""
    gr = qg.group_analysis
    rows = [
        ("Q1 Return", _fmt_float(gr.q1_return), gr.q1_return, _pos_css(gr.q1_return)),
        ("Q5 Return", _fmt_float(gr.q5_return), gr.q5_return, _pos_css(gr.q5_return)),
        (
            "Spread Return",
            _fmt_float(gr.spread_return),
            gr.spread_return,
            _pos_css(gr.spread_return),
        ),
        ("Spread t-stat", _fmt_float(gr.spread_t_stat, 2), gr.spread_t_stat, ""),
        (
            "Annualized Spread",
            _fmt_pct(gr.annualized_spread, 1),
            gr.annualized_spread,
            _pos_css(gr.annualized_spread),
        ),
        (
            "Max Drawdown",
            _fmt_pct(gr.max_drawdown, 1),
            gr.max_drawdown,
            _pos_css(gr.max_drawdown),
        ),
        (
            "Monotonicity",
            _fmt_float(gr.monotonicity, 3),
            gr.monotonicity,
            _pos_css(gr.monotonicity),
        ),
    ]
    if gr.q_returns:
        for k, v in sorted(gr.q_returns.items()):
            rows.append((f"  {k}", _fmt_float(v), v, _pos_css(v)))

    metrics = _build_metrics_table(rows)
    charts = ""
    if gr.q_returns:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_GROUP_BAR)}{_figure_to_html(_viz().plot_quantile_returns_bar(gr.q_returns))}</div>'
    if gr.cumulative_returns is not None and not gr.cumulative_returns.empty:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_GROUP_CUM)}{_figure_to_html(_viz().plot_cumulative_returns(gr.cumulative_returns))}</div>'
    if gr.cumulative_returns is not None and not gr.cumulative_returns.empty:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_GROUP_SPREAD)}{_figure_to_html(_viz().plot_spread_timeseries(gr.cumulative_returns))}</div>'

    return f"""<div class="section">
    <div class="section-title">§2 Group Returns Analysis — 分组收益分析</div>
    {_build_section_guide(_GROUP_GUIDE)}
    <div class="section-content">
        <div class="metrics-panel">{metrics}</div>
        <div class="charts-panel">{charts}</div>
    </div></div>"""


def _build_backtest_section(result: FactorReportResult) -> str:
    bt = result.backtest
    if bt is None:
        return ""
    rows = [
        (
            "Total Return",
            _fmt_pct(bt.total_return, 2),
            bt.total_return,
            _pos_css(bt.total_return),
        ),
        (
            "Annual Return",
            _fmt_pct(bt.annual_return, 2),
            bt.annual_return,
            _pos_css(bt.annual_return),
        ),
        ("Volatility", _fmt_pct(bt.volatility, 2), bt.volatility, ""),
        (
            "Sharpe Ratio",
            _fmt_float(bt.sharpe_ratio, 2),
            bt.sharpe_ratio,
            _pos_css(bt.sharpe_ratio),
        ),
        (
            "Sortino Ratio",
            _fmt_float(bt.sortino_ratio, 2),
            bt.sortino_ratio,
            _pos_css(bt.sortino_ratio),
        ),
        (
            "Calmar Ratio",
            _fmt_float(bt.calmar_ratio, 2),
            bt.calmar_ratio,
            _pos_css(bt.calmar_ratio),
        ),
        (
            "Max Drawdown",
            _fmt_pct(bt.max_drawdown, 2),
            bt.max_drawdown,
            _pos_css(bt.max_drawdown),
        ),
        ("VaR 95%", _fmt_pct(bt.var_95, 2), bt.var_95, _pos_css(bt.var_95)),
        ("CVaR 95%", _fmt_pct(bt.cvar_95, 2), bt.cvar_95, _pos_css(bt.cvar_95)),
        ("Win Rate", _fmt_pct(bt.win_rate, 1), bt.win_rate, _pos_css(bt.win_rate)),
        (
            "Profit Factor",
            _fmt_float(bt.profit_factor, 2),
            bt.profit_factor,
            _pos_css(bt.profit_factor),
        ),
        ("Turnover", _fmt_pct(bt.turnover, 1), bt.turnover, ""),
        ("N Dates", _fmt_int(bt.n_dates), bt.n_dates, ""),
        ("N Stocks", _fmt_int(bt.n_stocks), bt.n_stocks, ""),
    ]
    if bt.benchmark:
        bm = bt.benchmark
        rows.append(("── Benchmark ──", "", None, ""))
        rows.extend(
            [
                ("Alpha", _fmt_pct(bm.alpha, 2), bm.alpha, _pos_css(bm.alpha)),
                ("Beta", _fmt_float(bm.beta, 3), bm.beta, ""),
                (
                    "Information Ratio",
                    _fmt_float(bm.information_ratio, 2),
                    bm.information_ratio,
                    _pos_css(bm.information_ratio),
                ),
                (
                    "Tracking Error",
                    _fmt_pct(bm.tracking_error, 2),
                    bm.tracking_error,
                    "",
                ),
                (
                    "Up Capture",
                    _fmt_float(bm.up_capture, 2),
                    bm.up_capture,
                    _pos_css(bm.up_capture),
                ),
                (
                    "Down Capture",
                    _fmt_float(bm.down_capture, 2),
                    bm.down_capture,
                    _pos_css(bm.down_capture),
                ),
                (
                    "Treynor Ratio",
                    _fmt_float(bm.treynor_ratio, 2),
                    bm.treynor_ratio,
                    _pos_css(bm.treynor_ratio),
                ),
                (
                    "Relative Drawdown",
                    _fmt_pct(bm.relative_drawdown, 2),
                    bm.relative_drawdown,
                    _pos_css(bm.relative_drawdown),
                ),
            ]
        )
    if bt.rolling:
        rm = bt.rolling
        rows.append((f"── Rolling (window={rm.window}) ──", "", None, ""))
    if bt.period_breakdown:
        pb = bt.period_breakdown
        rows.extend(
            [
                (
                    "Monthly Win Rate",
                    _fmt_pct(pb.monthly_win_rate, 1),
                    pb.monthly_win_rate,
                    _pos_css(pb.monthly_win_rate),
                ),
                ("Best Month", str(pb.best_month), None, ""),
                ("Worst Month", str(pb.worst_month), None, ""),
            ]
        )

    metrics = _build_metrics_table(rows)

    charts = ""
    if bt.equity_curve is not None and not bt.equity_curve.empty:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_BT_EQUITY)}{_figure_to_html(_viz().plot_equity_drawdown(bt.equity_curve))}</div>'
    if bt.daily_returns is not None and not bt.daily_returns.empty:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_BT_DAILY)}{_figure_to_html(_viz().plot_daily_returns(bt.daily_returns))}</div>'
    if (
        bt.rolling
        and bt.rolling.rolling_sharpe is not None
        and not bt.rolling.rolling_sharpe.empty
    ):
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_BT_ROLLING)}{_figure_to_html(_viz().plot_rolling_sharpe(bt.rolling.rolling_sharpe))}</div>'
    if bt.period_breakdown and bt.period_breakdown.monthly_returns is not None:
        mr = bt.period_breakdown.monthly_returns
        if not mr.empty:
            charts += f'<div class="chart-box">{_build_chart_guide(_CHART_BT_MONTHLY)}{_figure_to_html(_viz().plot_monthly_returns_heatmap(mr))}</div>'

    return f"""<div class="section">
    <div class="section-title">§3 Backtest Performance — 回测表现</div>
    {_build_section_guide(_BACKTEST_GUIDE)}
    <div class="section-content">
        <div class="metrics-panel">{metrics}</div>
        <div class="charts-panel">{charts}</div>
    </div></div>"""


def _build_quality_section(result: FactorReportResult) -> str:
    qg = result.quality_gate
    if qg is None:
        return ""
    rows: list[tuple[str, str, Any, str]] = []
    if qg.stability_analysis:
        st = qg.stability_analysis
        rows.extend(
            [
                (
                    "Rolling IC Mean",
                    _fmt_float(st.rolling_ic_mean),
                    st.rolling_ic_mean,
                    _pos_css(st.rolling_ic_mean),
                ),
                (
                    "Rolling IC Std",
                    _fmt_float(st.rolling_ic_std),
                    st.rolling_ic_std,
                    "",
                ),
                (
                    "Seasonality Score",
                    _fmt_float(st.seasonality_score, 3),
                    st.seasonality_score,
                    "",
                ),
                (
                    "Turnover Ratio",
                    _fmt_pct(st.turnover_ratio, 1),
                    st.turnover_ratio,
                    "",
                ),
                (
                    "Distribution Stability",
                    _fmt_float(st.distribution_stability, 3),
                    st.distribution_stability,
                    "",
                ),
                ("ADF p-value", _fmt_float(st.adf_pvalue, 4), st.adf_pvalue, ""),
                ("Is Stationary", str(st.is_stationary), st.is_stationary, ""),
            ]
        )
    if qg.capacity_analysis:
        ca = qg.capacity_analysis
        rows.append(("── Capacity ──", "", None, ""))
        rows.extend(
            [
                (
                    "ADV Capacity",
                    _fmt_float(ca.adv_based_capacity, 0),
                    ca.adv_based_capacity,
                    "",
                ),
                (
                    "Dollar Capacity",
                    _fmt_float(ca.dollar_capacity, 0),
                    ca.dollar_capacity,
                    "",
                ),
                (
                    "Coverage Ratio",
                    _fmt_pct(ca.coverage_ratio, 1),
                    ca.coverage_ratio,
                    _pos_css(ca.coverage_ratio),
                ),
                (
                    "Avg Effective Stocks",
                    _fmt_int(ca.avg_effective_stocks),
                    ca.avg_effective_stocks,
                    "",
                ),
            ]
        )

    metrics = _build_metrics_table(rows)

    charts = ""
    if qg.stability_analysis and qg.stability_analysis.rolling_ic_ts is not None:
        ts = qg.stability_analysis.rolling_ic_ts
        if not ts.empty:
            charts += f'<div class="chart-box">{_build_chart_guide(_CHART_QG_STABILITY)}{_figure_to_html(_viz().plot_rolling_ic_stability(ts))}</div>'
    if qg.stability_analysis and qg.stability_analysis.market_regime_ic:
        charts += f'<div class="chart-box">{_build_chart_guide(_CHART_QG_REGIME)}{_figure_to_html(_viz().plot_regime_ic_bar(qg.stability_analysis.market_regime_ic))}</div>'

    if not rows and not charts:
        return ""

    return f"""<div class="section">
    <div class="section-title">§4 Factor Quality &amp; Stability</div>
    {_build_section_guide(_QUALITY_GUIDE)}
    <div class="section-content">
        <div class="metrics-panel">{metrics or "<p>No stability data available.</p>"}</div>
        <div class="charts-panel">{charts}</div>
    </div></div>"""


def _build_trade_section(result: FactorReportResult) -> str:
    bt = result.backtest
    if bt is None or bt.trade_analysis is None:
        return ""
    ta = bt.trade_analysis
    rows = [
        ("Total Trades", _fmt_int(ta.total_trades), ta.total_trades, ""),
        ("Win Count", _fmt_int(ta.win_count), ta.win_count, ""),
        ("Loss Count", _fmt_int(ta.loss_count), ta.loss_count, ""),
        ("Win Rate", _fmt_pct(ta.win_rate, 1), ta.win_rate, _pos_css(ta.win_rate)),
        (
            "Avg Win PnL %",
            _fmt_pct(ta.avg_win_pnl_pct, 2),
            ta.avg_win_pnl_pct,
            _pos_css(ta.avg_win_pnl_pct),
        ),
        (
            "Avg Loss PnL %",
            _fmt_pct(ta.avg_loss_pnl_pct, 2),
            ta.avg_loss_pnl_pct,
            _pos_css(ta.avg_loss_pnl_pct),
        ),
        (
            "Payoff Ratio",
            _fmt_float(ta.payoff_ratio, 2),
            ta.payoff_ratio,
            _pos_css(ta.payoff_ratio),
        ),
        (
            "Expectancy",
            _fmt_pct(ta.expectancy, 2),
            ta.expectancy,
            _pos_css(ta.expectancy),
        ),
        ("Avg Holding Days", _fmt_days(ta.avg_holding_days), ta.avg_holding_days, ""),
        (
            "Max Consecutive Wins",
            _fmt_int(ta.max_consecutive_wins),
            ta.max_consecutive_wins,
            "",
        ),
        (
            "Max Consecutive Losses",
            _fmt_int(ta.max_consecutive_losses),
            ta.max_consecutive_losses,
            "",
        ),
        ("Commission Ratio", _fmt_pct(ta.commission_ratio, 2), ta.commission_ratio, ""),
    ]
    metrics = _build_metrics_table(rows)
    return f"""<div class="section">
    <div class="section-title">§5 Trade Analysis — 交易分析</div>
    <div class="section-content single-col">
        <div class="metrics-panel">{_build_section_guide(_TRADE_GUIDE)}{metrics}</div>
    </div></div>"""


def _build_alerts_section(result: FactorReportResult) -> str:
    qg = result.quality_gate
    if qg is None:
        return ""
    alerts_html = ""
    if qg.warnings:
        for w in qg.warnings:
            alerts_html += f'<div class="alert-box alert-warning">⚠ {w}</div>'
    if qg.recommendations:
        for r in qg.recommendations:
            alerts_html += f'<div class="alert-box alert-info">ℹ {r}</div>'
    if not alerts_html:
        return ""
    return f"""<div class="section">
    <div class="section-title">§6 Alerts &amp; Recommendations</div>
    <div class="section-content single-col">
        <div class="metrics-panel">{alerts_html}</div>
    </div></div>"""


def _build_trace_section(result: FactorReportResult) -> str:
    if result.trace_snapshot is None or result.trace_snapshot.figure is None:
        return ""
    fig = result.trace_snapshot.figure
    return f"""<div class="section">
    <div class="section-title">§7 Trace Snapshot</div>
    <div class="section-content single-col">
        <div class="charts-panel">{_figure_to_html(fig)}</div>
    </div></div>"""


# ── Main builder ───────────────────────────────────────────────────


def build_full_html(result: FactorReportResult) -> str:
    """Build a complete standalone HTML report page."""
    parts: list[str] = [
        '<!DOCTYPE html><html lang="zh-CN"><head>',
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Factor Report — {result.factor_name}</title>",
        CSS_STYLE,
        PLOTLY_CDN,
        "</head><body>",
        _build_summary_header(result),
        _build_ic_section(result),
        _build_group_section(result),
        _build_backtest_section(result),
        _build_quality_section(result),
        _build_trade_section(result),
        _build_alerts_section(result),
        _build_trace_section(result),
        "</body></html>",
    ]
    return "\n".join(parts)


# ── Data exports ───────────────────────────────────────────────────


def export_metrics_json(result: FactorReportResult) -> dict[str, Any]:
    """Export all scalar metrics as a flat JSON-serializable dict."""
    qg = result.quality_gate
    bt = result.backtest
    data: dict[str, Any] = {
        "factor_name": result.factor_name,
        "factor_id": result.factor_id,
    }
    if qg and qg.ic_analysis:
        ic = qg.ic_analysis
        data.update(
            {
                f"ic_{k}": v
                for k, v in {
                    "mean": ic.ic_mean,
                    "std": ic.ic_std,
                    "ir": ic.ic_ir,
                    "positive_ratio": ic.ic_positive_ratio,
                    "significance": ic.ic_significance,
                    "t_stat": ic.t_stat,
                    "half_life": ic.ic_half_life,
                    "decay": ic.ic_decay,
                    "ci_lower": ic.ic_ci_lower,
                    "ci_upper": ic.ic_ci_upper,
                    "nw_t_stat": ic.ic_nw_t_stat,
                    "nw_p_value": ic.ic_nw_p_value,
                }.items()
            }
        )
        data["ic_by_period"] = ic.ic_by_period
    if qg and qg.group_analysis:
        gr = qg.group_analysis
        data.update(
            {
                "group_q1_return": gr.q1_return,
                "group_q5_return": gr.q5_return,
                "group_spread_return": gr.spread_return,
                "group_spread_t_stat": gr.spread_t_stat,
                "group_annualized_spread": gr.annualized_spread,
                "group_max_drawdown": gr.max_drawdown,
                "group_monotonicity": gr.monotonicity,
            }
        )
    if result.score:
        data.update(
            {
                "total_score": result.score.total_score,
                "grade": result.score.grade,
                "dimension_scores": result.score.dimension_scores,
            }
        )
    if bt:
        data.update(
            {
                "bt_total_return": bt.total_return,
                "bt_annual_return": bt.annual_return,
                "bt_volatility": bt.volatility,
                "bt_sharpe_ratio": bt.sharpe_ratio,
                "bt_sortino_ratio": bt.sortino_ratio,
                "bt_calmar_ratio": bt.calmar_ratio,
                "bt_max_drawdown": bt.max_drawdown,
                "bt_var_95": bt.var_95,
                "bt_cvar_95": bt.cvar_95,
                "bt_win_rate": bt.win_rate,
                "bt_profit_factor": bt.profit_factor,
                "bt_turnover": bt.turnover,
                "bt_n_dates": bt.n_dates,
                "bt_n_stocks": bt.n_stocks,
            }
        )
        if bt.benchmark:
            bm = bt.benchmark
            data.update(
                {
                    "bm_alpha": getattr(bm, "alpha", None),
                    "bm_beta": getattr(bm, "beta", None),
                    "bm_information_ratio": getattr(bm, "information_ratio", None),
                    "bm_tracking_error": getattr(bm, "tracking_error", None),
                    "bm_up_capture": getattr(bm, "up_capture", None),
                    "bm_down_capture": getattr(bm, "down_capture", None),
                }
            )
        if bt.trade_analysis:
            ta = bt.trade_analysis
            data.update(
                {
                    "trade_total_trades": getattr(ta, "total_trades", None),
                    "trade_wins": getattr(ta, "win_count", None),
                    "trade_losses": getattr(ta, "loss_count", None),
                    "trade_win_rate": getattr(ta, "win_rate", None),
                    "trade_avg_win_pct": getattr(ta, "avg_win_pnl_pct", None),
                    "trade_avg_loss_pct": getattr(ta, "avg_loss_pnl_pct", None),
                    "trade_payoff": getattr(ta, "payoff_ratio", None),
                    "trade_expectancy": getattr(ta, "expectancy", None),
                    "trade_avg_holding_days": getattr(ta, "avg_holding_days", None),
                    "trade_max_consec_wins": getattr(ta, "max_consecutive_wins", None),
                    "trade_max_consec_losses": getattr(
                        ta, "max_consecutive_losses", None
                    ),
                }
            )
    return data


def export_data_csvs(result: FactorReportResult, output_dir: str) -> list[str]:
    """Export time series and panel data as CSV files. Returns list of file paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    qg = result.quality_gate
    bt = result.backtest

    if qg and qg.ic_analysis and qg.ic_analysis.rolling_ic is not None:
        p = str(out / f"{result.factor_name}_ic_ts.csv")
        qg.ic_analysis.rolling_ic.to_csv(p, header=["ic"])
        paths.append(p)

    if qg and qg.group_analysis and qg.group_analysis.cumulative_returns is not None:
        p = str(out / f"{result.factor_name}_cum_return.csv")
        qg.group_analysis.cumulative_returns.to_csv(p, header=["cum_return"])
        paths.append(p)

    if bt and bt.equity_curve is not None and not bt.equity_curve.empty:
        p = str(out / f"{result.factor_name}_equity.csv")
        data = pd.DataFrame({"equity": bt.equity_curve})
        if bt.daily_returns is not None and not bt.daily_returns.empty:
            data["daily_return"] = bt.daily_returns
        data.to_csv(p)
        paths.append(p)

    if bt and bt.period_breakdown and bt.period_breakdown.monthly_returns is not None:
        p = str(out / f"{result.factor_name}_monthly_returns.csv")
        bt.period_breakdown.monthly_returns.to_csv(p)
        paths.append(p)

    return paths
