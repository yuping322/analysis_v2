"""
ReportGenerator — 评估结果报告生成

支持 CSV / JSON / HTML / 终端摘要 四种输出方式。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd


class ReportGenerator:
    """
    评估结果报告生成器。

    接收 EvaluationEngine 产出的 DataFrame，输出各种格式。
    """

    def __init__(
        self, output_dir: str | Path, filename_prefix: str = "factor_evaluation"
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.filename_prefix = filename_prefix

    # ── CSV ───────────────────────────────────────────────────────

    def to_csv(
        self,
        results_df: pd.DataFrame,
        filename: str | None = None,
        float_format: str = "%.6f",
    ) -> str:
        """
        保存为 CSV。

        Returns:
            文件绝对路径
        """
        if results_df.empty:
            msg = "No results to save"
            raise ValueError(msg)

        path = self.output_dir / (filename or f"{self.filename_prefix}_results.csv")
        results_df.to_csv(path, index=False, float_format=float_format)
        return str(path.resolve())

    # ── JSON ──────────────────────────────────────────────────────

    def to_json(
        self,
        results_df: pd.DataFrame,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        保存为结构化 JSON。

        Returns:
            文件绝对路径
        """
        if results_df.empty:
            msg = "No results to save"
            raise ValueError(msg)

        summary_cols = [
            "factor",
            "status",
            "grade",
            "total_score",
            "ic_mean",
            "ic_ir",
            "ann_spread",
            "monotonicity",
            "coverage",
            "degradation",
        ]
        available = [c for c in summary_cols if c in results_df.columns]

        # 构建结构化输出
        output: dict[str, Any] = {
            "metadata": metadata or {},
            "summary": {
                "n_factors": len(results_df),
                "columns": list(results_df.columns),
            },
            "distributions": {},
            "results": results_df.to_dict(orient="records"),
        }

        # 评分分布
        if "total_score" in results_df.columns:
            output["summary"]["score_range"] = {
                "min": float(results_df["total_score"].min()),
                "max": float(results_df["total_score"].max()),
                "mean": float(results_df["total_score"].mean()),
                "std": float(results_df["total_score"].std()),
            }
            output["summary"]["top_10"] = (
                results_df.head(10)[available].to_dict(orient="records")
                if available
                else []
            )
            output["summary"]["bottom_10"] = (
                results_df.tail(10)[available].to_dict(orient="records")
                if available
                else []
            )

        # 等级分布
        if "grade" in results_df.columns:
            grade_dist = results_df["grade"].value_counts().to_dict()
            output["distributions"]["grade"] = {
                str(k): int(v) for k, v in grade_dist.items()
            }

        # 状态分布
        if "status" in results_df.columns:
            status_dist = results_df["status"].value_counts().to_dict()
            output["distributions"]["status"] = {
                str(k): int(v) for k, v in status_dist.items()
            }

        # 过拟合
        if "is_overfitted" in results_df.columns:
            output["summary"]["overfitted_count"] = int(
                results_df["is_overfitted"].sum()
            )

        path = self.output_dir / (filename or f"{self.filename_prefix}_results.json")
        with open(path, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)
        return str(path.resolve())

    # ── HTML ──────────────────────────────────────────────────────

    def to_html(
        self,
        results_df: pd.DataFrame,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        生成 HTML 报告（内含可排序表格 + plotly 图表）

        Returns:
            文件绝对路径
        """
        if results_df.empty:
            msg = "No results to save"
            raise ValueError(msg)

        meta = metadata or {}
        n_factors = len(results_df)
        runtime = meta.get("runtime", 0)

        # 构建 summary 表格 HTML
        summary_cols = [
            ("factor", "Factor"),
            ("status", "Status"),
            ("grade", "Grade"),
            ("total_score", "Score"),
            ("ic_mean", "IC Mean"),
            ("ic_ir", "IC IR"),
            ("ann_spread", "Ann Spread"),
            ("monotonicity", "Mono"),
            ("ic_half_life", "HL"),
            ("coverage", "Cov%"),
            ("degradation", "Degrd"),
        ]
        available_cols = [(k, v) for k, v in summary_cols if k in results_df.columns]

        # 生成表格行
        table_rows = ""
        for _, row in results_df.head(200).iterrows():
            cells = "".join(
                f"<td>{_fmt_cell(row.get(k, ''))}</td>" for k, _ in available_cols
            )
            table_rows += f"<tr>{cells}</tr>\n"

        # 构建 plotly 图表（如果可用）
        charts_html = self._build_charts(results_df, n_factors)

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Factor Evaluation Report</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 20px; background: #f5f5f5; color: #333; }}
  h1, h2, h3 {{ color: #1a1a2e; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  .summary-box {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }}
  .stat-card {{ background: #fff; border-radius: 8px; padding: 16px 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.12); flex: 1; min-width: 120px; }}
  .stat-card .value {{ font-size: 28px; font-weight: 700; color: #1a1a2e; }}
  .stat-card .label {{ font-size: 12px; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
  th, td {{ padding: 8px 12px; text-align: right; font-size: 13px; }}
  th {{ background: #1a1a2e; color: #fff; font-weight: 600; cursor: pointer; }}
  th:first-child, td:first-child {{ text-align: left; }}
  tr:nth-child(even) {{ background: #f8f9fa; }}
  tr:hover {{ background: #e8f4f8; }}
  .grade-A, .grade-A- {{ color: #00a854; font-weight: 700; }}
  .grade-B, .grade-B-, .grade-B\\+ {{ color: #1890ff; }}
  .grade-C, .grade-C-, .grade-C\\+ {{ color: #fa8c16; }}
  .grade-D {{ color: #f5222d; }}
  .status-PASSED {{ color: #00a854; }}
  .status-WARNING {{ color: #fa8c16; }}
  .status-FAILED {{ color: #f5222d; }}
  .chart-container {{ background: #fff; border-radius: 8px; padding: 16px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
  .tab {{
    display: inline-block; padding: 8px 20px; cursor: pointer;
    background: #e0e0e0; border-radius: 4px 4px 0 0; margin-right: 4px;
    font-size: 14px; transition: background 0.2s;
  }}
  .tab.active {{ background: #1a1a2e; color: #fff; }}
  .tab-content {{ display: none; }}
  .tab-content.active {{ display: block; }}
</style>
</head>
<body>
<div class="container">
<h1>📊 Factor Evaluation Report</h1>
<p style="color:#666;">Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}</p>

<div class="summary-box">
  <div class="stat-card"><div class="value">{n_factors}</div><div class="label">Total Factors</div></div>
  <div class="stat-card"><div class="value">{runtime:.0f}s</div><div class="label">Runtime</div></div>
  {_score_card(results_df)}
  {_grade_card(results_df)}
  {_overfit_card(results_df)}
</div>

{charts_html}

<div class="chart-container">
<h3>Factor Ranking Table (Top 200)</h3>
<div style="overflow-x: auto; max-height: 600px; overflow-y: auto;">
<table id="ranking-table">
<thead><tr>{"".join(f'<th onclick="sortTable({i})">{v}</th>' for i, (_, v) in enumerate(available_cols))}</tr></thead>
<tbody>{table_rows}</tbody>
</table>
</div>
</div>

</div>

<script>
function sortTable(col) {{
  const table = document.getElementById("ranking-table");
  const tbody = table.querySelector("tbody");
  const rows = Array.from(tbody.querySelectorAll("tr"));
  const dir = table.getAttribute("data-sort-dir") === "asc" ? "desc" : "asc";
  table.setAttribute("data-sort-dir", dir);

  rows.sort((a, b) => {{
    const va = a.cells[col].textContent.trim();
    const vb = b.cells[col].textContent.trim();
    const na = parseFloat(va), nb = parseFloat(vb);
    if (!isNaN(na) && !isNaN(nb)) return dir === "asc" ? na - nb : nb - na;
    return dir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
  }});

  rows.forEach(r => tbody.appendChild(r));
}}

// Tabs
document.querySelectorAll('.tab').forEach(tab => {{
  tab.addEventListener('click', function() {{
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
    this.classList.add('active');
    document.getElementById(this.dataset.tab).classList.add('active');
  }});
}});
</script>
</body>
</html>"""

        path = self.output_dir / (filename or f"{self.filename_prefix}_report.html")
        with open(path, "w") as f:
            f.write(html)
        return str(path.resolve())

    # ── 终端摘要 ─────────────────────────────────────────────────

    def print_summary(self, results_df: pd.DataFrame, runtime: float) -> None:
        """
        终端打印排名摘要（同 run_factor_evaluation.py 风格）
        """
        pd.set_option("display.max_columns", 50)
        pd.set_option("display.width", 280)
        pd.set_option("display.float_format", lambda x: f"{x:.4f}")

        summary_cols = [
            "factor",
            "status",
            "grade",
            "total_score",
            "ic_mean",
            "ic_ir",
            "ic_pos_ratio",
            "ann_spread",
            "monotonicity",
            "ic_half_life",
            "coverage",
            "degradation",
        ]
        available = [c for c in summary_cols if c in results_df.columns]

        print("\n" + "=" * 120)
        print("RANKED SUMMARY")
        print("=" * 120)
        print(
            results_df[available].to_string(index=True)
            if available
            else results_df.to_string()
        )

        print("\n" + "=" * 120)
        print("AGGREGATE STATISTICS")
        print("=" * 120)
        print(f"Total factors:          {len(results_df)}")
        print(f"Total runtime:          {runtime:.0f}s")

        if "total_score" in results_df.columns:
            print(
                f"Score range:            {results_df['total_score'].min():.1f} ~ "
                f"{results_df['total_score'].max():.1f} "
                f"(mean: {results_df['total_score'].mean():.1f})"
            )
        if "ic_ir" in results_df.columns:
            pos = (results_df["ic_ir"] > 0).sum()
            print(
                f"IC IR > 0:              {pos}/{len(results_df)} ({pos / len(results_df) * 100:.0f}%)"
            )
        if "grade" in results_df.columns:
            print("Grade distribution:")
            for g, c in results_df["grade"].value_counts().items():
                print(f"  {g}: {c}")
        if "status" in results_df.columns:
            print("Status distribution:")
            for s, c in results_df["status"].value_counts().items():
                print(f"  {s}: {c}")
        if "is_overfitted" in results_df.columns:
            print(
                f"Overfitted:             {results_df['is_overfitted'].sum()}/{len(results_df)}"
            )

        if "total_score" in results_df.columns and len(results_df) >= 10:
            print("\n" + "=" * 120)
            print("TOP 10")
            print("=" * 120)
            print(results_df.head(10)[available].to_string(index=True))
            print("\n" + "=" * 120)
            print("BOTTOM 10")
            print("=" * 120)
            print(results_df.tail(10)[available].to_string(index=True))

    def _build_charts(self, df: pd.DataFrame, n_factors: int) -> str:
        """构建 plotly 图表 HTML"""
        charts = ""

        # 评分分布直方图
        if "total_score" in df.columns:
            scores = df["total_score"].dropna().tolist()
            charts += f"""
<div class="chart-container">
<div id="score-dist" style="height:400px;"></div>
<script>
  var scoreTrace = {{
    x: {json.dumps(scores)},
    type: 'histogram',
    nbinsx: 30,
    marker: {{ color: '#1890ff', line: {{ color: '#fff', width: 1 }} }},
    name: 'Score Distribution'
  }};
  Plotly.newPlot('score-dist', [scoreTrace], {{
    title: 'Score Distribution',
    xaxis: {{ title: 'Total Score' }},
    yaxis: {{ title: 'Count' }},
    margin: {{ t: 40, b: 40, l: 50, r: 20 }},
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
  }});
</script>
</div>"""

        # IC Mean vs IC IR 散点图
        if "ic_mean" in df.columns and "ic_ir" in df.columns:
            ic_means = df["ic_mean"].dropna().tolist()
            ic_irs = df["ic_ir"].dropna().tolist()
            names = (
                df["factor"].tolist()
                if "factor" in df.columns
                else list(range(len(ic_means)))
            )
            # 确保长度一致
            min_len = min(len(ic_means), len(ic_irs), len(names))
            charts += f"""
<div class="chart-container">
<div id="ic-scatter" style="height:400px;"></div>
<script>
  var icTrace = {{
    x: {json.dumps(ic_means[:min_len])},
    y: {json.dumps(ic_irs[:min_len])},
    text: {json.dumps(names[:min_len])},
    type: 'scatter',
    mode: 'markers',
    marker: {{ size: 6, color: '#00a854', opacity: 0.7 }},
    name: 'Factors'
  }};
  var icLayout = {{
    title: 'IC Mean vs IC IR',
    xaxis: {{ title: 'IC Mean' }},
    yaxis: {{ title: 'IC IR' }},
    hovermode: 'closest',
    margin: {{ t: 40, b: 40, l: 50, r: 20 }},
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    shapes: [
      {{ type: 'line', x0: 0, y0: 0, x1: 1, y1: 0, line: {{ dash: 'dash', color: '#ccc' }} }},
      {{ type: 'line', x0: 0, y0: 0, x1: -1, y1: 0, line: {{ dash: 'dash', color: '#ccc' }} }}
    ]
  }};
  Plotly.newPlot('ic-scatter', [icTrace], icLayout);
</script>
</div>"""

        # Grade 分布饼图
        if "grade" in df.columns:
            grade_counts = df["grade"].value_counts().to_dict()
            labels = json.dumps(list(grade_counts.keys()))
            values = json.dumps([int(v) for v in grade_counts.values()])
            charts += f"""
<div class="chart-container">
<div id="grade-pie" style="height:350px;"></div>
<script>
  var gradePie = {{
    labels: {labels},
    values: {values},
    type: 'pie',
    marker: {{
      colors: ['#00a854', '#52c41a', '#1890ff', '#faad14', '#f5222d']
    }},
    textinfo: 'label+percent',
    hole: 0.4
  }};
  Plotly.newPlot('grade-pie', [gradePie], {{
    title: 'Grade Distribution',
    margin: {{ t: 40, b: 20, l: 20, r: 20 }},
    paper_bgcolor: 'rgba(0,0,0,0)',
  }});
</script>
</div>"""

        if not charts:
            charts = "<p>Charts not available (need total_score or ic_mean columns)</p>"
        return charts


# ── 辅助函数 ──────────────────────────────────────────────────────


def _fmt_cell(val: Any) -> str:
    """格式化单元格值"""
    if val is None or (isinstance(val, float) and val != val):  # NaN
        return ""
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _score_card(df: pd.DataFrame) -> str:
    if "total_score" not in df.columns:
        return ""
    return f'<div class="stat-card"><div class="value">{df["total_score"].mean():.1f}</div><div class="label">Avg Score</div></div>'


def _grade_card(df: pd.DataFrame) -> str:
    if "grade" not in df.columns:
        return ""
    top_grades = df["grade"].value_counts()
    top_grade = top_grades.index[0] if len(top_grades) > 0 else "N/A"
    return f'<div class="stat-card"><div class="value">{top_grade}</div><div class="label">Most Common Grade</div></div>'


def _overfit_card(df: pd.DataFrame) -> str:
    if "is_overfitted" not in df.columns:
        return ""
    n_over = int(df["is_overfitted"].sum())
    pct = n_over / len(df) * 100 if len(df) > 0 else 0
    color = "#f5222d" if pct > 30 else "#fa8c16" if pct > 10 else "#00a854"
    return f'<div class="stat-card"><div class="value" style="color:{color};">{n_over}</div><div class="label">Overfitted ({pct:.0f}%)</div></div>'
