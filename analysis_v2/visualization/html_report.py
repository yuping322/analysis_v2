"""
Interactive HTML report generator using Chart.js (CDN).

Usage:
    report = HTMLReport(title="因子研究报告")
    report.add_summary_stats(total=43, pass_count=25, warn_count=8, ...)
    report.add_chartjs_bar("sharpe", labels, datasets, options)
    report.add_html_table("策略对比", headers, rows)
    html = report.render()
    report.save("output/report.html")
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class HTMLReport:
    """Build a standalone interactive HTML report with Chart.js."""

    def __init__(
        self,
        title: str = "QuantGPT Factor Analysis Report",
        subtitle: str = "",
        brand: str = "QuantGPT",
    ):
        self.title = title
        self.subtitle = (
            subtitle or f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        self.brand = brand
        self._sections: list[str] = []
        self._chart_data: list[dict] = []  # For Chart.js initialization scripts

    # ------------------------------------------------------------------
    # Summary cards
    # ------------------------------------------------------------------

    def add_summary_stats(self, cards: list[dict]) -> HTMLReport:
        """Add summary stat cards at the top.

        cards: [{"label": "策略总数", "value": 43, "color": "#6366f1"}, ...]
        """
        items = "".join(
            f'<div class="summary-card">'
            f'<div class="num" style="color:{c.get("color", "#6366f1")};">{c["value"]}</div>'
            f'<div class="label">{c["label"]}</div></div>'
            for c in cards
        )
        self._sections.append(f'<div class="summary">{items}</div>')
        return self

    # ------------------------------------------------------------------
    # Category cards (like the 7 categories in QuantGPT research report)
    # ------------------------------------------------------------------

    def add_category_cards(self, categories: list[dict]) -> HTMLReport:
        """Add category cards.

        categories: [{"id": "C1", "name": "市场异象类", "pass": 5, "total": 8,
                       "warn": 2, "fail": 1, "na": 0, "color": "#6366f1"}, ...]
        """
        cards = ""
        for cat in categories:
            color = cat.get("color", "#6b7280")
            denom = max(cat["total"] - cat.get("na", 0), 1)
            pass_rate = cat["pass"] / denom * 100
            cards += (
                f'<div class="cat-card" style="border-left:4px solid {color}">'
                f'<div class="cat-header">{cat["id"]} {cat["name"]}</div>'
                f'<div class="cat-count">{cat["pass"]}/{cat["total"]} 通过</div>'
                f'<div class="cat-bar"><div class="cat-bar-fill" style="width:{pass_rate:.0f}%;background:{color}"></div></div>'
                f'<div class="cat-metrics">✅{cat["pass"]} ⚠️{cat.get("warn", 0)} ❌{cat.get("fail", 0)} —{cat.get("na", 0)}</div>'
                f"</div>"
            )
        self._sections.append(f'<div class="cat-grid">{cards}</div>')
        return self

    # ------------------------------------------------------------------
    # Chart.js: Bar chart
    # ------------------------------------------------------------------

    def add_chartjs_bar(
        self,
        chart_id: str,
        title: str,
        labels: list[str],
        datasets: list[dict],
        horizontal: bool = False,
        height: str = "300px",
    ) -> HTMLReport:
        """Add a Chart.js bar chart.

        datasets: [{"label": "实测Sharpe", "data": [...], "backgroundColor": [...]}, ...]
        """
        chart_config = {
            "type": "bar",
            "data": {"labels": labels, "datasets": datasets},
            "options": {
                "responsive": True,
                "maintainAspectRatio": False,
                "indexAxis": "y" if horizontal else "x",
                "plugins": {
                    "legend": {"position": "top", "labels": {"font": {"size": 11}}},
                },
                "scales": {
                    "x": {"grid": {"color": "#e2e8f0"}},
                    "y": {"grid": {"display": False}},
                },
            },
        }
        self._chart_data.append(
            {
                "id": chart_id,
                "config": chart_config,
                "title": title,
                "height": height,
            }
        )
        return self

    # ------------------------------------------------------------------
    # Chart.js: Pie/Doughnut chart
    # ------------------------------------------------------------------

    def add_chartjs_pie(
        self,
        chart_id: str,
        title: str,
        labels: list[str],
        values: list[float],
        colors: list[str],
        doughnut: bool = True,
        height: str = "300px",
    ) -> HTMLReport:
        chart_config = {
            "type": "doughnut" if doughnut else "pie",
            "data": {
                "labels": labels,
                "datasets": [{"data": values, "backgroundColor": colors}],
            },
            "options": {
                "responsive": True,
                "maintainAspectRatio": False,
                "plugins": {
                    "legend": {"position": "bottom", "labels": {"font": {"size": 11}}},
                },
            },
        }
        self._chart_data.append(
            {
                "id": chart_id,
                "config": chart_config,
                "title": title,
                "height": height,
            }
        )
        return self

    # ------------------------------------------------------------------
    # Chart.js: Scatter chart
    # ------------------------------------------------------------------

    def add_chartjs_scatter(
        self,
        chart_id: str,
        title: str,
        scatter_data: list[dict],
        x_label: str = "X",
        y_label: str = "Y",
        show_trend: bool = True,
        height: str = "350px",
    ) -> HTMLReport:
        """Add a scatter chart.

        scatter_data: [{"x": 0.8, "y": 0.75, "label": "策略名", "color": "#16a34a"}, ...]
        """
        datasets = [
            {
                "label": title,
                "data": [{"x": d["x"], "y": d["y"]} for d in scatter_data],
                "backgroundColor": [d.get("color", "#16a34a") for d in scatter_data],
                "pointRadius": 6,
                "type": "scatter",
            }
        ]
        if show_trend:
            # y=x reference line
            xs = [d["x"] for d in scatter_data if d.get("x") is not None]
            if xs:
                min_x, max_x = min(xs), max(xs)
                datasets.append(
                    {
                        "label": "y=x",
                        "data": [{"x": min_x, "y": min_x}, {"x": max_x, "y": max_x}],
                        "type": "line",
                        "borderColor": "#94a3b8",
                        "borderDash": [5, 5],
                        "pointRadius": 0,
                        "showLine": True,
                    }
                )
        chart_config = {
            "type": "scatter",
            "data": {"datasets": datasets},
            "options": {
                "responsive": True,
                "maintainAspectRatio": False,
                "plugins": {
                    "legend": {"position": "top", "labels": {"font": {"size": 11}}},
                    "tooltip": {
                        "callbacks": {
                            "label": (
                                "function(ctx) {"
                                "  var data = ctx.dataset.data[ctx.dataIndex];"
                                "  var label = "
                                + json.dumps([d.get("label", "") for d in scatter_data])
                                + ";"
                                "  return label[ctx.dataIndex] + ' (' + data.x.toFixed(3) + ', ' + data.y.toFixed(3) + ')';"
                                "}"
                            ),
                        },
                    },
                },
                "scales": {
                    "x": {
                        "title": {"display": True, "text": x_label},
                        "grid": {"color": "#e2e8f0"},
                    },
                    "y": {
                        "title": {"display": True, "text": y_label},
                        "grid": {"color": "#e2e8f0"},
                    },
                },
            },
        }
        self._chart_data.append(
            {
                "id": chart_id,
                "config": chart_config,
                "title": title,
                "height": height,
            }
        )
        return self

    # ------------------------------------------------------------------
    # Chart.js: Line chart
    # ------------------------------------------------------------------

    def add_chartjs_line(
        self,
        chart_id: str,
        title: str,
        labels: list[str],
        datasets: list[dict],
        height: str = "300px",
    ) -> HTMLReport:
        """Add a line chart (e.g., equity curve, IC timeseries)."""
        chart_config = {
            "type": "line",
            "data": {"labels": labels, "datasets": datasets},
            "options": {
                "responsive": True,
                "maintainAspectRatio": False,
                "plugins": {
                    "legend": {"position": "top", "labels": {"font": {"size": 11}}},
                },
                "scales": {
                    "x": {"grid": {"display": False}},
                    "y": {"grid": {"color": "#e2e8f0"}},
                },
                "elements": {"point": {"radius": 0}},
            },
        }
        self._chart_data.append(
            {
                "id": chart_id,
                "config": chart_config,
                "title": title,
                "height": height,
            }
        )
        return self

    # ------------------------------------------------------------------
    # HTML table
    # ------------------------------------------------------------------

    def add_table(
        self,
        title: str,
        headers: list[str],
        rows: list[list[str]],
        column_styles: list[str] | None = None,
    ) -> HTMLReport:
        """Add an HTML table section."""
        header_cells = "".join(f"<th>{h}</th>" for h in headers)
        body_rows = ""
        for row in rows:
            cells = "".join(
                f'<td class="{column_styles[i] if column_styles else ""}">{c}</td>'
                for i, c in enumerate(row)
            )
            body_rows += f"<tr>{cells}</tr>"
        table = (
            f'<div class="table-wrap">'
            f'<h2 class="section-title">{title}</h2>'
            f"<table><thead><tr>{header_cells}</tr></thead>"
            f"<tbody>{body_rows}</tbody></table></div>"
        )
        self._sections.append(table)
        return self

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------

    def add_legend(self, items: list[dict]) -> HTMLReport:
        """Add a legend bar.
        items: [{"color": "#16a34a", "label": "通过", "border": "#86efac"}, ...]
        """
        legend_items = "".join(
            f'<span class="legend-item">'
            f'<span class="legend-dot" style="background:{it["color"]};'
            f'border:1px solid {it.get("border", it["color"])};"></span>'
            f" {it['label']}</span>"
            for it in items
        )
        self._sections.append(f'<div class="legend">{legend_items}</div>')
        return self

    # ------------------------------------------------------------------
    # Custom HTML
    # ------------------------------------------------------------------

    def add_html(self, html: str) -> HTMLReport:
        self._sections.append(html)
        return self

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Render the complete HTML document."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Build chart canvases and init scripts
        chart_canvases = ""
        chart_scripts = ""
        for cd in self._chart_data:
            chart_canvases += (
                f'<div class="chart-box">'
                f"<h3>{cd['title']}</h3>"
                f'<div style="height:{cd["height"]};">'
                f'<canvas id="{cd["id"]}"></canvas></div></div>'
            )
            chart_scripts += (
                f'new Chart(document.getElementById("{cd["id"]}"), '
                f"{json.dumps(cd['config'], ensure_ascii=False)});\n"
            )

        sections_html = "\n".join(self._sections)
        chart_section = ""
        if self._chart_data:
            chart_section = f'<div class="charts">{chart_canvases}</div>'

        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{self.title}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:#f8fafc; color:#1e293b; }}
.header {{ background:linear-gradient(135deg,#1e293b,#334155); color:white; padding:32px 40px; }}
.header h1 {{ font-size:24px; font-weight:600; }}
.header .sub {{ font-size:14px; color:#94a3b8; margin-top:6px; }}
.summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:16px; padding:24px 40px; }}
.summary-card {{ background:white; padding:20px; border-radius:10px; box-shadow:0 1px 3px rgba(0,0,0,0.08); text-align:center; }}
.summary-card .num {{ font-size:28px; font-weight:700; }}
.summary-card .label {{ font-size:13px; color:#64748b; margin-top:4px; }}
.cat-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; padding:0 40px 24px; }}
.cat-card {{ background:white; padding:16px; border-radius:8px; box-shadow:0 1px 3px rgba(0,0,0,0.06); }}
.cat-header {{ font-size:14px; font-weight:600; margin-bottom:6px; }}
.cat-count {{ font-size:22px; font-weight:700; }}
.cat-bar {{ height:6px; background:#e2e8f0; border-radius:3px; margin:8px 0; }}
.cat-bar-fill {{ height:6px; border-radius:3px; }}
.cat-metrics {{ font-size:12px; color:#64748b; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(500px,1fr)); gap:20px; padding:0 40px 24px; }}
.chart-box {{ background:white; padding:20px; border-radius:10px; box-shadow:0 1px 3px rgba(0,0,0,0.08); }}
.chart-box h3 {{ font-size:15px; margin-bottom:12px; color:#475569; }}
.section-title {{ font-size:16px; font-weight:600; color:#1e293b; padding:20px 40px 12px; }}
.table-wrap {{ padding:0 40px 40px; overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; background:white; border-radius:10px; overflow:hidden; box-shadow:0 1px 3px rgba(0,0,0,0.08); font-size:13px; }}
th {{ background:#f1f5f9; color:#475569; font-weight:600; padding:12px 10px; text-align:left; white-space:nowrap; }}
td {{ padding:10px; border-bottom:1px solid #f1f5f9; }}
tr:hover {{ background:#f8fafc; }}
.legend {{ padding:0 40px 24px; display:flex; gap:20px; font-size:13px; flex-wrap:wrap; }}
.legend-item {{ display:flex; align-items:center; gap:6px; }}
.legend-dot {{ width:12px; height:12px; border-radius:3px; }}
.footer {{ text-align:center; color:#94a3b8; font-size:12px; padding:24px; }}
</style>
</head>
<body>
<div class="header">
  <h1>{self.title}</h1>
  <div class="sub">{self.subtitle}</div>
</div>
{sections_html}
{chart_section}
<div class="footer">{self.brand} — Generated at {timestamp}</div>
<script>
{chart_scripts}
</script>
</body>
</html>"""

    def save(self, path: str | Path) -> Path:
        """Render and save the HTML report to a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(), encoding="utf-8")
        return path
