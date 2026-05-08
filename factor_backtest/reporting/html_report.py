"""
HTML 交互报告生成
生成包含所有指标和图表的独立 HTML 文件
"""
from pathlib import Path
from typing import Dict, List, Optional
import base64
from datetime import datetime


class HTMLReporter:
    """生成 HTML 回测报告"""
    
    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate(
        self,
        metrics: Dict[str, Dict],
        image_paths: List[Path],
        title: str = "Backtest Report",
        filename: str = "report.html",
    ) -> Path:
        """
        生成 HTML 报告
        
        Parameters
        ----------
        metrics : Dict[str, Dict]
            各策略绩效指标
        image_paths : List[Path]
            图表文件路径
        title : str
            报告标题
        filename : str
            输出文件名
            
        Returns
        -------
        Path
            生成的 HTML 文件路径
        """
        # 构建指标表格
        metrics_table = self._build_metrics_table(metrics)
        
        # 构建图片展示区
        images_html = self._build_images_section(image_paths)
        
        html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: #f5f5f5;
            color: #333;
            line-height: 1.6;
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            padding: 30px;
        }}
        h1 {{
            text-align: center;
            color: #2c3e50;
            margin-bottom: 10px;
            font-size: 28px;
        }}
        .subtitle {{
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 30px;
            font-size: 14px;
        }}
        .metrics-section {{
            margin-bottom: 40px;
        }}
        .metrics-section h2 {{
            color: #34495e;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #3498db;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 20px;
            font-size: 13px;
        }}
        th {{
            background: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #ecf0f1;
        }}
        tr:hover {{ background: #f8f9fa; }}
        .positive {{ color: #27ae60; font-weight: 600; }}
        .negative {{ color: #e74c3c; font-weight: 600; }}
        .neutral {{ color: #7f8c8d; }}
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .chart-item {{
            background: #fafafa;
            border-radius: 6px;
            padding: 15px;
            text-align: center;
        }}
        .chart-item img {{
            max-width: 100%;
            height: auto;
            border-radius: 4px;
        }}
        .chart-item h3 {{
            margin-bottom: 10px;
            color: #2c3e50;
            font-size: 14px;
        }}
        .summary {{
            background: #ecf0f1;
            padding: 20px;
            border-radius: 6px;
            margin-bottom: 30px;
        }}
        .summary-item {{
            display: inline-block;
            margin-right: 30px;
            margin-bottom: 10px;
        }}
        .summary-label {{
            font-size: 12px;
            color: #7f8c8d;
        }}
        .summary-value {{
            font-size: 18px;
            font-weight: 700;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{title}</h1>
        <p class="subtitle">生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        
        <div class="metrics-section">
            <h2>绩效指标对比</h2>
            {metrics_table}
        </div>
        
        <div class="metrics-section">
            <h2>图表分析</h2>
            {images_html}
        </div>
    </div>
</body>
</html>
"""
        
        output_path = self.output_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        
        return output_path
    
    def _build_metrics_table(self, metrics: Dict[str, Dict]) -> str:
        """构建指标对比表格"""
        if not metrics:
            return "<p>无数据</p>"
        
        labels = list(metrics.keys())
        
        # 指标定义：（列名，显示名，格式化函数，样式类）
        metric_defs = [
            ("total_return", "总收益", lambda x: f"{x:+.2%}", lambda x: "positive" if x > 0 else "negative"),
            ("annual_return", "年化收益", lambda x: f"{x:+.2%}", lambda x: "positive" if x > 0 else "negative"),
            ("sharpe", "Sharpe", lambda x: f"{x:.2f}", lambda x: "positive" if x > 1 else "neutral"),
            ("sortino", "Sortino", lambda x: f"{x:.2f}", lambda x: "positive" if x > 1 else "neutral"),
            ("max_drawdown", "最大回撤", lambda x: f"{x:.2%}", lambda x: "negative"),
            ("volatility", "波动率", lambda x: f"{x:.2%}", lambda x: "neutral"),
            ("calmar", "Calmar", lambda x: f"{x:.2f}", lambda x: "positive" if x > 1 else "neutral"),
            ("win_rate", "胜率", lambda x: f"{x:.1%}", lambda x: "positive" if x > 0.5 else "neutral"),
            ("profit_factor", "盈亏比", lambda x: f"{x:.2f}", lambda x: "positive" if x > 1 else "neutral"),
            ("trades", "交易次数", lambda x: f"{x}", lambda x: "neutral"),
            ("beta", "Beta", lambda x: f"{x:.2f}", lambda x: "neutral"),
            ("alpha", "Alpha", lambda x: f"{x:+.2%}", lambda x: "positive" if x > 0 else "negative"),
            ("info_ratio", "信息比率", lambda x: f"{x:.2f}", lambda x: "positive" if x > 0.5 else "neutral"),
        ]
        
        html = "<table>"
        html += "<tr><th>指标</th>" + "".join(f"<th>{label}</th>" for label in labels) + "</tr>"
        
        for key, name, fmt, style_fn in metric_defs:
            html += f"<tr><td><strong>{name}</strong></td>"
            for label in labels:
                value = metrics[label].get(key, 0)
                style_class = style_fn(value)
                html += f'<td class="{style_class}">{fmt(value)}</td>'
            html += "</tr>"
        
        html += "</table>"
        return html
    
    def _build_images_section(self, image_paths: List[Path]) -> str:
        """构建图片展示 HTML"""
        if not image_paths:
            return "<p>无图表</p>"
        
        # 将图片转为 base64 嵌入 HTML（独立文件，无需外部依赖）
        html = '<div class="chart-grid">'
        
        for path in image_paths:
            if not path.exists():
                continue
            
            try:
                with open(path, "rb") as f:
                    img_data = base64.b64encode(f.read()).decode()
                
                ext = path.suffix.lower().replace(".", "")
                if ext == "jpg":
                    ext = "jpeg"
                
                html += f'''
                <div class="chart-item">
                    <h3>{path.stem}</h3>
                    <img src="data:image/{ext};base64,{img_data}" alt="{path.stem}">
                </div>
                '''
            except Exception:
                continue
        
        html += "</div>"
        return html
