# Factor Backtest Framework

通用选股因子回测框架。支持等权买入、多参数网格搜索、完整的绩效指标和报告生成。

## 特性

- **简单配置**：只需提供信号 CSV 目录和收盘价矩阵
- **等权买入**：自动将可用资金平均分配给当日信号股
- **费用模拟**：包含佣金（0.03%）和印花税（0.1%）
- **网格搜索**：同时测试多组持仓天数和入场偏移
- **完整报告**：PNG 图表 + HTML 交互报告 + Excel 表格
- **逐日跟踪**：每日计算持仓市值，净值曲线真实反映波动

## 安装

```bash
# 依赖
pip install pandas numpy matplotlib openpyxl
```

## 快速开始

### 1. 准备数据

**信号文件**：按日期分文件的 CSV

```
signals/
  signal_2025-11-22.csv
  signal_2025-11-23.csv
  signal_2025-11-24.csv
```

CSV 格式（列名可配置）：

```csv
股票代码,回购金额(亿)
000001,1.5
000002,0.8
600000,2.3
```

**价格数据**：收盘价矩阵（pandas DataFrame）

```python
import pandas as pd

# index=日期, columns=股票代码
close_prices = pd.DataFrame(
    {...},
    index=pd.date_range("2025-11-01", "2026-05-01", freq="B"),
    columns=["000001", "000002", "600000"]
)
```

### 2. 运行回测

```python
from factor_backtest import BacktestFramework

# 初始化
framework = BacktestFramework(
    signal_dir="./signals",
    close_prices=close_prices,
    holding_days=5,          # 持仓5天
    entry_offset=0,          # 信号日买入
    initial_capital=1_000_000,
    commission_rate=0.0003,  # 佣金 0.03%
    stamp_tax_rate=0.001,    # 印花税 0.1%
    symbol_col="股票代码",    # CSV 列名
)

# 运行回测
framework.run()

# 打印摘要
framework.print_summary()

# 生成报告（PNG + HTML + Excel）
framework.generate_reports(output_dir="./outputs")
```

### 3. 网格搜索

```python
# 测试多组参数
framework.run_grid(
    holding_days_list=[3, 5, 10, 20],
    entry_offsets=[0, 1],
)

framework.print_summary()
framework.generate_reports(output_dir="./outputs")
```

### 4. 带过滤的信号

```python
# 只取回购金额 Top 30% 的股票
framework = BacktestFramework(
    signal_dir="./signals",
    close_prices=close_prices,
    holding_days=5,
    symbol_col="股票代码",
    filter_col="回购金额(亿)",    # 过滤列
    filter_top_pct=0.3,          # Top 30%
)

framework.run()
```

## API 文档

### BacktestFramework

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `signal_dir` | str | - | 信号 CSV 目录 |
| `close_prices` | pd.DataFrame | - | 收盘价矩阵 |
| `holding_days` | int | 5 | 持仓天数 |
| `entry_offset` | int | 0 | 信号日后偏移几天买入 |
| `initial_capital` | float | 1e6 | 初始资金 |
| `commission_rate` | float | 0.0003 | 佣金率 |
| `stamp_tax_rate` | float | 0.001 | 印花税率 |
| `symbol_col` | str | "股票代码" | CSV 股票代码列名 |
| `filter_col` | str | None | 过滤列名 |
| `filter_min` | float | None | 过滤最小值 |
| `filter_top_pct` | float | None | 取前 N% |

### 方法

- `run()` - 单组参数回测
- `run_grid(holding_days_list, entry_offsets)` - 网格搜索
- `generate_reports(output_dir, prefix)` - 生成完整报告
- `get_metrics_table()` - 获取指标 DataFrame
- `print_summary()` - 打印摘要

### 报告输出

运行 `generate_reports()` 后生成：

```
outputs/
  equity_curves.png           # 净值曲线对比
  cumulative_returns.png      # 累计收益
  holdings.png                # 持仓数量
  monthly_distribution.png    # 月度收益分布
  metrics_comparison.png      # 指标对比
  drawdown_*.png              # 各策略回撤
  monthly_*.png               # 各策略月度收益
  report.html                 # HTML 交互报告
  report.xlsx                 # Excel 数据表格
```

## 文件结构

```
factor_backtest/
├── __init__.py
├── framework.py              # 高层 API
├── engine/
│   ├── __init__.py
│   ├── backtest_core.py      # 核心回测引擎
│   ├── signal_loader.py      # 信号加载器
│   └── portfolio.py          # 资金管理
├── metrics/
│   ├── __init__.py
│   └── performance.py        # 绩效指标
├── reporting/
│   ├── __init__.py
│   ├── charts.py             # PNG 图表
│   ├── html_report.py        # HTML 报告
│   └── excel_report.py       # Excel 报告
└── examples/
    └── run_repurchase_example.py
```

## 设计说明

### 可复用组件

| 组件 | 来源 | 复用度 |
|------|------|--------|
| 回测引擎 | `backtest_repurchase_grid.py` | 70% |
| 信号加载 | `backtest_repurchase.py` | 40% |
| 绩效指标 | `backtest_repurchase_grid.py` | 85% |
| 图表生成 | `backtest_repurchase_analysis.py` | 80% |

### 新增功能

- 通用信号加载器（支持任意列名）
- 独立的资金管理模块
- Sortino / Calmar 比率
- HTML 交互报告
- Excel 数据导出
- 高层 API 封装

## License

MIT
