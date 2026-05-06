# 分析流程示例

这个目录包含了完整的量化分析工作流程示例。

## 主要文件

- `complete_workflow.py` - 完整分析流程，包括：
  1. 数据获取与准备
  2. 因子计算
  3. 因子评估
  4. 回测
  5. 组合优化
  6. 风控分析
  7. 可视化与报告

- `mining_demo.py` - 研究挖掘完整示例（✨ 新），包括：
  1. 冠军因子注册表使用
  2. FactorAPI 因子库访问
  3. 简单因子挖掘工作流程
  4. 因子去重示例
  5. 结果可视化数据准备

- `integration_demo.py` - 集成模块演示

- `read_factors.py` - 因子读取示例

- `custom_factor_example.py` - 自定义因子示例

## 使用方法

### 运行完整流程

```bash
python examples/complete_workflow.py
```

这将：
1. 生成或获取市场数据
2. 计算技术因子
3. 评估因子表现
4. 运行回测
5. 优化组合
6. 分析风险
7. 生成报告和可视化图表

### 输出文件

运行后将在 `demo_output/` 目录下生成：
- `equity_curve.png` - 策略净值曲线
- `drawdown.png` - 回撤曲线
- `report.md` - Markdown 格式的分析报告
- `summary.json` - JSON 格式的结果总结

## 主要功能说明

### 1. 因子计算

支持多种方式计算因子：
- 使用技术指标函数（ma, rsi, macd 等）
- 使用公式编译器（如 "SMA(CLOSE, 5)"）
- 使用 FactorAPI 查询预定义因子

### 2. 因子评估

计算因子的：
- IC (信息系数)
- IC_IR (IC 信息比率)
- IC 正相关占比

### 3. 回测引擎

支持：
- 单因子回测
- 多因子组合回测
- 滚动窗口分析

### 4. 组合优化

支持多种优化方法：
- 等权组合
- 波动率倒数权重
- 风险平价

### 5. 风控分析

计算：
- 波动率
- VaR (风险价值)
- 最大回撤
- 回撤持续时间

## 其他示例

### 读取因子

```bash
python examples/read_factors.py --help
```

### 集成演示

```bash
python examples/integration_demo.py
```

### 自定义因子

```bash
python examples/custom_factor_example.py
```

### 研究挖掘

```bash
python examples/mining_demo.py
```

这将演示：
1. 冠军因子管理（ChampionRegistry）
2. FactorAPI 访问完整因子库（1000+ 因子）
3. 模拟因子挖掘工作流程
4. 基于相关性的因子去重
5. 回测结果数据准备与输出

输出：
- `mining_results_example.json` - 挖掘结果示例

## 相关测试

项目还包含了完整的测试套件，可通过 `pytest` 运行。
