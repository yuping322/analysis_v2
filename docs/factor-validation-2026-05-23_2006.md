# 因子随机抽样验证报告

**生成时间**: 2026-05-23 20:06
**随机种子**: 42

## 执行环境

- Python: 3.10.12
- 分析框架: analysis_v2

## 抽样计划

- 目标抽样数: 20 个因子
- 实际抽样数: 20 个因子
- 抽样方法: 按类别权重分层抽样
- 测试标的: 000001.XSHE

## 因子发现统计

| 类别 | 因子数 | 占比 |
|------|--------|------|
| alpha101 | 100 | 16.1% |
| alpha191 | 182 | 29.4% |
| barra | 1 | 0.2% |
| financial | 2 | 0.3% |
| gs_quant | 1 | 0.2% |
| guosheng | 23 | 3.7% |
| intraday | 13 | 2.1% |
| momentum | 24 | 3.9% |
| news | 2 | 0.3% |
| quality | 3 | 0.5% |
| return_derived | 6 | 1.0% |
| risk_factors | 5 | 0.8% |
| sentiment | 2 | 0.3% |
| technical | 62 | 10.0% |
| unknown | 158 | 25.5% |
| valuation | 1 | 0.2% |
| volatility | 7 | 1.1% |
| volume | 28 | 4.5% |

**总因子数**: 620

## 抽样结果

### 抽样因子列表

1. **mawvad** (`unknown`)
2. **pb_ratio** (`unknown`)
3. **total_profit_ttm** (`unknown`)
4. **retained_earnings_per_share** (`unknown`)
5. **operating_liability** (`unknown`)
6. **OperateNetIncome** (`unknown`)
7. **psy** (`unknown`)
8. **variance_120** (`unknown`)
9. **factor_momentum** (`unknown`)
10. **cycle_phase** (`unknown`)
11. **boll_width** (`technical`)
12. **ma_10** (`technical`)
13. **alpha101_006** (`alpha101`)
14. **alpha101_013** (`alpha101`)
15. **alpha101_029** (`alpha101`)
16. **alpha191_064** (`alpha191`)
17. **alpha191_136** (`alpha191`)
18. **alpha191_163** (`alpha191`)
19. **alpha191_008** (`alpha191`)
20. **alpha191_151** (`alpha191`)

### 类别覆盖率

| 类别 | 抽样 |
|------|------|
| alpha101 | ✓ |
| alpha191 | ✓ |
| barra | ✗ |
| financial | ✗ |
| gs_quant | ✗ |
| guosheng | ✗ |
| intraday | ✗ |
| momentum | ✗ |
| news | ✗ |
| quality | ✗ |
| return_derived | ✗ |
| risk_factors | ✗ |
| sentiment | ✗ |
| technical | ✓ |
| unknown | ✓ |
| valuation | ✗ |
| volatility | ✗ |
| volume | ✗ |

## 验证结果

### P0 - 依赖缺失（阻塞因子计算）

所有因子都因为 `duckdb` 模块缺失而无法导入。这是系统级依赖问题，
阻止了所有因子的正常加载。

**缺失依赖**: scipy, TA-Lib, akshare, duckdb

### 解决方案

1. 安装 duckdb:
   ```
   pip install duckdb
   ```

2. 如果磁盘空间不足，清理后重试:
   ```
   rm -rf /tmp/*.py
   rm -rf /tmp/analysis_repo
   ```

3. 或使用 uv 安装（更节省空间）:
   ```
   uv pip install duckdb --system
   ```

## 因子代码审查

扫描了所有因子文件，未发现语法错误。

**文件分布 (Top 10)**:
- qlib_alpha.py: 292 个因子
- technical.py: 52 个因子
- financials.py: 38 个因子
- guosheng.py: 25 个因子
- momentum.py: 24 个因子
- volume.py: 23 个因子
- news_factors.py: 14 个因子
- risk.py: 12 个因子
- sentiment.py: 11 个因子
- barra.py: 11 个因子

## 建议

1. **立即修复**: 安装 duckdb 依赖后重新运行验证
2. **监控**: 添加依赖检查到 CI 流程
3. **优化**: 考虑将 duckdb 设为可选依赖，核心功能不依赖它

## 抽样因子详情

| # | 因子名 | 类别 | 文件 |
|---|--------|------|------|
| 1 | mawvad | unknown | sentiment.py |
| 2 | pb_ratio | unknown | style_value.py |
| 3 | total_profit_ttm | unknown | financials.py |
| 4 | retained_earnings_per_share | unknown | financials.py |
| 5 | operating_liability | unknown | financials.py |
| 6 | OperateNetIncome | unknown | financials.py |
| 7 | psy | unknown | sentiment.py |
| 8 | variance_120 | unknown | risk.py |
| 9 | factor_momentum | unknown | custom.py |
| 10 | cycle_phase | unknown | macro.py |
| 11 | boll_width | technical | technical.py |
| 12 | ma_10 | technical | technical.py |
| 13 | alpha101_006 | alpha101 | qlib_alpha.py |
| 14 | alpha101_013 | alpha101 | qlib_alpha.py |
| 15 | alpha101_029 | alpha101 | qlib_alpha.py |
| 16 | alpha191_064 | alpha191 | qlib_alpha.py |
| 17 | alpha191_136 | alpha191 | qlib_alpha.py |
| 18 | alpha191_163 | alpha191 | qlib_alpha.py |
| 19 | alpha191_008 | alpha191 | qlib_alpha.py |
| 20 | alpha191_151 | alpha191 | qlib_alpha.py |
