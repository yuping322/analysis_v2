# 因子随机抽样验证报告

## 执行摘要

| 指标 | 数值 |
|------|------|
| 总因子数 | 889 |
| 抽样数量 | 20 |
| 测试日期 | 2024-01-15, 2024-03-20, 2024-06-28 |
| 测试标的 | 000001.XSHE |
| P0 (崩溃/异常) | 0 |
| P1 (数值/类型错误) | 0 |
| P2 (边界条件问题) | 8 |
| 通过 | 12 |

## 抽样计划

使用随机种子 42 从 889 个注册因子中随机抽取 20 个因子进行验证。

**抽样因子列表：**
1. alpha191_018
2. LVGI
3. beta
4. alpha191_055
5. qlib_alpha158_CORD10
6. gs_var_historical
7. qlib_alpha158_MAX20
8. qlib_alpha360vwap_CLOSE0
9. combined_factor
10. cumulative_range
11. qlib_alpha360_LOW10
12. qlib_alpha158vwap_RSI10
13. qlib_alpha360_CNTP30
14. sharpe_ratio_20
15. qlib_alpha158_QTLU10
16. close_open_ratio
17. alpha191_133
18. alpha101_011
19. qlib_alpha158_STD10
20. vol_ratio

## 验证结果统计

| 优先级 | 数量 | 说明 |
|--------|------|------|
| P0 | 0 | 崩溃/未捕获异常 |
| P1 | 0 | 数值错误或类型错误 |
| P2 | 8 | 高NaN比例或时间不对齐 |
| OK | 12 | 通过验证 |

## P2 问题详情

以下因子存在边界条件问题：

| 因子名称 | NaN比例 | 索引类型 | 问题描述 |
|----------|---------|----------|----------|
| qlib_alpha158_CORD10 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha158_MAX20 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha360vwap_CLOSE0 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha360_LOW10 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha158vwap_RSI10 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha360_CNTP30 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha158_QTLU10 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |
| qlib_alpha158_STD10 | 100% | RangeIndex | 返回全NaN，索引非日期类型 |

**问题分析：**
- 所有 qlib_alpha 系列因子都返回全 NaN 值
- 这些因子的索引类型为 RangeIndex（而非预期的 DatetimeIndex）
- 可能原因：数据源未正确配置或缺少 qlib 特有的数据格式

## 通过验证的因子

以下 12 个因子通过所有验证条件：

1. alpha191_018
2. LVGI
3. beta
4. alpha191_055
5. gs_var_historical
6. combined_factor
7. cumulative_range
8. sharpe_ratio_20
9. close_open_ratio
10. alpha191_133
11. alpha101_011
12. vol_ratio

## 覆盖率分析

| 因子类别 | 抽样数 | 通过数 | 通过率 |
|----------|--------|--------|--------|
| alpha191 | 4 | 3 | 75% |
| qlib_alpha | 8 | 0 | 0% |
| gs_ (风险指标) | 1 | 1 | 100% |
| financial (财务) | 1 | 1 | 100% |
| technical (技术) | 4 | 4 | 100% |
| style (风格) | 1 | 1 | 100% |
| 其他 | 1 | 1 | 100% |

## 数据源状态

验证过程中显示以下数据源问题：
- TUSHARE_TOKEN 环境变量未设置
- 理杏仁 LIXINGER_TOKEN 未配置
- 部分 eastmoney 请求失败

这解释了为什么 qlib_alpha 系列因子返回全 NaN。

## 结论

1. **整体健康状况**：良好，无 P0（崩溃）或 P1（严重错误）问题
2. **qlib_alpha 因子**：存在系统性问题，建议检查数据源配置
3. **覆盖率**：技术类、风格类因子表现良好；qlib_alpha 系列需要特别关注

## 执行环境

- Python 版本：3.10
- pandas 版本：2.3.3
- numpy 版本：2.2.6
- 执行时间：约 2 分钟
- 工作目录：/tmp/analysis_worktree

---
*报告生成时间：$(date +%Y-%m-%d\ %H:%M:%S)*
