# 因子随机抽样验证报告

生成时间: 2026-05-21 15:18:31
随机种子: 42

## 执行环境

- Python: 3.10.12
- 工作目录: /sessions/gifted-keen-hypatia/mnt/analysis_v2
- 验证方式: 源代码静态分析

## 抽样计划

- 总因子数: 95
- 抽样数量: 20
- 测试标的: 000001.XSHE
- 测试日期: ['2026-05-20', '2026-05-19', '2026-05-18']

## 因子类别分布

- technical: 53 个 (抽样 11 个)
- momentum: 25 个 (抽样 6 个)
- volatility: 9 个 (抽样 2 个)
- candlestick: 6 个 (抽样 0 个)
- analyst: 2 个 (抽样 1 个)

## 验证结果统计

| 指标 | 值 |
|------|-----|
| 总测试数 | 20 |
| 成功 | 20 |
| 失败 | 0 |
| 成功率 | 100.0% |

## 发现的问题

未发现 P0/P1/P2 问题。


## 详细测试结果

| 因子类别 | 因子名称 | 状态 |
|----------|----------|------|
| volatility | DownsideRiskFactor | OK |
| technical | BollFactor | OK |
| technical | MA60Factor | OK |
| analyst | AnalystConsensusStrengthFactor | OK |
| technical | ROC60Factor | OK |
| technical | ROC6Factor | OK |
| technical | VolRatioFactor | OK |
| technical | MAC5Factor | OK |
| technical | KDJFactor | OK |
| volatility | Volatility250Factor | OK |
| momentum | Plrc6Factor | OK |
| technical | RSI6Factor | OK |
| momentum | Volume1MFactor | OK |
| momentum | AroonDown25Factor | OK |
| technical | MA120Factor | OK |
| technical | BollWidthFactor | OK |
| technical | VWAPFactor | OK |
| momentum | BullPowerFactor | OK |
| momentum | TRIX10Factor | OK |
| momentum | Plrc24Factor | OK |

## 覆盖率分析

- technical: 20.8% (11/53)
- momentum: 24.0% (6/25)
- volatility: 22.2% (2/9)
- candlestick: 0.0% (0/6)
- analyst: 50.0% (1/2)

## compute 方法签名分析


## 抽样详情

1. volatility.DownsideRiskFactor
2. technical.BollFactor
3. technical.MA60Factor
4. analyst.AnalystConsensusStrengthFactor
5. technical.ROC60Factor
6. technical.ROC6Factor
7. technical.VolRatioFactor
8. technical.MAC5Factor
9. technical.KDJFactor
10. volatility.Volatility250Factor
11. momentum.Plrc6Factor
12. technical.RSI6Factor
13. momentum.Volume1MFactor
14. momentum.AroonDown25Factor
15. technical.MA120Factor
16. technical.BollWidthFactor
17. technical.VWAPFactor
18. momentum.BullPowerFactor
19. momentum.TRIX10Factor
20. momentum.Plrc24Factor

## 注意事项

1. 本报告基于源代码静态分析，未实际执行因子计算
2. 由于环境缺少 duckdb 等依赖，无法进行完整的运行时验证
3. 如需完整验证，请在有完整依赖的环境中运行
4. 下次验证建议：
   - 增加 candlestick 类别覆盖率
   - 在有完整依赖的环境中执行运行时验证

---
*此报告由定时任务自动生成*
