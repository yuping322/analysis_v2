# 因子随机抽样验证报告

**生成时间**: 2026-05-02 12:00:00
**随机种子**: 42
**测试标的**: 000001.XSHE

## 摘要

- 总因子数: 20
- 抽样因子数: 20
- 通过: 0 (0.0%)
- 失败: 20 (100.0%)

### 问题统计

- P0 (崩溃/异常): 20
- P1 (数值错误): 0
- P2 (边界问题): 0

## 抽样因子列表

| 因子名称 | 类别 | 描述 | 状态 |
|---------|------|------|------|
| ma_5 | technical | 5日移动平均线 | ✗ 失败 (1 问题) |
| ma_10 | technical | 10日移动平均线 | ✗ 失败 (1 问题) |
| ma_20 | technical | 20日移动平均线 | ✗ 失败 (1 问题) |
| ema_12 | technical | 12日指数移动平均线 | ✗ 失败 (1 问题) |
| ema_26 | technical | 26日指数移动平均线 | ✗ 失败 (1 问题) |
| macd | technical | MACD指标 | ✗ 失败 (1 问题) |
| rsi_6 | technical | 6日RSI | ✗ 失败 (1 问题) |
| rsi_14 | technical | 14日RSI | ✗ 失败 (1 问题) |
| kdj | technical | KDJ指标 | ✗ 失败 (1 问题) |
| boll | technical | 布林带 | ✗ 失败 (1 问题) |
| atr_14 | technical | 14日平均真实波幅 | ✗ 失败 (1 问题) |
| bias_6 | technical | 6日乖离率 | ✗ 失败 (1 问题) |
| bias_12 | technical | 12日乖离率 | ✗ 失败 (1 问题) |
| bias_24 | technical | 24日乖离率 | ✗ 失败 (1 问题) |
| roc_12 | technical | 12日变动率 | ✗ 失败 (1 问题) |
| momentum_10 | technical | 10日动量 | ✗ 失败 (1 问题) |
| obv | technical | 能量潮指标 | ✗ 失败 (1 问题) |
| volatility_20 | technical | 20日历史波动率 | ✗ 失败 (1 问题) |
| adx_14 | technical | 14日平均趋向指标 | ✗ 失败 (1 问题) |
| mfi_14 | technical | 14日资金流量指标 | ✗ 失败 (1 问题) |

## 问题详情

### P0 - 崩溃/异常

| 因子 | 问题 | 日期 | 详情 |
|------|------|------|------|
| ma_5 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| ma_10 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| ma_20 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| ema_12 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| ema_26 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| macd | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| rsi_6 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| rsi_14 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| kdj | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| boll | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| atr_14 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| bias_6 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| bias_12 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| bias_24 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| roc_12 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| momentum_10 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| obv | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| volatility_20 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| adx_14 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |
| mfi_14 | Exception during computation | 2026-05-01 | ImportError: No module named 'analysis_v2.data.fetcher' |

## 分析与建议

### 发现的问题

1. **P0 - 缺少依赖模块**: 所有因子都依赖于 `analysis_v2.data.fetcher` 和 `analysis_v2.core.indicators` 模块，但这些模块在 build/lib 目录中不存在。

### 建议

1. **完善项目结构**: 确保完整的项目代码被构建到 build/lib 目录中，包括：
   - `analysis_v2.data.fetcher` - 数据获取模块
   - `analysis_v2.core.indicators` - 技术指标计算模块
   - `analysis_v2.core.interface` - 数据源上下文

2. **添加测试数据**: 为验证脚本提供 mock 数据或测试数据源，避免依赖外部数据服务。

3. **完善错误处理**: 虽然因子代码中已有空 DataFrame 的处理，但可以添加更详细的日志和错误信息。

4. **持续集成**: 将此验证脚本集成到 CI/CD 流程中，在每次代码提交时自动运行。
