# 因子随机抽样验证报告

**生成时间**: 2026-05-02 04:07:32
**随机种子**: 42
**测试标的**: 000001.XSHE

## 摘要

- 总因子数: 889
- 抽样因子数: 20
- 通过: 18 (90.0%)
- 失败: 2 (10.0%)

### 问题统计

- P0 (崩溃/异常): 0
- P1 (数值错误): 0
- P2 (边界问题): 6

## 抽样因子列表

| 因子名称 | 类别 | 状态 |
| -------- | ---- | ---- |
| emac_20 | technical | ✓ 通过 |
| ema_26 | technical | ✓ 通过 |
| ma_10 | technical | ✓ 通过 |
| boll_up | technical | ✓ 通过 |
| average_share_turnover_annual | technical | ✗ 失败 (3 问题) |
| aroon_down | technical | ✓ 通过 |
| macd | technical | ✓ 通过 |
| ema_12 | technical | ✓ 通过 |
| bias_6 | technical | ✓ 通过 |
| ema_5 | technical | ✓ 通过 |
| roc_20 | technical | ✓ 通过 |
| ma_20 | technical | ✓ 通过 |
| emac_120 | technical | ✓ 通过 |
| bias_12 | technical | ✓ 通过 |
| momentum_10 | technical | ✓ 通过 |
| emac_60 | technical | ✓ 通过 |
| share_turnover_monthly | technical | ✗ 失败 (3 问题) |
| atr_6 | technical | ✓ 通过 |
| ma_5 | technical | ✓ 通过 |
| emac_26 | technical | ✓ 通过 |

## 问题详情

### P2 - 边界问题

| 因子 | 问题 | 日期 | 详情 |
| ---- | ---- | ---- | ---- |
| average_share_turnover_annual | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| average_share_turnover_annual | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| average_share_turnover_annual | Index not datetime type | 2026-03-03 | Index dtype: int64 |
| share_turnover_monthly | Index not datetime type | 2026-05-02 | Index dtype: int64 |
| share_turnover_monthly | Index not datetime type | 2026-04-02 | Index dtype: int64 |
| share_turnover_monthly | Index not datetime type | 2026-03-03 | Index dtype: int64 |
