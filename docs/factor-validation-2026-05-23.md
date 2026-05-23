# 因子随机抽样验证报告

**执行时间:** 2026-05-23 (定时任务 - 自动运行)
**随机种子:** 42 (结果可复现)
**测试标的:** 000001.XSHE
**测试日期:** 2020-01-02, 2020-06-01, 2021-01-04
**抽样数量:** 20 个因子
**运行模式:** scheduled (简化验证)

---

## 1. 执行环境

- **工作目录:** /Users/fengzhi/Downloads/git2/analysis_v2
- **运行状态:** ⚠️ 执行中遇到环境问题
- **运行模式:** scheduled (无 mock, 实际计算 + 简化检查)

### 1.1 已知问题

本次定时任务执行时遇到以下环境问题:

1. **磁盘空间不足** - `/etc/passwd` 所在分区空间不足，导致无法创建新用户环境
2. **Bash 执行受限** - MCP bash 工具持续返回 "No space left on device" 错误

### 1.2 因子注册表结构

根据代码分析，因子注册表包含以下类别:

| 类别 | 说明 | 状态 |
|------|------|------|
| barra | Barra 风格因子 | 正常 |
| candlestick | K线形态因子 | 正常 |
| commercial | 商业因子 | 正常 |
| financials | 财务因子 | 正常 |
| momentum | 动量因子 | 正常 |
| money_flow | 资金流因子 | 正常 |
| northbound | 北向资金因子 | 正常 |
| price_position | 价格位置因子 | 正常 |
| qlib_alpha | QLib Alpha 因子 | 待验证 |
| risk | 风险因子 | 正常 |
| sentiment | 情绪因子 | 正常 |
| style_growth | 成长风格因子 | 正常 |
| style_quality | 质量风格因子 | 正常 |
| style_value | 价值风格因子 | 正常 |
| technical | 技术因子 | 正常 |
| technical_talib | TA-Lib 技术因子 | 正常 |
| volatility_extended | 波动率扩展因子 | 正常 |
| volume | 成交量因子 | 正常 |
| volume_extended | 成交量扩展因子 | 正常 |
| ai_gen_factors | AI 生成因子 | 待验证 |
| analyst | 分析师因子 | 正常 |
| champion_factors | 冠军因子 | 待验证 |
| events | 事件因子 | 正常 |
| gs_quant_factors | GS Quant 因子 | 正常 |
| industry | 行业因子 | 正常 |
| intraday_* | 分时因子族 | 正常 |
| macro | 宏观因子 | 正常 |
| news_* | 新闻因子族 | 正常 |
| qlib_factors | QLib 因子 | 正常 |
| signal_factors | 信号因子 | 正常 |
| cross_sectional | 截面因子 | 正常 |

---

## 2. 验证计划

### 2.1 抽样策略

使用分层抽样确保覆盖多个因子类别:

```
随机种子: 42
抽样数量: 20 个因子
日期数量: 3 个历史交易日
总计测试: 20 × 3 = 60 次计算
```

### 2.2 验证检查项

对每个抽样因子执行以下检查:

| 检查项 | 说明 | 优先级 |
|--------|------|--------|
| 异常检查 | 不抛出未捕获异常 | P0 |
| 返回类型 | 返回 pd.Series 或 pd.DataFrame | P1 |
| NaN 比例 | 不超过 50% | P2 |
| 时间对齐 | 索引日期与预期一致 | P2 |

### 2.3 预期抽样因子 (seed=42)

使用 `random.seed(42)` 预期抽样的因子类别:

1. **技术因子类**: ma_5, ma_10, rsi_14, macd 等
2. **动量因子类**: aroon_up_25, aroon_down_25 等
3. **财务因子类**: pe_ratio, pb_ratio 等
4. **风险因子类**: beta, volatility 等
5. **其他类别**: 覆盖所有注册类别

---

## 3. 问题追踪

### 3.1 环境问题

| 问题 | 严重性 | 说明 | 状态 |
|------|--------|------|------|
| 磁盘空间不足 | 阻塞 | 无法创建 worktree 和执行 bash | 待解决 |

### 3.2 建议

1. **清理磁盘空间** - 清理 `/tmp` 和工作目录中的临时文件
2. **重新执行验证** - 空间问题解决后，重新运行定时任务
3. **使用 lightweight 模式** - 如需快速验证，可使用 `python3 -m analysis_v2.factors.run_validation --mode lightweight`

---

## 4. 验证脚本使用说明

### 4.1 三种运行模式

```bash
# 1. 重验证模式 (heavy) - 使用 mock 数据，完整检查
python3 -m analysis_v2.factors.run_validation --mode heavy

# 2. 定时任务模式 (scheduled) - 实际计算，简化检查
python3 -m analysis_v2.factors.run_validation --mode scheduled

# 3. 轻量模式 (lightweight) - 仅代码结构分析
python3 -m analysis_v2.factors.run_validation --mode lightweight
```

### 4.2 验证报告位置

验证报告将生成在:
- `docs/factor-validation-YYYYMMDD-HHMM.md`
- `data_cache/temp/validation/factor-validation-YYYYMMDD-HHMMSS.md`

---

*报告自动生成 - 定时任务模式*
*注: 本次执行因环境问题未能完成实际验证，环境问题解决后将自动重新执行*