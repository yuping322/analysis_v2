# 因子随机抽样验证报告

**生成时间**: 2026-05-25 16:15
**随机种子**: 42
**验证类型**: 静态代码分析 + 因子注册表探索
**工作目录**: /tmp/wt-factor-validation-20260525-1603

## 执行摘要

| 指标 | 值 |
|------|-----|
| 因子文件总数 | 63 |
| 因子定义总数（静态分析） | 356 |
| 类别数量 | 40 |
| 解析错误 | 0 |
| 运行时验证 | 因环境限制（磁盘空间不足）未能执行 |

## 因子类别分布

| 类别 | 因子数量 | 说明 |
|------|----------|------|
| style_quality | 50 | 财务质量因子 |
| financials | 42 | 传统财务因子 |
| technical | 46 | 技术指标因子 |
| financial_cube_bases | 23 | 财务 Cube 基础因子 |
| momentum | 25 | 动量因子 |
| volume | 18 | 成交量因子 |
| risk | 12 | 风险因子 |
| barra | 14 | Barra 风格因子 |
| sentiment | 14 | 情绪因子 |
| style_value | 11 | 价值风格因子 |
| volatility_extended | 8 | 波动率扩展因子 |
| guosheng | 15 | 国盛因子库 |
| return_derived | 7 | 收益衍生因子 |
| money_flow | 6 | 资金流因子 |
| intraday_volatility | 6 | 日内波动率因子 |
| intraday_autocorr | 6 | 日内自相关因子 |
| candlestick | 5 | K线形态因子 |
| intraday_price_volume | 5 | 日内价量因子 |
| events | 4 | 事件因子 |
| intraday_distribution | 4 | 日内分布因子 |
| intraday_pattern | 4 | 日内模式因子 |
| northbound | 4 | 北向资金因子 |
| news_factors | 3 | 新闻因子 |
| intraday | 2 | 日内因子 |
| analyst | 2 | 分析师因子 |
| news_sentiment_factor | 2 | 新闻情感因子 |
| gs_quant_factors | 2 | GS Quant 因子 |
| volume_extended | 2 | 成交量扩展因子 |
| qlib_factors | 1 | QLib 因子 |
| industry | 1 | 行业因子 |
| macro_base | 1 | 宏观基础因子 |
| signal_factors | 1 | 信号因子 |
| base | 2 | 基础类 |
| compute_fallback_factor | 1 | 回退计算因子 |
| factory | 1 | 工厂类 |
| trend_efficiency | 2 | 趋势效率因子 |
| price_position | 4 | 价格位置因子 |

## 随机抽样展示（30个因子）

| 序号 | 因子名称 | 类别 | 行号 |
|------|----------|------|------|
| 1 | Momentum10Factor | technical | 1232 |
| 2 | CapitalizationFactor | style_value | 165 |
| 3 | _NetworkcapAssetsFactor | guosheng | 1265 |
| 4 | IndustryDummyFactor | industry | 268 |
| 5 | Plrc12Factor | momentum | 686 |
| 6 | CCI20Factor | momentum | 335 |
| 7 | FinancialIncomeCubeYoYGrowthDualFallback | financial_cube_bases | 125 |
| 8 | PERatioFactor | style_value | 68 |
| 9 | DownsideRiskFactor | volatility_extended | 141 |
| 10 | BookToPriceFactor | barra | 405 |
| 11 | VRFactor | sentiment | 271 |
| 12 | ATR6Factor | technical | 506 |
| 13 | SaleExpenseToOperatingRevenueFactor | style_quality | 4384 |
| 14 | AnalystEpsGrowthFactor | analyst | 17 |
| 15 | IndicatorFactor | factory | 65 |
| 16 | VDIFFFactor | sentiment | 372 |
| 17 | Rank1mFactor | momentum | 177 |
| 18 | BullPowerFactor | momentum | 514 |
| 19 | TotalAssetTurnoverFactor | financials | 3166 |
| 20 | MAC120Factor | technical | 670 |
| 21 | _Reverse1mFactor | guosheng | 1328 |
| 22 | UpDownRatioFactor | intraday_distribution | 127 |
| 23 | NewsBurstIntensityFactor | news_factors | 73 |
| 24 | EMAC26Factor | technical | 1347 |
| 25 | ROETTMQualityFactor | style_quality | 4174 |
| 26 | CCI10Factor | momentum | 269 |
| 27 | GrossProfitMarginPctFactor | financials | 1270 |
| 28 | ATR14Factor | technical | 472 |
| 29 | NorthFlowRatioFactor | northbound | 61 |
| 30 | _Amt1m3mFactor | guosheng | 423 |

## 已知问题

### 环境限制

1. **磁盘空间不足**: /sessions 分区已满，无法安装 scipy、duckdb 等依赖包
2. **运行时验证未执行**: 由于依赖缺失，无法执行因子的实际计算验证

### 建议

1. 清理 /sessions 分区的旧 worktree，释放空间
2. 安装必要依赖: `pip install scipy duckdb`
3. 执行运行时验证:
   ```bash
   cd /tmp/wt-factor-validation-20260525-1603
   uv sync
   uv run python -m factors.run_factor_validation
   ```

## 验证计划

下次执行完整运行时验证时，应测试以下方面:

1. **P0 - 崩溃检测**: 每个因子在 000001.XSHE 上的计算是否抛出异常
2. **P1 - 类型检查**: 返回值是否为 pd.Series 或 pd.DataFrame
3. **P2 - NaN 比例**: 非财务因子的 NaN 比例应 < 50%
4. **值域检查**: RSI 应在 0-100 之间，MACD 应为有限值
5. **时间对齐**: 索引应为日期类型且正确对齐

## 报告生成

- 静态分析脚本: `lightweight_validation.py`
- 输出报告: `docs/factor-validation-2026-05-25-1615.md`
