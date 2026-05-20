因子迁移任务设计文档
任务目标：把 analysis_v2/factors/ 下所有仍为 FactorBase 单股 compute(symbol) 写法的因子，全部迁移到 Factor 基类的 evaluate(ctx: DataContext) -> np.ndarray 向量化写法上。迁移完成后 FactorBase（不含 Factor）的直接子类仅剩 ExpressionFactor、MacroFactorBase、IndicatorFactor、各 Mixin / Adapter 等基类型，不再有业务因子。

任务边界：不改 pipeline.py 流水线结构、不改 CLI、不重构目录、不引入新装饰器。

1. 现状基线（写文档时已校验）
1.1 整体规模
指标	数值
FactorRegistry 注册因子总数	1234
已实现 evaluate(self, ctx) 的因子（含 FinancialCubeXxx mixin 注入）	~467
源码层仍是 class X(FactorBase) 写法	~613
源码层已是 class X(Factor) 写法	~141
通过 VectorBatchBridgedFactor 运行时桥接成 Factor 的（不在统计内）	~330
注：很多 OHLCV 类因子源码仍是 FactorBase，但 factors/ohlcv_batch_bridge.py::register_bridged_vector_factors() 会在启动时把它们替换为 Factor 子类，运行路径已经是向量化。本任务要消除这种"运行时桥接"，让源码本身就是 Factor + evaluate，桥接层最终可以下线。

1.2 按文件分级（待迁移工作量）
Tier 1 — OHLCV 类（半自动迁移，无新算子需求）
文件	注册因子	已 evaluate	待迁	数据	难度
technical.py	53	1	52	OHLCV	★
momentum.py	25	0	25	OHLCV	★
volume.py	23	0	23	OHLCV + turnover	★
volatility_extended.py	9	0	9	OHLCV	★
return_derived.py	7	0	7	OHLCV	★
money_flow.py	6	0	6	OHLCV + amount	★
candlestick.py	6	1	5	OHLCV	★
price_position.py	6	1	5	OHLCV	★
volume_extended.py	2	0	2	OHLCV	★
trend_efficiency.py	3	0	3	OHLCV + numba	★★
custom.py	5	0	5	OHLCV	★
Tier 1 合计	145	3	142		
这 142 个因子 90% 可由 codemod 脚本自动迁移——多数因子源码是同一个模板（取 OHLCV → indicators.xxx(close, w) → trim），直接换成 Factor + evaluate + inputs = PHASE1_OHLC + 一行 _group_rolling.xxx(ctx['close'], ctx.group_labels, w)。

Tier 2 — 财务 / 估值类（用现成的 FinancialCubeXxx Mixin）
文件	注册	已 evaluate	待迁	阻塞
style_quality.py	68	28	40	部分已用 Mixin，剩下 40 个需要扫 mixin 矩阵
style_value.py	11	1	10	估值/比率 cube
style_growth.py	3	0	3	YoY mixin
financials.py	88	35	11*	* = 11 个 FactorBase 多为辅助类，不一定要迁
guosheng.py	59	14	5	其中 2 个 FF 三因子需要 cs.linreg_resid
commercial/financial_ratios.py	15	1	14	部分已用 Mixin
commercial/financial_ratios_3.py	5	0	5	
commercial/financial_ratios_extra.py	15	11	4	
commercial/missing_factors.py	3	0	3	
commercial/risk_extra.py	3	0	3	OHLCV + financial
commercial/atr_raw.py	?	—	—	HFQ 数据
commercial/mac_ratio.py	?	—	—	看是否能合并到 batch_vector_engine
Tier 2 合计	~270	~90	~100	
关键点：financial_cube_bases.py 已经提供 20 个 Mixin（FinancialCubePassthroughFactor、FinancialCubeTTMOverBalance... 等）。这 100 个因子里 ~80% 可直接继承现有 Mixin、不写 evaluate，只声明 _financial_field、_income_suffix 等类属性。

Tier 3 — 风险 / 截面回归类（需补 cs.* 算子）
文件	注册	待迁	阻塞
risk.py	12	12	已有 compute_batch 走面板；改造为 evaluate 不难
barra.py	15	15	横截面 OLS → 需 cs.neutralize / cs.regress_residual 算子
gs_quant_factors.py	~17	部分	gs_quant 全样本统计，已 ENGINE 实现
Tier 3 合计	~44	~40	
Tier 4 — 数据源 / 事件 / 情绪类（需立方体扩展）
文件	注册	待迁	阻塞
sentiment.py	14	14	money_flow cube 已部分有
news_factors.py	14	14	news cube 未建 — 阻塞
news_sentiment_factor.py	2	2	同上
events.py	7	7（已声明 Factor，evaluate 走 fallback）	shareholder cube 未建
northbound.py	4	4	north_holdings cube 已有
analyst.py	2	2	analyst_forecast cube 未建
commercial/analyst_forecast_factors.py	3	3	同上
macro.py	6	1	MacroFactorBase 已有 evaluate
macro_beta.py	?	?	shibor / 指数 beta
industry.py	28	0	已迁完
Tier 4 合计	~80	~47	
Tier 5 — 高难度结构性迁移
文件	注册	待迁	阻塞
qlib_alpha.py	292	292	Alpha101/191 全为 rolling.apply(lambda) 单股慢路径；需补 numba kernel（argmax/argmin/cov/corr/decay_linear/ts_rank panel 版）
qlib_factors.py	?	?	qlib alpha158/360，已有 Phase1 桥接
intraday.py / intraday_*.py（5 文件）	22	22	分钟级 cube 未建 — 阻塞
ai_gen_factors.py	~28	~28	外部 CSV 数据源，需 inputs=("external_csv", ...) 适配器
champion_factors.py	动态	—	已用 panel-eval，无源码因子
compound.py	0（基类）	—	表达式系，统一走 expression engine
Tier 5 合计	~350	~342	
1.3 总览
Tier	待迁因子	可立刻动	阻塞
T1 OHLCV	~140	✅ codemod 即可	—
T2 财务	~100	✅ 复用 Mixin	—
T3 风险/截面	~40	⚠️ 需补 cs.* 算子	barra 阻塞 cs.neutralize
T4 情绪/事件	~47	⚠️ 部分阻塞	news / shareholder / analyst cube 未建
T5 高难度	~342	❌ 需补 numba kernel + intraday cube + external_csv adapter	qlib_alpha 阻塞 numba kernel
合计	~670	T1+T2 可先做 240	T3-T5 ~430
2. 5 类标准迁移模板（作为合并准入的硬标准）
迁移者只允许用下面 5 种模板之一。其他写法在 review 时一律 reject。

模板 A — 纯 OHLCV 时序因子（Tier 1 用）
适用：technical / momentum / volume / candlestick / price_position / money_flow / return_derived / volatility_extended / trend_efficiency。

from .base import Factor, FactorRegistry
from .compute_fallback_factor import PHASE1_OHLC, PHASE1_OHLC_VOL  # 已存在
from ..factor_batch._group_rolling import rolling_mean, rolling_std, ...
@FactorRegistry.register("ma_10", aliases=["MA10", "ma10"])
class MA10Factor(Factor):
    name = "ma_10"
    category = "technical"
    description = "10日移动平均线"
    detail = "..."  # 保留原 detail 不变
    inputs = {"close": ("ohlcv", "close", "qfq")}  # ← 关键
    params = {"window": 10}
    def evaluate(self, ctx):
        return rolling_mean(ctx["close"], ctx.group_labels, self.params["window"]).values
规则：

inputs 必填，三元组 (source, field, adjust)
params 集中类参数（window/span/n 等），不在 evaluate 里硬编码
evaluate 只能用 _group_rolling / _cross_sectional_kernels 的算子；禁止 rolling.apply(lambda) / groupby('symbol').apply(...)
返回 np.ndarray，长度 = len(ctx.group_labels)
模板 B — 财务因子（Tier 2 用）
适用：财务三表派生因子。优先选已有 Mixin，几乎不用写 evaluate。

from .financial_cube_bases import (
    FinancialCubePassthroughFactor,
    FinancialIncomeCubeTTM,
    FinancialIncomeCubeTTMDualFallback,
    FinancialCubeTTMOverBalanceFactor,
    FinancialCubeYoYGrowthFactor,
    FinancialCubeTTMPerShareDualFallbackFactor,
    # 共 20 个 Mixin，见 financial_cube_bases.py
)
@FactorRegistry.register("net_profit_ttm", aliases=["NET_PROFIT_TTM"])
class NetProfitTTMFactor(FinancialIncomeCubeTTM):  # ← 选 Mixin
    name = "net_profit_ttm"
    category = "financial"
    description = "净利润 TTM"
    _income_suffix = "net_profit"   # ← 只声明立方体列名
Mixin 选择表（迁移者必须按表选）：

数据形态	Mixin
直接透传 income/balance/cashflow 列	FinancialCubePassthroughFactor
income 累计列 → TTM	FinancialIncomeCubeTTM
cashflow 累计列 → TTM	FinancialCashflowCubeTTM
双列优先级回退 TTM	FinancialIncomeCubeTTMDualFallback
三列优先级回退 TTM	FinancialIncomeCubeTTMTripleFallback
累计 → YoY 增长率	FinancialCubeYoYGrowthFactor
双列回退 → YoY 增长率	FinancialIncomeCubeYoYGrowthDualFallback
单列 / total_shares	FinancialCubePassthroughPerShareFactor
双列回退 / total_shares	FinancialCubePassthroughPerShareDualFallbackFactor
TTM(income) / total_shares	FinancialIncomeCubeTTMPerShareFactor
TTM(a) / TTM(b) per share	FinancialCubeTTMPerShareDualFallbackFactor
TTM(income) / balance（如 ROA）	FinancialCubeTTMOverBalanceFactor
TTM(income) / avg(balance,4Q)（如 ROE_TTM_8y）	FinancialCubeTTMOverBalanceAvgFactor
TTM(income) / TTM(income)	FinancialCubeTTMOverTTMFactor
两个 panel 列相除	FinancialCubePanelYieldFactor
balance passthrough → YoY	FinancialBalanceTTMYoYGrowthFactor
TTM 取绝对值	FinancialIncomeCubeTTMAbsFactor
找不到合适 Mixin 怎么办：必须新增一个 Mixin 到 financial_cube_bases.py，写 docstring + 1 个 golden test，然后才能用——不允许在因子文件里写一次性 evaluate。

模板 C — 多源因子（OHLCV + 财务 / 估值 / 指数 / Macro）
适用：barra、style_value 中需要拼 OHLCV + 估值 / 财务的因子。

@FactorRegistry.register("book_to_price_ratio", aliases=["BP"])
class BookToPriceFactor(Factor):
    name = "book_to_price_ratio"
    category = "style_value"
    inputs = {
        "close":  ("ohlcv", "close", "qfq"),
        "shares": ("financial", "income_total_shares", "quarterly"),
        "equity": ("financial", "total_equity", "quarterly"),
    }
    def evaluate(self, ctx):
        bps = np.where(ctx["shares"] != 0, ctx["equity"] / ctx["shares"], np.nan)
        return np.where(ctx["close"] != 0, bps / ctx["close"], np.nan).astype(np.float32)
必须使用的字段命名（按 data_cube.py 文档头部约定）：

balance：无前缀（total_equity、total_assets）
income：income_*（income_net_profit、income_total_shares）
cashflow：cf_*（cf_net_operate_cashflow）
valuation：pe_ratio / pb_ratio / market_cap / circulating_market_cap
macro：macro_*（macro_cpi、macro_shibor_3m）
sentiment：sentiment_*（sentiment_north_net_inflow）
industry：行业字段由 industry source 取，(date, symbol) 已对齐
模板 D — 截面因子（rank / zscore / neutralize）
适用：barra 风险模型、style 因子的中性化。

from analysis_v2.factor_batch._cross_sectional_kernels import (
    cs_rank, cs_zscore, cs_neutralize, cs_winsorize,
)
@FactorRegistry.register("size_neutral_momentum_20")
class SizeNeutralMom20(Factor):
    inputs = {
        "close":       ("ohlcv", "close", "qfq"),
        "market_cap":  ("valuation", "market_cap", ""),
    }
    params = {"window": 20}
    def evaluate(self, ctx):
        ret = (ctx["close"] / np.roll(ctx["close"], 20) - 1).astype(np.float32)
        # 用 __date__ 做截面分组 key
        dates = ctx.get_field("__date__")
        return cs_neutralize(ret, by=[np.log(ctx["market_cap"])], group_keys=dates)
注：_cross_sectional_kernels.py 已存在（151 行），如果某个 cs.* 算子不在里面，必须先补到该文件并加 golden test，再来用。

模板 E — 兜底：ComputeFallbackFactor
适用：cube 列尚未建立、确实暂时无法向量化的因子（数据团队还没接入 / 数据源外部依赖）。只允许在 Tier 4 中明确标注 BLOCKED_BY_DATA 的因子使用。

@FactorRegistry.register("audit_opinion_score")
class AuditOpinionScoreFactor(ComputeFallbackFactor):
    name = "audit_opinion_score"
    category = "events"
    inputs = PHASE1_ANCHOR_CLOSE  # 锚定让 build_batch_groups 能纳入
    def compute(self, symbol, end_date=None, **kwargs):
        # 保留原 compute 逻辑
        ...
ComputeFallbackFactor 默认 evaluate 会逐 symbol 调 compute、贴回面板，性能仍然是慢路径，但保证语义正确，不阻塞流水线。后续 cube 建好后，把基类换成模板 B/C/D。

3. 阶段划分（按 PR 拆分，不带时间）
执行原则：一个 PR 只动一个文件，单 PR 不超过 500 行 diff，必须带 golden test 通过。

阶段 1 — Tier 1（OHLCV 类，~140 因子）
目标：通过 codemod 工具半自动迁移，每个文件一个 PR。

PR #	文件	因子数	自动 / 手工
1.1	technical.py	52	codemod 80% + 手工 reviewer
1.2	momentum.py	25	codemod 90%
1.3	volume.py	23	codemod 80% + turnover_rate 字段
1.4	volatility_extended.py	9	codemod 90%
1.5	return_derived.py	7	codemod 90%
1.6	money_flow.py	6	手工（含 OBV/CMF 等）
1.7	candlestick.py	5	codemod
1.8	price_position.py	5	手工（含 max_drawdown_20 需要 numba 内核）
1.9	volume_extended.py	2	codemod
1.10	trend_efficiency.py	3	已声明 Factor，补 evaluate
1.11	custom.py	5	手工
阶段 1 出口标准：

bash scripts/verify_migration.py --tier 1 全绿
rg "class\s+\w+\(FactorBase\)" $(ls analysis_v2/factors/{technical,momentum,volume,volatility_extended,return_derived,money_flow,candlestick,price_position,volume_extended,trend_efficiency,custom}.py) 返回 0 行（除 base 类）
ohlcv_batch_bridge.py::register_bridged_vector_factors 在 import 时不再为 T1 类因子注入桥接（看日志："replacing X as VectorBridged_X" 出现次数 = 0）
阶段 2 — Tier 2（财务类，~100 因子）
PR #	文件	因子数	备注
2.1	style_quality.py 剩余 40 个	40	全部用 Mixin
2.2	style_value.py 剩余 10 个	10	估值 cube
2.3	style_growth.py 全部	3	YoY mixin
2.4	financials.py 剩余 FactorBase 11 个	11	看是否是辅助类，否则用 Mixin
2.5	guosheng.py 剩 5 个	5	含 2 个 FF 三因子（先标 BLOCKED_BY_OP=cs.linreg_resid）
2.6	commercial/financial_ratios.py 14	14	Mixin
2.7	commercial/financial_ratios_3.py 5	5	已声明 Factor，补 evaluate
2.8	commercial/financial_ratios_extra.py 4	4	同上
2.9	commercial/missing_factors.py 3	3	已声明 Factor
2.10	commercial/risk_extra.py 3	3	OHLCV + financial 混合
2.11	commercial/atr_raw.py	?	HFQ 数据，需协调
2.12	commercial/mac_ratio.py	?	看是否能并入 ENGINE_GROUP_SPECS
阶段 2 出口标准：

T1 + T2 全部 evaluate 化
EXCLUDED_CATEGORIES 中移除 style_quality / style_growth / commercial
analysis-v2 factor-batch run --categories financial,style_quality,style_value,style_growth 默认走 evaluate 路径
Phase 2 compute_factors_batch 调用次数下降 ≥ 70%
阶段 3 — Tier 3（风险/截面，~40 因子）
前置工作（先做这两个 PR，再迁因子）：

PR #	标题	文件
3.0a	补 cs.neutralize / cs.regress_residual / cs.demean 到 _cross_sectional_kernels.py	factor_batch/_cross_sectional_kernels.py
3.0b	补 _rolling_ols_resid numba kernel 到 _group_rolling.py（含 1 因子 + 多因子情形）	factor_batch/_group_rolling.py
PR #	文件	因子数
3.1	risk.py	12（已有 compute_batch，直接搬到 evaluate）
3.2	barra.py	15（横截面 OLS）
3.3	gs_quant_factors.py 剩余	~17
阶段 4 — Tier 4（数据源类，~47 因子）
前置工作：

PR #	标题
4.0a	在 data_cube.py 新增 news source（带 news_* 字段）
4.0b	在 data_cube.py 新增 shareholder source
4.0c	在 data_cube.py 新增 analyst_forecast source
4.0d	north_holdings cube 字段补全（如果缺）
PR #	文件	因子数
4.1	sentiment.py	14
4.2	events.py 7 个的 evaluate 真化（去掉 _eval_fallback）	7
4.3	northbound.py	4
4.4	analyst.py + commercial/analyst_forecast_factors.py	5
4.5	news_factors.py + news_sentiment_factor.py	16
4.6	macro.py 剩余 + macro_beta.py	~6
阶段 5 — Tier 5（结构性挑战，~340 因子）
这是整个任务的最大块。建议拆成独立子任务。

5A — qlib_alpha101 / 191 迁移（292 因子）
前置 numba kernel（5 个，约 200 行 numba 代码，1 个 PR）：

Kernel	用途	调用方
rolling_argmax / rolling_argmin	Alpha101 #006/008/etc	25+ alpha
rolling_corr(x, y, w)	Alpha101 #006/013/etc	30+ alpha
rolling_cov(x, y, w)	Alpha101 #013/035/etc	15+ alpha
rolling_decay_linear(s, w)	Alpha101 #033/039/045	8 alpha
rolling_ts_rank(s, w) (panel 版)	Alpha101 通用	50+ alpha
迁移方式：

写 scripts/migrate_qlib_alpha.py 一次性 codemod（用完即删，放 scripts/debug/）：
解析每个 class Alpha101_NNN(FactorBase) 的 compute 方法 AST
识别 ts_rank / correlation / covariance / decay_linear / delta / delay / ts_argmax / ts_argmin 等调用
重写为 evaluate 形态
生成 golden snapshot
拆分到 factors/qlib/ 子目录（按 alpha 编号每 10 个一文件）：
factors/qlib/__init__.py
factors/qlib/alpha101_001_050.py
factors/qlib/alpha101_051_100.py
...
factors/qlib/alpha191_001_050.py
旧 qlib_alpha.py 留 deprecation re-export，1 个 release 后删除
从 DEFAULT_EXCLUDE_CATEGORIES 移除 qlib / alpha101 / alpha191
5B — Intraday 类（22 因子）
前置：在 data_cube.py 新增 intraday source，提供分钟级 cube（含 bar_5min、bar_15min 字段）。

PR #	文件	因子数
5B.1	intraday.py	2
5B.2	intraday_volatility.py	6
5B.3	intraday_autocorr.py	6
5B.4	intraday_price_volume.py	5
5B.5	intraday_pattern.py	4
5B.6	intraday_distribution.py	4
5C — AI-Gen / Champion / Expression（~30 因子 + 动态）
PR #	文件	因子数	方案
5C.1	在 data_cube.py 新增 external_csv source（按 date×symbol 读 lixinger 等 CSV）	0	前置
5C.2	ai_gen_factors.py 28 个改为继承 Factor + inputs=("external_csv", ...)	28	
5C.3	champion_factors.py 同步出来的所有冠军表达式改为统一 panel-eval（已半迁）	动态	
5C.4	compound.py / ExpressionFactor 改为 Factor 子类	0（基类）	维护性
4. 立方体扩展需求清单（数据团队 / 迁移者自补）
Source	状态	阻塞因子数	文档参考
ohlcv (qfq/hfq)	✅ 已就绪	—	data_cube.py:build_ohlcv_cube
financial (quarterly/annual)	✅ 已就绪	—	data_cube.py:build_financial_cube
valuation	✅ 已就绪	—	data_cube.py:build_valuation_cube
industry	✅ 已就绪	—	data_cube.py:build_industry_cube
macro (macro_bundle)	✅ 部分	—	仅 cpi/ppi/m2/shibor 默认
sentiment (north_money)	✅ 部分	—	money_flow 已部分
intraday	❌ 缺	22	阻塞 Tier 5B
news	❌ 缺	14	阻塞 Tier 4.5
shareholder	❌ 缺	7	阻塞 Tier 4.2（events）
analyst_forecast	❌ 缺	5	阻塞 Tier 4.4
external_csv	❌ 缺	28	阻塞 Tier 5C（ai_gen）
新增 cube source 模板（迁移者自补时遵循）：

# data_cube.py 内
def build_news_cube(
    *,
    symbols: list[str],
    start_date: str,
    end_date: str,
    populate_fields: list[str] | None = None,
) -> pd.DataFrame:
    """Layer X: news → (date, symbol) MultiIndex.
    
    返回的 DataFrame 列名：news_sentiment, news_count, news_polarity, ...
    所有列以 'news_' 为前缀，避免与其他 cube 冲突。
    """
    ...
# 同时在 DataCubeRegistry 注册：
DataCubeRegistry.build_key("news", start_date, end_date, "default")
5. 算子库补全清单
5.1 factor_batch/_group_rolling.py — 时序算子
算子	状态	用例
rolling_mean/std/sum/var/skew/kurt/min/max/rank	✅ 已有	T1 全用
rolling_ewm / ewm_alpha	✅	T1
pct_change / shift	✅	T1
rolling_dot	✅	PLRC
rolling_argmax / argmin	❌ 补	qlib alpha101
rolling_corr(x, y, w)	❌ 补	alpha101 多处
rolling_cov(x, y, w)	❌ 补	同上
rolling_decay_linear(s, w)	❌ 补	alpha101 #033/039/045
rolling_ols_resid(y, X, w)	❌ 补	barra / FF三因子 / RSRS
rolling_ts_rank_panel(s, w)	⚠️ 单股已有，需 panel 版（按 symbol 分组）	alpha101 通用
5.2 factor_batch/_cross_sectional_kernels.py — 截面算子
算子	状态
现有内核（按文件 151 行）	✅ 部分
cs_rank(x, by=date)	⚠️ 校验是否已有
cs_zscore	⚠️ 校验
cs_winsorize	⚠️ 校验
cs_demean(x, by=industry)	❌ 补
cs_neutralize(x, by=[X1,X2,...], group=date)	❌ 补（OLS 截面回归取残差）
cs_regress_residual	❌ 同 neutralize（命名二选一）
每补一个算子的硬要求：

numba @njit(cache=True) 实现
vs pandas / numpy 基线的 np.allclose(... rtol=1e-9) 单元测试
bench：在 5000 stocks × 250 days panel 上 vs groupby.transform(lambda) 加速比 ≥ 10×
6. 自动化工具
6.1 scripts/migrate_factor_codemod.py（核心）
用完即删，放 scripts/debug/，不进主仓库长期维护。

输入：--file analysis_v2/factors/momentum.py、--target tier1 输出：直接 inplace 改写源文件

功能（按优先级）：

AST 解析每个 class XxxFactor(FactorBase) 节点
识别 compute 方法的模板：
模式 1（90% 命中）：df = ...get_stock_daily(...) → result = indicator_func(df['col'], ...)  → return _trim_result(result, count)
模式 2：df = ... → close = df['close'] → result = close.rolling(N).mean() → return _trim_result(...)
模式 3：含 rolling.apply(lambda) 的 — 标记 # TODO: NEEDS_NUMBA_KERNEL，跳过自动重写
重写为模板 A：
(FactorBase) → (Factor)
新增 inputs = PHASE1_OHLC_VOL / PHASE1_OHLC / 自动推断
新增 params = {"window": N}（从原 compute 提取）
替换 def compute(self, ...) → def evaluate(self, ctx)
替换 df['close'].rolling(N).mean() → rolling_mean(ctx['close'], ctx.group_labels, N).values
替换 df['close'] → ctx['close']
生成 golden snapshot：
运行改写前的 compute("000001.SZ", end_date="2026-04-30") 取 100 行
保存到 tests/golden/{factor_name}.npy
生成等价性测试：
自动写入 tests/test_migration_equivalence.py 的参数化条目
6.2 scripts/verify_migration.py（已有，扩展）
仓库已有 310 行的 verify_migration.py。扩展新增：

# 按 tier 验证
python scripts/verify_migration.py --tier 1            # T1 所有因子
python scripts/verify_migration.py --file momentum.py  # 单文件
python scripts/verify_migration.py --golden            # 与 golden snapshot 对账
python scripts/verify_migration.py --bench             # 性能 vs baseline
# 输出
ok:        128 factors migrated, equivalence < 1e-9
fail:      3 factors (list below)
blocked:   17 factors (BLOCKED_BY_DATA / BLOCKED_BY_OP, see comment)
6.3 pytest -m migration_equivalence
复用现有 tests/test_migration_equivalence.py（263 行）。所有迁移完的因子自动被收纳；新增因子时 codemod 工具会追加参数化条目。

7. 验收清单（合并准入）
每个迁移 PR 必须同时满足：

静态检查

迁移文件中
class\s+\w+\(FactorBase\)
出现次数 = 0（除明确豁免的 mixin / fallback 基类）
没有引入新的
rolling.apply(
/
groupby('symbol').apply(
没有
data_source.get_stock_daily(
/
get_valuation(
等调用（因子层不应取数）

inputs
字段必填，三元组格式

pytest tests/test_unified_factor.py tests/test_migration_engine_eval.py -q
全绿

tach check
无 layer 反向依赖
数值等价


pytest tests/test_migration_equivalence.py::test_factor[迁移因子名] -v
全绿（rtol=1e-9, atol=1e-9）
对 gs_quant 类全样本统计因子，rtol 放宽到
1e-2
（参考
migration_scope.GS_QUANT_RELAX_THRESHOLD
）
性能基线


python scripts/debug/benchmark_factor_scale.py --factor <name>
不慢于迁移前 baseline 的 90%（用 ENGINE 桥接的因子可能略慢 5-10%，可接受）
文档

原
detail
字段保留不变（监管口径不能丢）
PR 描述列出：因子名清单、Mixin 选用、阻塞项
回滚保护

每个 PR 内 git diff 仅触及 1 个
factors/*.py
文件 + 对应 golden snapshot
不修改
pipeline.py / cli.py / factor_kit/ / base.py
等共享文件（除了阶段 3.0、4.0、5A.0 的算子补全 PR）
8. PR 拆分总览
阶段	PR 数	触达文件
阶段 1 (T1)	11	11 个 factors/*.py
阶段 2 (T2)	12	12 个 factors/*.py
阶段 3 (T3)	2 前置 + 3 因子 = 5	_cross_sectional_kernels.py、_group_rolling.py、risk/barra/gs_quant
阶段 4 (T4)	4 前置 + 6 因子 = 10	data_cube.py × 4、6 个因子文件
阶段 5A (qlib)	1 前置 + ~30 splits = 31	_group_rolling.py + 新 factors/qlib/*.py 30 个
阶段 5B (intraday)	1 前置 + 6 = 7	data_cube.py + 6 个 intraday
阶段 5C (ai_gen)	1 前置 + 3 = 4	data_cube.py + ai_gen / champion / compound
合计	~80 个 PR	
9. 风险闸门与回滚
9.1 风险
#	风险	缓解
R1	迁移后数值偏差 > 1e-9	golden snapshot 强制；超过阈值的 PR 一律 reject
R2	qlib_alpha 内的 rolling.apply(lambda) 计算逻辑复杂、AST 难解析	codemod 工具识别失败时直接保留原 compute + ComputeFallbackFactor，标 BLOCKED_BY_OP，不强求一次到位
R3	_cross_sectional_kernels.cs_neutralize 实现错误，导致 barra 全错	3.0 PR 必须含 vs statsmodels.OLS 的 1e-9 等价性测试
R4	立方体新增 source 时引入 hive partition / schema 问题	每个 4.0/5B.0/5C.0 PR 必须 pytest tests/test_data_cube.py 全绿
R5	Phase 1 自动分组 build_batch_groups() 性能退化（更细分组导致更多组次扫描）	每个阶段末做 analysis-v2 factor-batch run --start 2026-04-01 --end 2026-04-30 端到端 timing 对比
R6	VectorBatchBridgedFactor 桥接层在迁移过程中冲突（同名因子既有源码 evaluate 又被桥接覆盖）	ohlcv_batch_bridge.register_bridged_vector_factors() 已经判断 isinstance(inst, Factor) → 跳过；迁移完一个就少一个，自然收敛
9.2 回滚
每个 PR 独立可回滚（git revert）
EXCLUDED_CATEGORIES 与 DEFAULT_EXCLUDE_CATEGORIES 作为 feature flag —— 迁移完一类才从排除列表中拿掉，未拿掉时旧路径仍兜底
LegacyFactorAdapter / ComputeFallbackFactor 始终保留，作为永久 fallback
10. 任务交付物
完成本任务后，仓库应满足：

代码层面

rg "class\s+\w+\(FactorBase\)" analysis_v2/factors/ | wc -l → 仅剩 ExpressionFactor / MacroFactorBase / IndicatorFactor / ComputeFallbackFactor / 各 Mixin 基类 等明确豁免项（< 15 行）
qlib_alpha.py 12 762 行 → < 200 行（仅 deprecated re-export）
factors/ohlcv_batch_bridge.py::register_bridged_vector_factors 启动时不再为业务因子注入桥接（日志中"replacing X as VectorBridged_X"出现 = 0）
factor_kit/ 目录可被删除（用户已声明会删）
配置层面

DEFAULT_EXCLUDE_CATEGORIES 仅剩 ("intraday",)（如 intraday cube 不补则继续保留）
EXCLUDED_CATEGORIES 仅剩明确不迁的（barra 内部子模型、复杂模型类）
测试层面

tests/test_migration_equivalence.py 参数化条目 ≥ 1000
pytest -m migration_equivalence 全绿
scripts/verify_migration.py --all 报告：ok ≥ 1100 / fail = 0 / blocked ≤ 50
性能层面

analysis-v2 factor-batch run --start 2026-04-01 --end 2026-04-30（5000 stocks × 30 dates）端到端时间 ≤ 当前 baseline 的 50%
Phase 2 compute_factors_batch 调用次数 ≤ 100（当前 ~8000）



python -m analysis_v2.factor_batch \
  --start-date 2026-05-06 \
  --end-date 2026-05-06 \
  --symbols 000001.SZ,000002.SZ,000063.SZ,000100.SZ,000157.SZ,000166.SZ,000301.SZ,000333.SZ,000338.SZ,000408.SZ \
  --categories technical \
  --output-dir data_cache/tmp/factors_test

    alpha101        101 factors
  champion        10 factors
  growth          5 factors
  alpha191        191 factors
  sentiment       18 factors
  signal          25 factors
  events          7 factors
  guosheng        59 factors
  intraday        27 factors
  news            14 factors
  return_derived  7 factors
  talib           91 factors
  gs_quant        25 factors
  qlib            94 factors
  valuation       12 factors
  macro           34 factors
  technical       210 factors
  quality         52 factors
  momentum        27 factors
  industry        28 factors
  ai_gen          28 factors
  financial       110 factors
  risk_factors    14 factors
  expression      16 factors
  northbound      4 factors
  barra           13 factors
  custom          4 factors
  volatility      9 factors