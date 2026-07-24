"""数据质量 / 信号检测阈值集中常量。

之前散落在 factor_cache._daily_returns / _trend_half_split / explorer 等多个
文件里的「最小股数 / 最小天数 / 最小截面方差」类 magic number。集中到这里
方便统一口径，避免出现 4 个文件 4 个不同阈值的不一致。

只收集「跨多文件会用到的」阈值；单文件内部、与业务深度耦合的数字仍保留在
原位（比如某个因子的 lookback 长度）。
"""

# ── 因子面板 / 日收益率基础过滤 ────────────────────────────────
# factor_cache._daily_returns: 单日截面少于这么多股票视作「低质量日」丢弃
MIN_SYMBOLS_PER_DATE = 500
# 同上：单日截面去重后收益值少于这么多不同值视作「平板日」丢弃
# (停牌潮 / 全国一张价格表的情况)
MIN_UNIQUE_RETURN_PER_DATE = 50

# ── 因子 IC / 信号有效性 ──────────────────────────────────────
# 因子 IC 序列至少有多少个有效日，否则视作样本不足 (empty=2)
MIN_VALID_IC_DAYS = 5
# 因子截面每日中位非 NaN 股数低于此值 → 因子过于稀疏 (empty=1)
MIN_MEDIAN_STOCKS_PER_DATE = 30
# 因子 IC 评估时单日截面股票数低于此值 → 该日 IC 不算
MIN_STOCKS_PER_IC_DATE = 10
# 因子 IC 评估时单日的最少日期数 (h1/h2 半段长度)
MIN_HALF_DATES = 5
# 因子 evaluated panel 至少多少个共同日期才计算 IC
MIN_COMMON_DATES = 5

# ── P1 / 评估管道 ────────────────────────────────────────────
# _full_eval_v5 P1 阶段一个因子至少要有这么多天有数据才算「valid」
MIN_DATES_VALID_FACTOR = 50
# P1 min-coverage 过滤
MIN_COVERAGE_VALID_FACTOR = 0.3

# ── FactorCache 面板 LRU 缓存 ────────────────────────────────
# 一个 FactorCache 实例最多保留多少个「因子面板集合」entry。
# 每个 entry 是一次 _load_panels 调用的结果（一套 factor_set 对应的面板 dict）。
# 一个 panel ≈ 5–10 MB；默认容量 32 → ~320 MB 上限。
DEFAULT_PANELS_CACHE_MAXSIZE = 32
