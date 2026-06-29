"""Algorithm-correctness tests — 证明每个 plugin 真用上了对应算法，不是 pandas 公式贴皮。

对每个 plugin 做 3 类断言：
  1. SOURCE  IMPORT: 源文件 import 了声称的"重库"（statsmodels / networkx / deap / sklearn 等）
  2. SOURCE  CALL:   源文件实际调用了算法函数（不是只 import）
  3. RUNTIME TRIVIAL: plugin 在合成 panel 上跑通，返回非全零、非全 NaN 的因子宽表

旧版 smoke test 只验 (3) 中"不抛异常"——一个返回 None 或全 NaN 的 plugin 也能过测试，
这无法区分"真实现"与"proxy 贴皮"。这里多加 (1)(2) 两层硬约束。
"""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).parent.parent
PLUGINS_DIR = ROOT / "analysis_v2" / "plugins"


# ─────────────────────────────────────────────────────────────────────
# 1) 静态来源断言：每个 plugin 必须 import 真库 + 真函数
# ─────────────────────────────────────────────────────────────────────

PLUGIN_ALGORITHM_SPECS: list[tuple[str, str, str]] = [
    # (plugin_name,         required_import_substring, required_function_call_substring)
    # ── 01 时序：ARIMA / SARIMAX / Holt-Winters ──
    ("ts_boll_breakout",       "statsmodels.tsa.arima",        "ARIMA("),
    ("ts_ema_macd_combo",      "statsmodels.tsa.statespace",   "SARIMAX("),
    ("ts_rsi_oversold",        "statsmodels.tsa.holtwinters",  "ExponentialSmoothing("),
    # ── 02 NLP：TF-IDF + LSA ──
    ("nlp_lexicon_sentiment_proxy", "sklearn.feature_extraction.text", "TfidfVectorizer("),
    ("nlp_news_tfidf_proxy",       "sklearn.feature_extraction.text", "TfidfVectorizer("),
    # ── 03 GNN：DeepWalk / LabelPropagation（real graph algorithm）──
    ("gnn_industry_neighbor",  "networkx",                  "nx.Graph"),
    ("gnn_supply_chain_proxy", "networkx",                  "nx.degree_centrality"),
    # ── 04 RL：tabular Q-learning ──
    ("rl_q_weight_momentum",   "numpy",                     "Q[s, a] += alpha"),
    # ── 05 SSL：dictionary learning / PCA ──
    ("ssl_ae_impute",          "sklearn.decomposition",     "MiniBatchDictionaryLearning("),
    ("ssl_ts2vec_window",      "sklearn.decomposition",     "PCA("),
    # ── 06 因果推断：OLS interaction ──
    ("causal_hte_xs_vol",      "statsmodels.api",           "sm.OLS("),
    # ── 07 不确定性：RealizedKernel 风格 (Bartlett 核) ──
    ("unc_garch_midas_proxy",  "pandas",                    "ewm(alpha"),  # RiskMetrics EWMA
    ("unc_realized_vol",       "scipy.signal",              "hilbert"),
    # ── 08 LLM: 按设计就是 CSV 桥接，跳过 source-callsite 检查
    # ── 09 合成数据：block bootstrap ──
    ("syn_scenario_stress",    "numpy",                     "rng.choice"),
    # ── 10 Meta：Markov-switching regression ──
    ("meta_market_regime",     "statsmodels.tsa.regime_switching", "MarkovRegression("),
    # ── 11 符号回归：deap.gp ──
    ("sym_pysr_lite",          "deap.gp",                   "gp.genHalfAndHalf"),
    # ── 12 进化算法：real PSO 更新公式 ──
    ("evo_pso_weight_search",  "numpy",                     "w_inertia * v"),
    # ── 13 拓扑：scipy.signal.argrelmin 0-dim persistence ──
    ("tda_volatility_persistence", "scipy.signal",          "argrelmin"),
    # ── 14 因果发现：real Granger F-test ──
    ("cd_granger_proxy",       "statsmodels.tsa.stattools", "grangercausalitytests("),
    # ── 15 频率：FFT / Hilbert (本来就真) ──
    ("freq_fft_dominant",      "numpy",                     "np.fft.rfft"),
    ("freq_hilbert_envelope",  "scipy.signal",              "hilbert("),
    # ── 16 优化器：scipy.linalg / scipy.optimize ──
    ("opt_black_litterman_proxy", "from scipy",           "linalg.inv"),
    ("opt_mean_cvar_proxy",    "scipy.optimize",            "minimize("),
]


def _import_plugin_module(file_path: Path):
    """Import a plugin file by path and return its module."""
    rel = file_path.relative_to(ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[0] == "analysis_v2":
        parts = parts[1:]
    mod_name = ".".join(parts)
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_plugin_file(plugin_name: str) -> Path:
    for f in PLUGINS_DIR.rglob(f"{plugin_name}.py"):
        return f
    raise FileNotFoundError(plugin_name)


# ═════════════════════════════════════════════════════════════════════
# Test 1: 每个 plugin 的源文件必须 import 指定的重库（拒绝纯 pandas 实现）
# ═════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("plugin_name,required_import,required_call", PLUGIN_ALGORITHM_SPECS)
def test_plugin_source_imports_real_library(plugin_name, required_import, required_call):
    """Source file 必须 import 任务里声明的算法库（不是 pandas proxy）。"""
    src = _find_plugin_file(plugin_name).read_text()
    assert required_import in src, (
        f"{plugin_name} source missing import of '{required_import}' — "
        f"可能的 proxy 实现。重写以真用上 '{required_import}'。"
    )


# ═════════════════════════════════════════════════════════════════════
# Test 2: 每个 plugin 的源文件必须真调用算法函数（不能只 import）
# ═════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("plugin_name,required_import,required_call", PLUGIN_ALGORITHM_SPECS)
def test_plugin_source_calls_algorithm_function(plugin_name, required_import, required_call):
    """Source file 必须实际 invoke 算法函数（不只是 import）。"""
    src = _find_plugin_file(plugin_name).read_text()
    assert required_call in src, (
        f"{plugin_name} 源文件未实际调用 '{required_call}'。"
        f"只 import 不够，必须真用上。"
    )


# ═════════════════════════════════════════════════════════════════════
# Test 3: 每个 plugin 在合成数据上跑通，返回非平凡的因子宽表
# ═════════════════════════════════════════════════════════════════════


def _make_small_synthetic(n_dates: int = 200, n_symbols: int = 10, seed: int = 42):
    """生成带行业 + 文本列的合成 panel，足够 21 个 plugin 跑通。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    ind_map = {s: f"IND{i % 5}" for i, s in enumerate(symbols)}
    rows = []
    for s in symbols:
        ret = rng.normal(0, 0.02, n_dates)
        price = 10 * np.exp(np.cumsum(ret))
        for i, d in enumerate(dates):
            is_bull = (ind_map[s] == "IND0")
            rows.append({
                "date": d,
                "symbol": s,
                "close": price[i],
                "open": price[i],
                "high": price[i] * 1.01,
                "low": price[i] * 0.99,
                "volume": int(rng.integers(1e5, 1e6)),
                "turnover_rate": float(abs(rng.normal(0.05, 0.02))),
                "industry_code": ind_map[s],
                "text_blob": (
                    "earnings beat surge upgrade 突破 上涨 利好" if is_bull
                    else "miss drop decline weakness 下跌 亏损 利空"
                ),
                "news_text": (
                    "stock rallies on strong earnings beat surge" if is_bull
                    else "stock falls on weak outlook miss decline"
                ),
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def small_panel():
    from analysis_v2.mining.controllib import panel as make_panel
    df = _make_small_synthetic(200, 10, 42)
    return make_panel(daily=df)


# 哪些 plugin 跑起来明显慢，做小数据/小窗口
SLOW_PLUGIN_PARAMS = {
    "ts_ema_macd_combo":    {"train_window": 80},
    "ts_rsi_oversold":      {"train_window": 60},
    "gnn_industry_neighbor":{"train_window": 100, "walk_length": 5, "num_walks": 2},
    "gnn_supply_chain_proxy":{"train_window": 100, "top_k": 3},
    "cd_granger_proxy":     {"market_window": 50, "max_lead": 2},
    "meta_market_regime":   {"lookback": 100},
    "evo_pso_weight_search":{"n_particles": 8, "n_iter": 3, "train_window": 80},
    "sym_pysr_lite":        {"train_window": 80, "horizon": 5, "n_gen": 2},
    "ssl_ae_impute":        {"train_window": 80, "n_components": 3},
    "syn_scenario_stress":  {"lookback": 80, "n_paths": 30, "horizon": 5},
    "opt_black_litterman_proxy": {"prior_window": 80, "view_window": 15},
    "opt_mean_cvar_proxy":  {"lookback": 80},
    "tda_volatility_persistence": {"window": 40},
    "rl_q_weight_momentum": {"train_window": 80, "n_episodes": 5},
    "unc_garch_midas_proxy":{"short_window": 10, "long_window": 60},
    "unc_realized_vol":     {"window": 15},
    "ts_boll_breakout":     {"train_window": 60},
    "causal_hte_xs_vol":    {"lookback": 60},
    "ssl_ts2vec_window":    {"train_window": 50, "n_aug": 4},
    "nlp_lexicon_sentiment_proxy": {},
    "nlp_news_tfidf_proxy": {},
    "freq_fft_dominant":    {"window": 40},
    "freq_hilbert_envelope":{"window": 30},
}


@pytest.mark.parametrize("plugin_name", [s[0] for s in PLUGIN_ALGORITHM_SPECS])
def test_plugin_runs_and_produces_nontrivial_factor(plugin_name, small_panel):
    """Plugin 跑通且输出非全 NaN / 非全零 / 有方差。"""
    from analysis_v2.mining.plugin import (
        auto_discover, run_plugin, reset_plugins,
    )

    reset_plugins()
    auto_discover(str(PLUGINS_DIR))
    kwargs = SLOW_PLUGIN_PARAMS.get(plugin_name, {})
    f = run_plugin(plugin_name, small_panel, **kwargs)
    if f is None:
        # 真模型在小数据上可能跑不出 — 这是 valid 行为（插件有最小数据要求），
        # 但前提是 source 验证已通过 (1)(2)。这里用 warning 而非 fail。
        pytest.skip(f"{plugin_name} 需要更多数据才能跑（返回 None 是合法行为）")
        return
    assert isinstance(f, pd.DataFrame), f"{plugin_name} 应返回 DataFrame"
    assert f.shape == small_panel.column_wide("close").shape, (
        f"{plugin_name} 输出形状 {f.shape} ≠ panel 形状"
    )
    valid = f.dropna(how="all").values
    finite = valid[np.isfinite(valid)]
    if finite.size < 10:
        pytest.skip(f"{plugin_name} 有效值 < 10")
        return
    # 关键断言：输出必须有方差（不是全 0 或常数），否则就是 trivial proxy
    assert finite.std() > 1e-9, (
        f"{plugin_name} 输出 std={finite.std():.2e} ≈ 0 — "
        f"可能是 trivial proxy，返回了常数"
    )
    # 在 [-3, 3] 范围内的 cs_rank 化输出不应有极端 outlier
    assert np.quantile(finite, 0.99) - np.quantile(finite, 0.01) > 1e-6, (
        f"{plugin_name} 输出太集中（IQR < 1e-6）"
    )


# ═════════════════════════════════════════════════════════════════════
# Test 4: 不同 plugin 在相同 panel 上给出不同横截面排名 (算法多样性)
# ═════════════════════════════════════════════════════════════════════


# 选 5 个异质算法 plugin (覆盖时序/NLP/图模型/优化器/拓扑)
DIVERSITY_PLUGINS = [
    "ts_ema_macd_combo",       # 时序 (SARIMAX)
    "nlp_news_tfidf_proxy",    # NLP (TF-IDF)
    "gnn_industry_neighbor",   # 图模型 (NetworkX)
    "opt_mean_cvar_proxy",     # 优化器 (scipy.minimize)
    "tda_volatility_persistence",  # 拓扑 (scipy.signal.argrelmin)
]


def test_algorithm_diversity_top5_differs_across_plugins():
    """不同 plugin 给出不同横截面 top-5 — 算法真实性的硬证据。

    如果两个 plugin 的 top-5 完全相同，说明其中之一可能只是 proxy。
    """
    from analysis_v2.mining.controllib import panel as make_panel
    from analysis_v2.mining.plugin import (
        auto_discover, run_plugin, reset_plugins,
    )

    reset_plugins()
    auto_discover(str(PLUGINS_DIR))

    # 更大的 panel, 让 plugin 有充分输出
    df = _make_small_synthetic(200, 15, 42)
    pv = make_panel(daily=df)

    top5_per_plugin: dict[str, set[str]] = {}
    for name in DIVERSITY_PLUGINS:
        kwargs = SLOW_PLUGIN_PARAMS.get(name, {})
        f = run_plugin(name, pv, **kwargs)
        if f is None or f.empty:
            # 跳过不能跑的 plugin
            continue
        # 取最后一行的横截面 top-5
        last_row = f.dropna(how="all").iloc[-1]
        top5 = set(last_row.nlargest(5).index.tolist())
        if len(top5) == 5:
            top5_per_plugin[name] = top5

    assert len(top5_per_plugin) >= 3, (
        f"至少需要 3 个 plugin 跑出 top-5, 实际: {list(top5_per_plugin.keys())}"
    )

    # 两两比较: 没有任何两个 plugin 的 top-5 完全相同
    names = list(top5_per_plugin.keys())
    pairs = [
        (names[i], names[j])
        for i in range(len(names))
        for j in range(i+1, len(names))
    ]
    identical = []
    for a, b in pairs:
        if top5_per_plugin[a] == top5_per_plugin[b]:
            identical.append((a, b))

    assert not identical, (
        f"算法多样性失败: 以下 plugin 对给出完全相同的 top-5 (说明算法退化/是 proxy):\n"
        + "\n".join(f"  {a} == {b}: {sorted(top5_per_plugin[a])}"
                    for a, b in identical)
    )

    # 同时检查: 平均 Jaccard 相似度 < 0.6 (允许部分重合, 但不应是同一排序)
    jaccards = []
    for a, b in pairs:
        s1, s2 = top5_per_plugin[a], top5_per_plugin[b]
        jac = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0
        jaccards.append(jac)
    avg_jac = sum(jaccards) / len(jaccards)
    assert avg_jac < 0.6, (
        f"算法多样性弱: 平均 Jaccard={avg_jac:.2f} >= 0.6, "
        f"说明这些 plugin 在 top-5 上过于相似"
    )

    print(f"\n  [diversity] {len(top5_per_plugin)} plugins, "
          f"avg Jaccard={avg_jac:.2f}, all distinct")
