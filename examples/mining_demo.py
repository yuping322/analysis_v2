"""
研究挖掘完整示例 — 端到端全流程：生成 → 评估 → 注册 → FactorRegistry

核心优化: 只从 seed 因子生成组合, 不构建全量面板。

流程:
  1. 选 5-10 个高 IC 因子作为 seed
  2. 从因子缓存加载仅 seed 列的数据 → 精简面板
  3. FactorGenerator 对 seed 做二元/统计/指标组合
  4. IC 评估 + 相关性去重
  5. 注册到 FactorRegistry (可参与批量计算/Parquet)

与旧版区别:
  - 不 build 全量面板: 172+ 列中 GA 只用 5-10 列, 其余浪费
  - seed 是因子组合的"原料", 不是随机种子
  - 新发现因子注册后可像其他 1000+ 因子一样使用
"""

import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd

# ── 典型 seed 因子 （用户可按需调整）─────────────────────────────
SEED_FACTORS = [
    "market_cap",  # 市值
    "pe_ratio",  # 市盈率
    "pb_ratio",  # 市净率
    "ma_10",  # 10日均线
    "ema_12",  # 12日指数均线
    "rsi_14",  # RSI
    "bias_10",  # 10日乖离率
    "roc_12",  # 12日变动率
    "vol_ma_20",  # 20日均量
    "amount_ma_10",  # 10日均额
]


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: 构建精简面板 (只含 seed + returns)
# ═══════════════════════════════════════════════════════════════════════════


def step1_build_panel():
    """
    从因子缓存读取指定日期的数据, 只保留 SEED_FACTORS + returns 列。

    为什么不用全量面板:
      全量 172+ 列中, GA 的 _random_individual() 只从
      base_factors（即 seed）中选变量做组合, 其余列完全不参与生成。
      但全部列会被注入 eval context → 浪费内存和 IO。
    """
    from analysis_v2.factors.base import FactorRegistry

    # 检查哪些 seed 因子在 FactorRegistry 中已注册
    available_seed = []
    for f in SEED_FACTORS:
        try:
            FactorRegistry.get(f)
            available_seed.append(f)
        except ValueError:
            pass
    print(f"[1/5] Seed 因子: {len(available_seed)}/{len(SEED_FACTORS)} 个可用")

    # 读取因子缓存 parquet 文件构建精简面板
    from analysis_v2.mining.factor_panel import build_factor_panel

    panel = build_factor_panel("2025-12-01", "2026-04-30", max_symbols=100)

    # 只保留 seed 因子 + returns
    keep_cols = [c for c in available_seed if c in panel.columns] + ["returns"]
    panel = panel[keep_cols]

    # 过滤全空行
    panel = panel.dropna(subset=keep_cols[:-1], how="all")

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dates = panel.index.get_level_values("date").nunique()
    print(
        f"      精简面板: {panel.shape[0]}行, {n_sym}股, {n_dates}天, {len(available_seed)}个因子"
    )
    return panel, available_seed


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: 生成组合表达式
# ═══════════════════════════════════════════════════════════════════════════


def step2_generate(panel, seed):
    """
    用 FactorGenerator 对 seed 做三种组合:
      1. 二元运算:  (ma_10 / rsi_14), (market_cap + pe_ratio), ...
      2. 统计变换:  log(market_cap), sqrt(pe_ratio), sma(rsi_14, 5), ...
      3. 指标组合:  (ma_10 / SMA(close, 5)), (pe_ratio * RSI(close, 14)), ...

    seed 不是随机种子，是**组合原料**。
    """
    from analysis_v2.mining.generator import FactorGenerator

    gen = FactorGenerator()
    exprs = gen.generate_all(seed, max_combinations=50)

    # 去除重复表达式
    seen = set()
    unique = []
    for e in exprs:
        if e not in seen:
            seen.add(e)
            unique.append(e)

    print(f"[2/5] 生成组合: {len(unique)} 个唯一表达式 (从 {len(seed)} 个 seed)")
    return unique


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: 评估候选表达式
# ═══════════════════════════════════════════════════════════════════════════


def step3_evaluate(panel, seed, expressions):
    """
    用截面 IC 评估每个候选, 然后做相关性去重。

    eval 上下文:
      - seed 因子列：panel 中对应的 Series
      - 辅助函数: log, sqrt, abs, rank (匹配 GA 的 _safe_* 版本)
      - 注意: 表达式中的变量名必须出现在 seed 中 (或 eval 上下文中)
    """
    from analysis_v2.core.ic_core import cross_sectional_ic, ic_ir, ic_mean

    # returns 面板: MultiIndex (date, symbol) → date × symbol
    ret = (
        panel["returns"]
        .groupby(level=["date", "symbol"])
        .first()
        .unstack(level="symbol")
    )

    # eval 上下文
    safe = {}
    for col in panel.columns:
        safe[col] = panel[col]
    safe.update(
        {
            "np": np,
            "pd": pd,
            "abs": abs,
            "log": lambda x: np.log(np.abs(x).replace(0, np.nan).clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
            "rank": lambda x: x.rank(pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
            "sma": lambda s, w: s.rolling(w, min_periods=1).mean(),
            "ema": lambda s, w: s.ewm(span=w, min_periods=1).mean(),
            "std": lambda s, w: s.rolling(w, min_periods=1).std(),
            "SMA": lambda s, w: s.rolling(w, min_periods=1).mean(),
            "EMA": lambda s, w: s.ewm(span=w, min_periods=1).mean(),
        }
    )

    results = []
    for expr in expressions:
        try:
            val = eval(expr, {"__builtins__": {}}, safe)
            if not isinstance(val, pd.Series):
                continue
            fw = val.groupby(level=["date", "symbol"]).first().unstack(level="symbol")
            fw = fw.ffill().bfill().fillna(0)
            ic = cross_sectional_ic(fw, ret, min_stocks=5).dropna()
            if len(ic) < 3:
                continue
            results.append(
                {
                    "expression": expr,
                    "ic_mean": round(ic_mean(ic), 4),
                    "ic_ir": round(ic_ir(ic), 4),
                }
            )
        except Exception:
            continue

    results.sort(key=lambda x: abs(x["ic_ir"]), reverse=True)
    print(f"[3/5] 评估: {len(expressions)}候选 → {len(results)}有效, Top5:")
    for r in results[:5]:
        print(
            f"      IC_IR={r['ic_ir']:+6.4f}  IC={r['ic_mean']:+6.4f}  {r['expression']}"
        )

    # IC 相关性去重 (>0.7 的冗余丢弃)
    keep, kept_ics = [], []
    for r in results:
        val = safe.get(
            r["expression"].split("(")[0] if "(" in r["expression"] else None
        )
        # 重新计算因子值用于去重
        try:
            val = eval(r["expression"], {"__builtins__": {}}, safe)
            fw = val.groupby(level=["date", "symbol"]).first().unstack(level="symbol")
            fw = fw.ffill().bfill().fillna(0)
            ic = cross_sectional_ic(fw, ret, min_stocks=5).dropna()
            redundant = False
            for kic in kept_ics:
                common = ic.dropna().align(kic.dropna(), join="inner")
                if len(common[0]) >= 10 and abs(common[0].corr(common[1])) > 0.7:
                    redundant = True
                    break
            if not redundant:
                keep.append(r)
                kept_ics.append(ic)
            else:
                print(f"        (去重: {r['expression']} 与已有候选相关 > 0.7)")
        except Exception:
            keep.append(r)

    print(f"      去重后: {len(keep)} 个")
    return keep


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: 注册到 FactorRegistry
# ═══════════════════════════════════════════════════════════════════════════


def step4_register(candidates):
    """
    注册最佳候选到 FactorRegistry, 使之:
      - 出现在 FactorRegistry.list_factors() 中
      - 可被批量计算和持久化 (get_dynamic_factors)
      - 可被 FactorAPI 查询
    """
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.factors.compound import (
        CompoundExpressionFactor,
        resolve_dependencies,
    )

    if not candidates:
        print("[4/5] 无有效候选")
        return []

    best = candidates[:5]
    registered = []
    for i, r in enumerate(best):
        name = f"seed_champion_{i + 1}"
        expr = r["expression"]
        deps = resolve_dependencies(expr)

        try:
            FactorRegistry.get(name)
            print(f"      {name} 已存在, 跳过")
            registered.append(name)
            continue
        except ValueError:
            pass

        factor = CompoundExpressionFactor(
            name=name,
            expression=expr,
            description=f"Seed champion (IC_IR={r['ic_ir']})",
            category="champion",
            dependencies=deps,
        )
        FactorRegistry.register(name, factor)
        print(f"      ✓ {name:<20} IC_IR={r['ic_ir']:+.4f}  {expr}")
        registered.append(name)

    print(f"[4/5] 已注册 {len(registered)} 个冠军因子到 FactorRegistry")
    return registered


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: 验证
# ═══════════════════════════════════════════════════════════════════════════


def step5_verify(names):
    from analysis_v2.factors.base import FactorRegistry

    print("\n[5/5] 验证:")

    # 5a. 列注册表
    all_champs = FactorRegistry.list_factors(category="champion")
    print(f"      冠军因子总数: {len(all_champs)}")

    # 5b. 验证注册的因子可检索
    if names:
        print(f"      验证 {len(names)} 个冠军可通过 FactorRegistry.get() 检索...")
        for name in names[:3]:
            factor = FactorRegistry.get(name)
            print(
                f"        {name:<20} {'✓ 可检索' if factor else '✗ 未找到'}  category={getattr(factor, 'category', '?')}"
            )

    # 5c. 动态因子列表包含冠军
    from analysis_v2.factor_compute.config import get_dynamic_factors

    dynamic = get_dynamic_factors(exclude_categories={"intraday"})
    found = [n for n in names if n in dynamic]
    print(f"      get_dynamic_factors() 包含 {len(found)}/{len(names)} 个冠军 ✓")

    # 保存报告
    out_dir = Path(__file__).parent / "demo_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "seed_factors": SEED_FACTORS,
        "n_generated": "见 step3",
        "registered_champions": names,
    }
    (out_dir / "mining_champions_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"      报告: {out_dir / 'mining_champions_report.json'}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    print("研究挖掘完整示例 — 精简流程 (仅 Seed)")
    print("=" * 60)

    panel, seed = step1_build_panel()
    exprs = step2_generate(panel, seed)
    candidates = step3_evaluate(panel, seed, exprs)
    registered = step4_register(candidates)
    step5_verify(registered)

    print(f"\n{'=' * 60}")
    print(f"完成。共发现 {len(registered)} 个冠军因子")
    print(f"Seed 因子 ({len(seed)} 个): {seed}")
    print("使用:")
    print("  from analysis_v2.factors.base import FactorRegistry")
    print("  FactorRegistry.list_factors(category='champion')")
    print("=" * 60)


if __name__ == "__main__":
    main()
