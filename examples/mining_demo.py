"""
研究挖掘完整示例 — 端到端全流程：生成 → 评估 → 注册 → CLI可查。

运行后：
  analysis-v2 research champions     ← 能看到新注册的冠军因子
  analysis-v2 research champions --json  ← JSON格式
"""
import sys, json, warnings, logging
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.WARNING)

import numpy as np
import pandas as pd


def step1_build_panel():
    """构建真实因子面板"""
    from analysis_v2.mining.factor_panel import build_factor_panel

    panel = build_factor_panel("2025-04-01", "2025-05-30", max_symbols=200)
    base = [c for c in panel.columns if c != "returns"]
    ret = panel["returns"].groupby(level=["date", "symbol"]).first().unstack(level="symbol")
    print(f"[1/5] 因子面板: {panel.shape[0]}行, "
          f"{panel.index.get_level_values('date').nunique()}天, "
          f"{panel.index.get_level_values('symbol').nunique()}股, "
          f"{len(base)}个基础因子")
    return panel, base, ret


def step2_evaluate_base(panel, base, ret):
    """评估所有基础因子"""
    from analysis_v2.evaluation.ic_core import cross_sectional_ic, ic_mean, ic_ir

    results = []
    for f in base:
        fw = panel[f].groupby(level=["date", "symbol"]).first().unstack(level="symbol")
        ic = cross_sectional_ic(fw, ret, min_stocks=20).dropna()
        if len(ic) < 5: continue
        results.append({"factor": f, "ic_mean": ic_mean(ic), "ic_ir": ic_ir(ic)})
    results.sort(key=lambda x: abs(x["ic_ir"]), reverse=True)

    print(f"[2/5] 基础因子评估: {len(results)}个有效, Top3:")
    for r in results[:3]:
        print(f"      {r['factor']:<20} IC={r['ic_mean']:.4f}  IC_IR={r['ic_ir']:.4f}")
    return results


def step3_generate_and_evaluate(panel, base, ret):
    """FactorGenerator生成表达式 → 截面IC评估"""
    from analysis_v2.mining import FactorGenerator
    from analysis_v2.evaluation.ic_core import cross_sectional_ic, ic_mean, ic_ir

    seed = [f for f in ["market_cap", "pe_ratio", "ma_10", "rsi_14", "vol_ma_20", "amount_ma_10"] if f in base]
    gen = FactorGenerator()
    exprs = gen.generate_all(seed, max_combinations=20)

    for col in panel.columns:
        panel[col] = panel[col]

    safe = dict(panel)
    safe.update({
        "abs": abs, "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "rank": lambda x: x.rank(pct=True),
    })

    results = []
    for expr in exprs:
        try:
            val = eval(expr, {"__builtins__": {}}, safe)
            if not isinstance(val, pd.Series): continue
            fw = val.groupby(level=["date", "symbol"]).first().unstack(level="symbol")
            ic = cross_sectional_ic(fw, ret, min_stocks=20).dropna()
            if len(ic) < 5: continue
            results.append({
                "expression": expr, "ic_mean": round(ic_mean(ic), 4), "ic_ir": round(ic_ir(ic), 4),
            })
        except Exception:
            continue

    results.sort(key=lambda x: abs(x["ic_ir"]), reverse=True)
    print(f"[3/5] 生成+评估: {len(exprs)}个候选 → {len(results)}个有效, Top3:")
    for r in results[:3]:
        print(f"      {r['expression'][:50]:<52} IC_IR={r['ic_ir']:.4f}")
    return results


def step4_register_champions(expr_results):
    """将最佳表达式注册进 ChampionRegistry"""
    from analysis_v2.mining import ChampionRegistry

    registry = ChampionRegistry()
    best = expr_results[:5]

    champions = []
    for i, r in enumerate(best):
        champ = registry.register(
            name=f"demo_mining_{i+1}",
            expression=r["expression"],
            metrics={"IC_mean": r["ic_mean"], "IC_IR": r["ic_ir"]},
            generation=i + 1,
        )
        champions.append(champ)
        print(f"      ✓ {champ.name:<20} IC_IR={r['ic_ir']:.4f}  → 已注册")

    print(f"[4/5] 冠军注册: 已注册 {len(champions)} 个因子到 {registry.storage_path}/")
    return champions


def step5_verify_cli():
    """验证 CLI 可以看到新注册的冠军因子"""
    from analysis_v2.mining import ChampionRegistry

    registry = ChampionRegistry()
    all_c = registry.list_all()
    new_c = [c for c in all_c if c.name.startswith("demo_mining")]
    print(f"[5/5] CLI验证: 注册表共 {len(all_c)} 个因子, 其中新注册 {len(new_c)} 个")
    print(f"\n{'─'*60}")
    print("  验证命令:")
    print(f"    analysis-v2 research champions")
    print(f"    analysis-v2 research champions --json")
    print(f"{'─'*60}")
    return new_c


def main():
    print("研究挖掘完整示例 — 端到端全流程")
    print("=" * 60)

    panel, base, ret = step1_build_panel()

    base_results = step2_evaluate_base(panel, base, ret)

    expr_results = step3_generate_and_evaluate(panel, base, ret)

    new_champs = step4_register_champions(expr_results)

    verified = step5_verify_cli()

    # 保存报告
    out_dir = Path(__file__).parent / "demo_output"
    out_dir.mkdir(exist_ok=True)
    
    imported = []
    for c in verified:
        imported.append({
            "name": c.name, "expression": c.expression,
            "metrics": c.metrics, "generation": c.generation,
            "version": c.version, "status": c.status,
        })
    report = {
        "step1_panel": {"rows": panel.shape[0], "base_factors": len(base)},
        "step2_evaluated": len(base_results),
        "step3_generated_candidates": len(expr_results),
        "step4_registered": len(new_champs),
        "imported_champions": imported,
    }
    report_path = out_dir / "mining_champions_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果报告已保存: {report_path}")
    print("研究挖掘全流程完成")


if __name__ == "__main__":
    main()
