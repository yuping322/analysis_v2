"""端到端挖掘：用 build_factor_panel 跑 GA → 注册到 FactorRegistry"""
import sys, logging, time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
for lg in ["matplotlib", "deap", "duckdb"]:
    logging.getLogger(lg).setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED = [
    "ma_5", "ma_10", "ma_20", "rsi_14", "rsi_6",
    "macd_dif", "macd_dea", "macd_hist",
    "kdj_k", "kdj_d", "kdj_j",
    "boll_up", "boll", "boll_down", "boll_width",
    "bias_5", "bias_10", "bias_20",
    "atr_14",
    "volatility_20", "volatility_60",
    "roc_6", "roc_12", "roc_20",
    "vema_12", "vema_26",
    "vol_ma_5", "vol_ma_10", "vol_ma_20",
    "amount_ma_5", "amount_ma_10", "amount_ma_20",
]

def main():
    t0 = time.time()

    # ── 1. 构建面板 ──
    from analysis_v2.mining.factor_panel import build_factor_panel
    panel = build_factor_panel(
        "2026-03-01", "2026-04-30",
        max_symbols=500, return_horizon=1,
        winsorize=True, standardize=True,
    )

    avail = [c for c in SEED if c in panel.columns]
    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dates = panel.index.get_level_values("date").nunique()
    print(f"\n面板: {len(panel)}行, {n_sym}股, {n_dates}天, "
          f"全部列={len(panel.columns)}, seed可用={len(avail)}/{len(SEED)}")

    # ── 2. 运行 GA mining ──
    from analysis_v2.mining.orchestrator import run_mining_pipeline

    result = run_mining_pipeline({
        "data": panel,
        "return_column": "returns",
        "base_factors": avail,           # 只用 seed 因子
        "population_size": 30,
        "n_generations": 5,
        "top_k": 5,
        "correlation_threshold": 0.7,
        "evaluation_enabled": False,
        "min_ic": 0.0,
        "min_ic_ir": 0.0,
        "storage_path": "/tmp/champion_prod",
    })

    report = result.get("report", {})
    print(f"\n结果: {result.get('status')}")
    print(f"发现: {report.get('total_discovered', 0)} → "
          f"去重: {report.get('after_dedup', 0)} → "
          f"注册: {report.get('champions_registered', 0)}")
    for f in report.get("top_expressions", [])[:5]:
        print(f"  [#{f['rank']}] fitness={f['fitness']:.4f}  {f['expression']}")

    # ── 3. 验证 FactorRegistry ──
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.factors.champion_factors import sync_champions_to_factors
    from analysis_v2.factor_compute.config import get_dynamic_factors

    sync_champions_to_factors("/tmp/champion_prod/champions_registry.json")

    champs = FactorRegistry.list_factors(category="champion")
    print(f"\nFactorRegistry 冠军: {len(champs)}")
    for n in champs:
        f = FactorRegistry.get(n)
        print(f"  {n}: {f.expression}")

    dynamic = get_dynamic_factors(exclude_categories={"intraday"})
    in_dyn = sum(1 for n in champs if n in dynamic)
    print(f"\nget_dynamic_factors 包含: {in_dyn}/{len(champs)}")

    # 批量计算
    if champs:
        symbols = ["000001.SZ", "000002.SZ", "600000.SH"]
        results = FactorRegistry.compute_factors_batch(champs[:3], symbols, end_date="2026-04-30")
        for name in champs[:3]:
            df = results.get(name)
            if df is not None and not df.empty:
                nan_pct = df.isna().sum().sum() / max(df.size, 1) * 100
                print(f"  {name}: shape={df.shape}, NaN={nan_pct:.1f}%")
            else:
                print(f"  {name}: EMPTY")

    print(f"\n总耗时: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()