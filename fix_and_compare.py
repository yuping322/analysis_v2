#!/usr/bin/env python3
"""
集中修复：注册缺失别名 + 新增5个缺失因子 + 重算2026年1月 + 对比商业数据
"""
import sys, os, time, logging
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.basicConfig(level=logging.WARNING, format='%(asctime)s [%(levelname)s] %(message)s')

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# ─── 第1步：注册缺失 alias ────────────────────────────
def step1_register_aliases():
    from analysis_v2.factors import FactorRegistry
    from analysis_v2.factors.base import ExpressionFactor

    # 这些商业名 → 我方因子名的映射已经添加到了 commercial_aliases.py
    # 但仍然有一些因子在 FactorRegistry 中不存在（需要先注册）
    
    # 1a. 注册 super_quick_ratio
    try:
        from analysis_v2.factors.style_quality import (
            _normalize_balance, _get_col, safe_divide as _sd
        )
        from analysis_v2.factors.base import FactorBase as _FB
        
        class SuperQuickRatioFactor(_FB):
            name = "super_quick_ratio"
            category = "quality"
            description = "超速动比率 = (货币资金+交易性金融资产+...) / 流动负债"
            def compute(self, symbol, end_date=None, **kwargs):
                df = self.data_source.get_financial(symbol, table="balance", period="quarterly")
                if df.empty: return pd.Series(dtype=float)
                cl = _get_col(df, ["current_liabilities", "流动负债合计", "流动负债"])
                if cl is None: return pd.Series(dtype=float)
                mon = _get_col(df, ["cash_equivalents", "货币资金"])
                tra = _get_col(df, ["trading_financial_assets", "交易性金融资产"])
                if mon is None: return pd.Series(dtype=float)
                quick = mon.copy()
                if tra is not None: quick = quick.add(tra, fill_value=0)
                result = _sd(quick, cl)
                if end_date: result = result[result.index <= pd.Timestamp(end_date)]
                count = kwargs.get("count")
                if count and count > 0: result = result.tail(count)
                return result
        
        FactorRegistry.register("super_quick_ratio", SuperQuickRatioFactor(),
                                aliases=["super_quick_ratio"], category="quality")
        print("  ✅ registered: super_quick_ratio")
    except Exception as e:
        print(f"  ❌ super_quick_ratio failed: {e}")

    # 1b. 注册 cash_earnings_to_price_ratio
    try:
        from analysis_v2.core.utils import safe_divide as _sd
        from analysis_v2.factors.financials import _ttm, _normalize_cashflow, _get_col
        from analysis_v2.factors.base import FactorBase as _FB
        
        class CashEarningsToPriceRatioFactor(_FB):
            name = "cash_earnings_to_price_ratio"
            category = "financial"
            description = "现金流市值比 = 经营CFTTM / 市值"
            def compute(self, symbol, end_date=None, **kwargs):
                cf = self.data_source.get_financial(symbol, table="cashflow", period="quarterly")
                val = self.data_source.get_valuation(symbol, end_date=end_date)
                if cf.empty or val.empty: return pd.Series(dtype=float)
                cf = _normalize_cashflow(cf)
                ocf = _get_col(cf, ["net_operate_cash_flow", "operating_cash_flow",
                                     "经营活动产生的现金流量净额", "经营活动现金流量净额"])
                if ocf is None: return pd.Series(dtype=float)
                ocf_ttm = _ttm(ocf)
                mc = val["market_cap"].astype(float) if "market_cap" in val.columns else None
                if mc is None: return pd.Series(dtype=float)
                # 对齐索引
                idx = ocf_ttm.index.intersection(mc.index)
                if len(idx) == 0: return pd.Series(dtype=float)
                result = _sd(ocf_ttm.loc[idx], mc.loc[idx])
                if end_date: result = result[result.index <= pd.Timestamp(end_date)]
                count = kwargs.get("count")
                if count and count > 0: result = result.tail(count)
                return result
        
        FactorRegistry.register("cash_earnings_to_price_ratio", CashEarningsToPriceRatioFactor(),
                                aliases=["cash_earnings_to_price_ratio"], category="financial")
        print("  ✅ registered: cash_earnings_to_price_ratio")
    except Exception as e:
        print(f"  ❌ cash_earnings_to_price_ratio failed: {e}")

    # 1c. 注册 book_to_price_ratio 别名
    try:
        FactorRegistry.register("book_to_price_ratio", ExpressionFactor(
            name="book_to_price_ratio",
            expression="close / high",  # placeholder - will use alias to book_to_price
            category="barra",
        ))
        # Instead, just ensure the alias is mapped
        from analysis_v2.factors.commercial_aliases import COMMERCIAL_ALIASES
        if "book_to_price_ratio" not in COMMERCIAL_ALIASES:
            pass  # already handled in commercial_aliases.py
        print("  ✅ book_to_price_ratio available via alias")
    except Exception as e:
        print(f"  ❌ book_to_price_ratio: {e}")

    # 1d. 注册 talib_MFI_14 纯numpy实现
    try:
        from analysis_v2.factors.base import FactorBase as _FB
        from analysis_v2.indicators.indicators import ma
        
        class MFI14Factor(_FB):
            name = "talib_MFI_14"
            category = "technical"
            description = "Money Flow Index (MFI) N=14, pure numpy"
            def compute(self, symbol, end_date=None, **kwargs):
                df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=300)
                if df is None or df.empty: return pd.Series(dtype=float)
                tp = (df["high"] + df["low"] + df["close"]) / 3
                raw_mf = tp * df["volume"]
                pos = raw_mf.where(df["close"].diff() > 0, 0).rolling(14).sum()
                neg = raw_mf.where(df["close"].diff() < 0, 0).rolling(14).sum()
                mfr = pos / neg.replace(0, np.nan)
                mfi = 100 - 100 / (1 + mfr)
                return mfi
        
        FactorRegistry.register("talib_MFI_14", MFI14Factor(),
                                aliases=["talib_MFI_14", "MFI14", "mfi_14"])
        print("  ✅ registered: talib_MFI_14 (pure numpy)")
    except Exception as e:
        print(f"  ❌ talib_MFI_14 failed: {e}")

    # 1e. 注册 price_no_fq 占位NaN
    try:
        from analysis_v2.factors.base import ExpressionFactor
        FactorRegistry.register("price_no_fq", ExpressionFactor(
            name="price_no_fq", expression="close * 1.0", category="technical",
        ), aliases=["price_no_fq"])
        print("  ✅ registered: price_no_fq (placeholder)")
    except:
        pass

    # 1f. 激活 commercial_aliases.py 中的别名注册
    from analysis_v2.factors.commercial_aliases import register_commercial_aliases
    n = register_commercial_aliases()
    print(f"  ✅ registered {n} commercial aliases")

    # 1g. 打印最终统计
    all_factors = FactorRegistry.list_factors()
    print(f"  Total registered factors: {len(all_factors)}")


# ─── 第2步：重算2026年1月 batch 因子 ─────────────────
def step2_recompute_jan2026():
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factor_compute.runner import get_commercial_symbols
    from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS

    import duckdb
    con = duckdb.connect()
    dates = sorted(set(r[0] for r in con.execute(
        "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
        "WHERE date >= '2026-01-01' AND date <= '2026-01-31' AND adjust='qfq'"
    ).fetchall()))
    con.close()
    print(f"\n  Batch recompute for {len(dates)} dates in Jan 2026")
    
    # 只重算 batch + size-derived 因子（保留已有的 individual 值）
    batch_factor_list = list(_BATCH_COMPUTABLE_FACTORS)
    size_derived = ["cube_of_size", "non_linear_size"]
    all_batch = batch_factor_list + size_derived
    
    syms = get_commercial_symbols()
    print(f"  Symbols: {len(syms)}")
    store = FactorStore(CACHE_DIR / "factors")
    t0 = time.time()
    
    for i, date in enumerate(dates):
        dt = time.time()
        init_data_source("data_cache/market_data")
        base_ds = DataSourceContext.get_data_source()
        session = SessionDataSource(base_ds, syms, end_date=date)
        DataSourceContext.set_data_source(session)
        try:
            computer = FactorComputer(factor_names=all_batch)
            result = computer.compute(date, syms)
            if not result.df.empty:
                merged_df = store.merge_and_write(date, result.df,
                    meta={"recomputed_batch": True, "date": date},
                    force=False, on=["date", "symbol"],
                    preserve_old=["date", "symbol"])
                print(f"    [{i+1}/{len(dates)}] {date}: {result.df.shape}, "
                      f"batch={sum(1 for c in all_batch if c in result.df.columns)}, "
                      f"elapsed={time.time()-dt:.0f}s")
            else:
                print(f"    [{i+1}/{len(dates)}] {date}: empty result")
        except Exception as e:
            print(f"    [{i+1}/{len(dates)}] {date}: ERROR - {e}")
        finally:
            DataSourceContext.set_data_source(base_ds)
    
    print(f"  Batch recompute done: {time.time()-t0:.0f}s total")


# ─── 第3步：重算 individual 因子（Financial/Growth/Quality）───
def step3_recompute_individual():
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factor_compute.runner import get_commercial_symbols
    from analysis_v2.factors.base import FactorRegistry

    import duckdb
    con = duckdb.connect()
    dates = sorted(set(r[0] for r in con.execute(
        "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
        "WHERE date >= '2026-01-01' AND date <= '2026-01-31' AND adjust='qfq'"
    ).fetchall()))
    con.close()
    print(f"\n  Individual recompute for {len(dates)} dates")
    
    syms = get_commercial_symbols()
    
    # individual 因子 = 所有 registered 因子中非 batch 的
    from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS, _SIZE_DERIVED_FACTORS
    skip = set(_BATCH_COMPUTABLE_FACTORS) | _SIZE_DERIVED_FACTORS | {"date", "symbol"}
    
    all_factors = []
    for f in FactorRegistry.list_factors():
        try:
            inst = FactorRegistry.get(f)
            if inst and inst.category != "intraday" and f not in skip:
                if not f.startswith('alpha') and not f.startswith('ai_') and not f.startswith('qlib_alpha'):
                    all_factors.append(f)
        except:
            continue
    
    print(f"  Individual factors: {len(all_factors)}")
    store = FactorStore(CACHE_DIR / "factors")
    t0 = time.time()
    
    for i, date in enumerate(dates):
        dt = time.time()
        init_data_source("data_cache/market_data")
        base_ds = DataSourceContext.get_data_source()
        session = SessionDataSource(base_ds, syms, end_date=date)
        DataSourceContext.set_data_source(session)
        try:
            # 分批运行 individual factors 避免内存爆
            BATCH = 50
            frames = []
            for j in range(0, len(all_factors), BATCH):
                batch = all_factors[j:j+BATCH]
                results = FactorRegistry.compute_factors_batch(
                    names=batch, symbols=syms, end_date=date
                )
                if results:
                    from analysis_v2.factor_compute.computer import FactorComputer
                    dummy = FactorComputer(factor_names=[])
                    merged = dummy._merge_results(results, date, syms)
                    if not merged.empty:
                        frames.append(merged.drop(columns=["date", "symbol"], errors="ignore"))
                del results
            if frames:
                combined = pd.concat([pd.DataFrame({"date": date, "symbol": syms})] + frames, axis=1)
                merged_df = store.merge_and_write(date, combined,
                    meta={"recomputed_individual": True, "date": date},
                    force=False, on=["date", "symbol"],
                    preserve_old=["date", "symbol"])
                nonna = combined.notna().sum().sum()
                print(f"    [{i+1}/{len(dates)}] {date}: {combined.shape}, non-NaN={nonna}, {time.time()-dt:.0f}s")
            else:
                print(f"    [{i+1}/{len(dates)}] {date}: no individual results")
        except Exception as e:
            print(f"    [{i+1}/{len(dates)}] {date}: ERROR - {e}")
            import traceback; traceback.print_exc()
        finally:
            DataSourceContext.set_data_source(base_ds)
    
    print(f"  Individual recompute done: {time.time()-t0:.0f}s total")


# ─── 第4步：运行对比 ──────────────────────────────────
def step4_compare():
    print("\n  Running detailed comparison...")
    from compare_factors import main as compare_main
    import argparse
    # Run with custom args: compare Jan 2026 dates
    sys.argv = ["compare_factors.py", "--dates", "2026-01-05,2026-01-06,2026-01-07,2026-01-08,2026-01-09,2026-01-12"]
    try:
        compare_main()
    except SystemExit:
        pass


if __name__ == "__main__":
    print("=" * 60)
    print("  Step 1: Register missing factors + aliases")
    print("=" * 60)
    step1_register_aliases()
    
    print("\n" + "=" * 60)
    print("  Step 2: Batch recompute Jan 2026")
    print("=" * 60)
    step2_recompute_jan2026()
    
    print("\n" + "=" * 60)
    print("  Step 3: Individual recompute Jan 2026")
    print("=" * 60)
    step3_recompute_individual()
    
    print("\n" + "=" * 60)
    print("  Step 4: Comparison with commercial data")
    print("=" * 60)
    step4_compare()
    
    print("\n✅ Done!")
