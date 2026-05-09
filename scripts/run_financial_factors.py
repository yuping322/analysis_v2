"""Run all 21 financial factors with pre-loaded cached data."""
import os
import sys
import time
import types

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
os.environ["OPCODE_CONCURRENCY"] = "1"

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout, force=True)

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.factors.base import FactorRegistry

FACTORS = [
    "cash_earnings_to_price_ratio","cash_rate_of_sales","cfo_to_ev",
    "goods_sale_and_service_render_cash_ttm","goods_service_cash_to_operating_revenue_ttm",
    "net_operate_cash_flow_to_asset","net_operate_cash_flow_to_net_debt",
    "net_operate_cash_flow_to_total_liability","net_operate_cash_flow_ttm",
    "net_operating_cash_flow_coverage","interest_carry_current_liability",
    "interest_free_current_liability","operating_liability","super_quick_ratio",
    "total_operating_cost_ttm","asset_turnover_ttm","net_profit_to_total_operate_revenue_ttm",
    "cashflow_per_share_ttm","net_operate_cash_flow_to_total_current_liability",
    "net_operate_cashflow_growth_rate","sales_growth",
]

DATE = "2026-04-29"

def main():
    logger = logging.getLogger(__name__)

    logger.info("Init data source...")
    init_data_source("data_cache/market_data")
    syms = get_commercial_symbols()
    logger.info("%d symbols", len(syms))

    ds = DataSourceContext.get_data_source()

    logger.info("Loading quarterly data...")
    t0 = time.time()
    bf = ds._manager.read("financial_balance", where={"report_type": "quarterly"})
    ic = ds._manager.read("financial_income", where={"report_type": "quarterly"})
    cf = ds._manager.read("financial_cashflow", where={"report_type": "quarterly"})
    logger.info("Loaded %d/%d/%d rows (%.0fs)", len(bf), len(ic), len(cf), time.time()-t0)

    def _keyed(d):
        if d.empty: return {}
        d = d.copy()
        d["report_date"] = pd.to_datetime(d["report_date"])
        return {s: g.set_index("report_date").sort_index() for s, g in d.groupby("symbol")}

    bm, im, cm = _keyed(bf), _keyed(ic), _keyed(cf)
    logger.info("Indexed %d/%d/%d symbols", len(bm), len(im), len(cm))

    def _cached(self, symbol, table="balance", period="quarterly"):
        if table == "balance": return bm.get(symbol, pd.DataFrame()).copy()
        if table == "income": return im.get(symbol, pd.DataFrame()).copy()
        if table == "cashflow": return cm.get(symbol, pd.DataFrame()).copy()
        return pd.DataFrame()

    ds.get_financial = types.MethodType(_cached, ds)

    # Also cache valuation data
    logger.info("Loading valuation data...")
    val_df = ds._manager.read("stock_valuation")
    val_df["date"] = pd.to_datetime(val_df["date"])
    val_map = {s: g.set_index("date").sort_index() for s, g in val_df.groupby("symbol")}
    logger.info("Cached %d symbols valuation", len(val_map))

    _orig_get_valuation = ds.get_valuation
    def _cached_valuation(self, symbol, start_date=None, end_date=None):
        df = val_map.get(symbol, pd.DataFrame()).copy()
        if df.empty:
            return df
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]
        return df
    ds.get_valuation = types.MethodType(_cached_valuation, ds)

    results = {}
    t0 = time.time()
    for i, name in enumerate(FACTORS):
        fac = FactorRegistry.get(name)
        t1 = time.time()
        try:
            df = fac.compute_batch(syms, end_date=DATE)
        except Exception as e:
            logger.warning("[%2d/21] %s: ERROR %s", i+1, name, e)
            continue
        if df is None or df.empty:
            valid = 0
        else:
            try:
                valid = sum(1 for c in df.columns if pd.notna(df.iloc[-1].get(c)))
            except Exception:
                valid = 0
        results[name] = df
        logger.info("[%2d/21] %s: %d/%d valid (%.0fs)",
                     i+1, name, valid, len(syms), time.time()-t1)

    elapsed = time.time() - t0
    logger.info("All factors: %.0fs (%.1f min)", elapsed, elapsed/60)

    # Merge and save
    logger.info("Saving...")
    store = FactorStore(CACHE_DIR / "factors")
    rows = {}
    for fn, df in results.items():
        if df is None or df.empty:
            continue
        last = df.iloc[-1]
        for s in df.columns:
            k = (DATE, s)
            if k not in rows:
                rows[k] = {"date": DATE, "symbol": s, **dict.fromkeys(FACTORS, np.nan)}
            rows[k][fn] = last.get(s, np.nan)

    flat = pd.DataFrame(list(rows.values()))
    store.merge_and_write(DATE, flat, meta={"note": "financial_factor_compute"})
    ok = sum(1 for c in FACTORS if c in flat.columns and flat[c].notna().any())
    nan = sum(1 for c in FACTORS if c in flat.columns and flat[c].isna().all())
    logger.info("Done: %d ok, %d all-nan (%.0fs total)", ok, nan, time.time()-t0)

if __name__ == "__main__":
    main()
