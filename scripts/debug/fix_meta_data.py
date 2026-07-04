#!/usr/bin/env python3
"""下载所有缺失的 meta 数据到 data_cache/market_data/meta/

下载的表：
- stock_info: 股票基础信息（名称、上市日期、市场等）
- trading_calendar: 交易日历
- industry: 行业分类（申万一级）
- concept_list + concept_member: 概念板块
- dividend: 分红数据
- etf_list, fund_list, lof_list: 基金列表
- st_history: ST 标记历史
- name_history: 股票简称变更历史
- convert_bond_list: 可转债列表
"""

import os
import sys
import time
from datetime import datetime
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
from analysis_v2.data.tushare_adapter import TushareDataSource

MARKET_DATA_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
META_DIR = os.path.join(MARKET_DATA_DIR, "meta")

ts = TushareDataSource()


def save_meta(table_name, df, desc=""):
    """保存 meta 数据为 parquet"""
    if df is None or len(df) == 0:
        print(f"  ⚠️  {table_name}: 无数据可保存")
        return

    table_dir = os.path.join(META_DIR, table_name)
    os.makedirs(table_dir, exist_ok=True)

    # 删除旧文件
    for f in os.listdir(table_dir):
        if f.endswith(".parquet") or f.endswith(".pq"):
            os.remove(os.path.join(table_dir, f))

    # 保存新文件
    fp = os.path.join(table_dir, f"{table_name}.parquet")
    df.to_parquet(fp, index=False)
    print(f"  ✅ {table_name}: {len(df)} rows saved ({desc})")


def download_stock_info():
    """下载所有股票的 stock_info"""
    print("\n📋 Stock Info...")
    try:
        pro = ts._pro
        df = pro.stock_basic()
        print(f"  从 tushare 获取到 {len(df)} 只股票")
        
        # 标准化列名
        df = df.rename(columns={
            "ts_code": "ts_code",
            "symbol": "symbol",
            "name": "name",
            "area": "area",
            "industry": "industry",
            "market": "market",
            "list_date": "list_date",
            "act_name": "actual_controller",
            "act_ent_type": "controller_type",
        })
        
        # 确保 symbol 是 6 位字符串
        df["symbol"] = df["symbol"].astype(str).str.zfill(6)
        
        save_meta("stock_info", df, f"{len(df)} stocks")
    except Exception as e:
        print(f"  ❌ stock_info 下载失败: {e}")


def download_trading_calendar():
    """下载交易日历"""
    print("\n📅 Trading Calendar...")
    try:
        cal = ts.get_trading_calendar("2000-01-01", None)
        df = pd.DataFrame({"cal_date": cal})
        df["cal_date"] = df["cal_date"].dt.strftime("%Y-%m-%d")
        df["is_trading_day"] = True
        save_meta("trading_calendar", df, f"{len(df)} trading days")
    except Exception as e:
        print(f"  ❌ trading_calendar 下载失败: {e}")


def download_industry():
    """下载行业分类"""
    print("\n🏭 Industry Classification...")
    try:
        # 先获取所有股票代码
        pro = ts._pro
        stocks = pro.stock_basic()["symbol"].astype(str).str.zfill(6).tolist()
        
        # 分批查询行业分类 (每次最多500)
        all_data = []
        batch_size = 500
        for i in range(0, len(stocks), batch_size):
            batch = stocks[i:i+batch_size]
            try:
                df = ts.get_industry_classification(batch, "sw_l1")
                if df is not None and len(df) > 0:
                    all_data.append(df)
            except Exception as e:
                print(f"  批次 {i}-{i+batch_size}: 错误: {e}")
            time.sleep(0.1)  # 避免限流
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            result = result.drop_duplicates(subset="symbol")
            save_meta("industry", result, f"{len(result)} stocks")
        else:
            print("  ⚠️  industry: 无数据")
    except Exception as e:
        print(f"  ❌ industry 下载失败: {e}")


def download_concept():
    """下载概念板块数据"""
    print("\n💡 Concept Data...")
    try:
        pro = ts._pro
        # 概念列表
        concepts = pro.concept()
        if concepts is not None and len(concepts) > 0:
            concepts = concepts.rename(columns={"code": "concept_code", "name": "concept_name"})
            save_meta("concept_list", concepts, f"{len(concepts)} concepts")
            
            # 下载每个概念的成分股
            all_members = []
            concept_codes = concepts["concept_code"].tolist()
            for i, code in enumerate(concept_codes):
                try:
                    members = pro.concept_detail(id=code)
                    if members is not None and len(members) > 0:
                        members = members.rename(columns={"concept_name": "concept_name"})
                        members["concept_code"] = code
                        all_members.append(members)
                except Exception as e:
                    pass
                if (i + 1) % 50 == 0:
                    print(f"    已处理 {i+1}/{len(concept_codes)} 概念")
                time.sleep(0.05)
            
            if all_members:
                result = pd.concat(all_members, ignore_index=True)
                # 标准化 symbol
                if "symbol" in result.columns or "code" in result.columns:
                    if "symbol" not in result.columns:
                        result = result.rename(columns={"code": "symbol"})
                    result["symbol"] = result["symbol"].astype(str).str.zfill(6)
                save_meta("concept_member", result, f"{len(result)} records")
        else:
            print("  ⚠️  concept: 无数据")
    except Exception as e:
        print(f"  ❌ concept 下载失败: {e}")


def download_fund_lists():
    """下载基金/ETF/LOF 列表"""
    print("\n💰 Fund Lists...")
    
    try:
        etf_df = ts.get_etf_list()
        if etf_df is not None and len(etf_df) > 0:
            save_meta("etf_list", etf_df, f"{len(etf_df)} ETFs")
    except Exception as e:
        print(f"  ❌ etf_list: {e}")
    
    try:
        fund_df = ts.get_fund_list()
        if fund_df is not None and len(fund_df) > 0:
            save_meta("fund_list", fund_df, f"{len(fund_df)} funds")
    except Exception as e:
        print(f"  ❌ fund_list: {e}")
    
    try:
        lof_df = ts.get_lof_list()
        if lof_df is not None and len(lof_df) > 0:
            save_meta("lof_list", lof_df, f"{len(lof_df)} LOFs")
    except Exception as e:
        print(f"  ❌ lof_list: {e}")


def download_convert_bond_list():
    """下载可转债列表"""
    print("\n📜 Convertible Bond List...")
    try:
        df = ts.get_convert_bond_list()
        if df is not None and len(df) > 0:
            save_meta("convert_bond_list", df, f"{len(df)} bonds")
    except Exception as e:
        print(f"  ❌ convert_bond_list: {e}")


def download_dividend():
    """下载分红数据"""
    print("\n💰 Dividend Data...")
    try:
        pro = ts._pro
        stocks = pro.stock_basic()["symbol"].astype(str).str.zfill(6).tolist()
        
        all_data = []
        batch_size = 200
        for i in range(0, min(len(stocks), 1000), batch_size):  # 先处理前1000只
            batch = stocks[i:i+batch_size]
            for symbol in batch:
                try:
                    df = ts.get_dividend(symbol)
                    if df is not None and len(df) > 0:
                        df["symbol"] = symbol
                        all_data.append(df)
                except Exception as e:
                    pass
                time.sleep(0.05)
            print(f"    已处理 {min(i+batch_size, 1000)}/{min(len(stocks), 1000)} 只股票")
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            save_meta("dividend", result, f"{len(result)} records")
    except Exception as e:
        print(f"  ❌ dividend 下载失败: {e}")


def download_st_history():
    """下载 ST 标记历史"""
    print("\n⚠️  ST History...")
    try:
        st_list = ts.get_st_stocks()
        if st_list:
            df = pd.DataFrame({"symbol": st_list})
            save_meta("st_history", df, f"{len(df)} ST stocks")
    except Exception as e:
        print(f"  ❌ st_history: {e}")


def download_name_history():
    """下载股票简称变更历史（部分股票）"""
    print("\n🔄 Name History...")
    try:
        pro = ts._pro
        stocks = pro.stock_basic()["symbol"].astype(str).str.zfill(6).tolist()
        
        all_data = []
        for i, symbol in enumerate(stocks[:500]):  # 先处理前500只
            try:
                df = ts.get_name_history(symbol)
                if df is not None and len(df) > 0:
                    df["symbol"] = symbol
                    all_data.append(df)
            except:
                pass
            if (i + 1) % 100 == 0:
                print(f"    已处理 {i+1}/{min(500, len(stocks))} 只股票")
            time.sleep(0.05)
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            save_meta("name_history", result, f"{len(result)} records")
        else:
            print("  ⚠️  name_history: 无数据")
    except Exception as e:
        print(f"  ❌ name_history: {e}")


def main():
    print("=" * 60)
    print("  下载缺失的 Meta 数据")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    download_stock_info()
    download_trading_calendar()
    download_industry()
    download_concept()
    download_fund_lists()
    download_convert_bond_list()
    download_dividend()
    download_st_history()
    download_name_history()
    
    print("\n" + "=" * 60)
    print("  Meta 数据下载完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
