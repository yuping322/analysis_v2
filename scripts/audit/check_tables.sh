#!/bin/bash
echo "=== 19张表的数据完整性检查 ==="
for t in stock_daily stock_valuation index_daily index_components money_flow north_money north_holdings finance_indicators financial_income financial_balance financial_cashflow industry stock_info trading_calendar shareholder analyst_forecast bond_yield macro_indicator dividend; do
  daily=$(find /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/"$t" -name "*.parquet" 2>/dev/null | wc -l | tr -d ' ')
  snap=$(find /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/snapshot/"$t" -name "*.parquet" 2>/dev/null | wc -l | tr -d ' ')
  meta=$(find /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/meta/${t}* 2>/dev/null | wc -l | tr -d ' ')
  
  s=""
  [ "$daily" != "0" ] && s="${s}daily:${daily}f "
  [ "$snap" != "0" ] && s="${s}snapshot:${snap}f "
  [ "$meta" != "0" ] && s="${s}meta:${meta}f "
  
  if [ -z "$s" ]; then
    echo "❌ $t — 无数据"
  else
    echo "✅ $t — $s"
  fi
done
