#!/usr/bin/env python3
"""
因子随机抽样验证脚本 - 执行版
"""
import json
import logging
import os
import sys
import traceback
from datetime import datetime

# 设置路径
sys.path.insert(0, os.getcwd())
os.environ.setdefault('ANALYSIS_DATA_DIR', os.path.join(os.getcwd(), 'data_cache'))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    # 加载抽样结果
    with open('sampled_factors.json', 'r') as f:
        data = json.load(f)
    
    sampled_factors = data['factors']
    test_dates = data['test_dates']
    
    logger.info(f"加载了 {len(sampled_factors)} 个抽样因子")
    logger.info(f"测试日期: {test_dates}")
    
    # 导入因子模块
    from analysis_v2.factors import FactorAPI
    
    api = FactorAPI()
    
    # 获取因子注册表
    from analysis_v2.factors.base import FactorRegistry
    
    results = []
    security = "000001.XSHE"
    
    for factor_name, cat in sampled_factors:
        logger.info(f"验证因子: {factor_name}")
        try:
            factor = FactorRegistry.get(factor_name)
            if factor is None:
                results.append({
                    'factor': factor_name,
                    'category': cat,
                    'status': 'P0',
                    'error': '因子未找到（可能未注册）'
                })
                continue
            
            # 尝试计算
            try:
                result = api.get_factors(
                    securities=[security],
                    factors=[factor_name],
                    start_date=test_dates[0],
                    end_date=test_dates[-1],
                )
                
                # 提取数据
                if hasattr(result, 'to_wide'):
                    df = result.to_wide()
                else:
                    df = result
                
                if df is None or df.empty:
                    results.append({
                        'factor': factor_name,
                        'category': cat,
                        'status': 'P1',
                        'error': '返回空数据'
                    })
                    continue
                
                # 检查 NaN 比例
                if hasattr(df, 'isna'):
                    nan_ratio = df.isna().sum().sum() / (df.shape[0] * df.shape[1])
                else:
                    nan_ratio = 0
                
                results.append({
                    'factor': factor_name,
                    'category': cat,
                    'status': 'PASS',
                    'nan_ratio': nan_ratio,
                    'shape': df.shape if hasattr(df, 'shape') else 'N/A'
                })
                
            except Exception as e:
                results.append({
                    'factor': factor_name,
                    'category': cat,
                    'status': 'P0',
                    'error': str(e)[:200]
                })
                
        except Exception as e:
            results.append({
                'factor': factor_name,
                'category': cat,
                'status': 'P0',
                'error': f"导入失败: {str(e)[:100]}"
            })
    
    # 保存结果
    with open('validation_results.json', 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 统计
    p0 = sum(1 for r in results if r['status'] == 'P0')
    p1 = sum(1 for r in results if r['status'] == 'P1')
    p2 = sum(1 for r in results if r['status'] == 'P2')
    passed = sum(1 for r in results if r['status'] == 'PASS')
    
    logger.info(f"验证完成: PASS={passed}, P0(崩溃)={p0}, P1(错误)={p1}, P2(边界)={p2}")
    
    return results

if __name__ == "__main__":
    main()
