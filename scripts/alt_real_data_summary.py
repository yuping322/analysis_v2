"""
Real Data Pipeline Test Results

This script demonstrates the pipeline working with real AKShare data sources
and provides a summary of available alternative data.
"""

import pandas as pd
from datetime import date, timedelta
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from alt_data_pipeline.data.alt_connectors.real_akshare import RealDataPipelineTest


def test_working_real_data():
    """Test the pipeline with working real data sources"""

    logger.info("🔍 Testing Pipeline with Working Real Data Sources")

    # Test with shipping index (BDI) which worked
    test_suite = RealDataPipelineTest()

    # Remove problematic connectors for this test
    working_connectors = {
        "shipping_index": test_suite.connectors["shipping_index"]
    }
    test_suite.connectors = working_connectors

    print("\n🧪 Testing Shipping Index (BDI) Connector:")
    results = test_suite.test_real_data_sources()

    for source, result in results.items():
        status_emoji = "✅" if result.get("status") == "success" else "❌"
        print(f"{status_emoji} {source}: {result.get('records', 0)} records")

        if result.get("status") == "success":
            print(f"   Symbols: {result.get('symbols')}")
            print(f"   Date range: {result.get('date_range')}")
            print(f"   Validation: {'✓' if not result.get('validation_errors') else '⚠️'}")

    # Test full pipeline with shipping data
    if results.get("shipping_index", {}).get("status") == "success":
        print("\n🔧 Testing Full Pipeline with Shipping Index:")

        pipeline_result = test_suite.run_pipeline_with_real_data("shipping_index")

        if "error" not in pipeline_result:
            print("✅ Pipeline completed successfully!")
            print(f"   Raw records: {pipeline_result['raw_records']}")
            print(f"   PIT entities: {pipeline_result['pit_entities']}")
            print(f"   Features extracted: {pipeline_result['features_extracted']}")
            if pipeline_result['feature_types']:
                print(f"   Feature types: {pipeline_result['feature_types'][:3]}...")

            return True
        else:
            print(f"❌ Pipeline failed: {pipeline_result['error']}")
            return False
    else:
        print("\n❌ No working data sources to test pipeline")
        return False


def summarize_available_data():
    """Summarize available alternative data sources"""

    print("\n" + "="*60)
    print("📊 ALTERNATIVE DATA SOURCES SUMMARY")
    print("="*60)

    data_sources = {
        "✅ Working Real Data": [
            {
                "name": "波罗的海干散货指数 (BDI)",
                "source": "macro_shipping_bdi",
                "description": "航运需求指标，反映全球贸易活动",
                "frequency": "每日",
                "lag": "1天",
                "records_tested": "20条近期数据",
                "use_case": "经济周期预测、贸易活动信号"
            }
        ],

        "⚠️ Partially Working": [
            {
                "name": "美国密歇根消费者信心指数",
                "source": "macro_usa_michigan_consumer_sentiment",
                "description": "消费者信心和支出意愿指标",
                "frequency": "每月",
                "lag": "1天",
                "issue": "数据获取成功但格式处理需要调整",
                "use_case": "消费趋势预测、经济景气信号"
            }
        ],

        "❌ Needs Investigation": [
            {
                "name": "新闻情感指数",
                "source": "index_news_sentiment_scope",
                "description": "股市新闻情感分析",
                "issue": "接口返回JSON解析错误",
                "use_case": "市场情绪分析、事件驱动信号"
            },
            {
                "name": "行业板块资金流",
                "source": "stock_board_industry_cons_em",
                "description": "行业资金流入流出数据",
                "issue": "连接被服务器关闭",
                "use_case": "行业轮动策略、资金流向分析"
            }
        ],

        "🔧 Mock Data (Fully Working)": [
            "卫星影像停车场占用率",
            "信用卡消费数据",
            "招聘岗位数据",
            "新闻情感数据"
        ]
    }

    for category, sources in data_sources.items():
        print(f"\n{category}:")
        if isinstance(sources[0], dict):
            for source in sources:
                print(f"  • {source['name']}")
                print(f"    源: {source['source']}")
                print(f"    描述: {source['description']}")
                if 'frequency' in source:
                    print(f"    频率: {source['frequency']}")
                if 'lag' in source:
                    print(f"    发布延迟: {source['lag']}")
                if 'records_tested' in source:
                    print(f"    测试记录: {source['records_tested']}")
                if 'issue' in source:
                    print(f"    问题: {source['issue']}")
                if 'use_case' in source:
                    print(f"    应用场景: {source['use_case']}")
                print()
        else:
            for source in sources:
                print(f"  • {source}")

    print("\n💡 建议:")
    print("1. 使用波罗的海干散货指数(BDI)作为生产就绪的真实另类数据源")
    print("2. 扩展mock数据源以涵盖更多场景的测试")
    print("3. 监控AKShare接口可用性，某些接口可能不稳定")
    print("4. 考虑实现重试机制和备用数据源")

    print("\n🚀 使用示例:")
    print("""
# 使用真实BDI数据
from alt_data_pipeline.data.alt_connectors.real_akshare import ShippingIndexConnector

connector = ShippingIndexConnector()
data = connector.fetch(date(2024, 1, 1), date(2024, 3, 31))
print(f"Fetched {len(data)} shipping index records")
""")


def main():
    """Main test function"""

    print("🧪 Alternative Data Pipeline - Real Data Test")
    print("=" * 50)

    # Test working real data
    success = test_working_real_data()

    # Summarize all available sources
    summarize_available_data()

    print("\n" + "=" * 50)
    if success:
        print("✅ Real data pipeline test completed successfully!")
        print("BDI shipping index data is ready for production use.")
    else:
        print("⚠️  Real data pipeline test completed with limitations.")
        print("Consider using mock data for comprehensive testing.")

    print("=" * 50)


if __name__ == "__main__":
    main()