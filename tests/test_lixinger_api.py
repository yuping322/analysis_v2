#!/usr/bin/env python3
"""测试理杏仁各 API 接口的可用性（绕过代理）"""

import os
# 清除所有代理环境变量
for k in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'NO_PROXY', 'no_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(k, None)

import json
from analysis_v2.data.lixinger_adapter import LixingerClient

client = LixingerClient()

print(f"Token 配置: {'已配置' if client.is_available else '未配置'}")
print(f"代理环境: HTTP_PROXY={os.environ.get('HTTP_PROXY', '无')}")
if not client.is_available:
    print("请先在 config.py 或环境变量中设置 LIXINGER_TOKEN")
    exit(1)

# 测试用例
TEST_CASES = [
    # (API suffix, params, description)
    ("cn/company/candlestick", {"stockCode": "000001", "type": "prefix", "date": "latest"}, "股票日线(000001)"),
    ("cn/company/fundamental/non_financial", {"stockCodes": ["000001"], "metricsList": ["pe_ttm", "pb", "mc"], "date": "latest"}, "公司估值(000001)"),
    ("cn/company/fs/non_financial", {"stockCodes": ["000001"], "metricsList": ["q.ps.toi.t", "q.ps.ni.t"], "date": "latest"}, "财务报表(000001)"),
    ("cn/company/dividend", {"stockCode": "000001", "startDate": "2024-01-01", "endDate": "2025-12-31"}, "分红数据(000001)"),
    ("cn/company", {"stockCodes": ["000001"]}, "公司信息(000001)"),
    ("cn/company/industries", {"stockCodes": ["000001"]}, "行业分类(000001)"),
    ("cn/company/shareholders-num", {"stockCodes": ["000001"], "date": "latest"}, "股东人数(000001)"),
    ("cn/company/margin-trading-and-securities-lending", {"stockCode": "000001", "startDate": "2025-01-01", "endDate": "2025-12-31"}, "融资融券(000001)"),
    ("cn/index", {}, "指数列表"),
    ("cn/index/candlestick", {"stockCode": "000300", "startDate": "2025-01-01", "endDate": "2025-12-31"}, "指数日线(000300)"),
    ("cn/index/fundamental", {"stockCodes": ["000300"], "metricsList": ["pe_ttm.mcw", "pb.mcw"], "date": "latest"}, "指数估值(000300)"),
    ("cn/index/constituents", {"stockCodes": ["000300"], "date": "latest"}, "指数成分股(000300)"),
    ("cn/index/mutual-market", {"stockCode": "000300", "startDate": "2025-01-01"}, "互联互通(000300)"),
    ("macro/interest-rates", {"areaCode": "cn", "metricsList": ["rmb_bdirofi_d"]}, "宏观利率"),
    ("macro/price-index", {"areaCode": "cn", "metricsList": ["m.cpi.t"]}, "宏观价格指数(CPI)"),
    ("macro/money-supply", {"areaCode": "cn", "metricsList": ["m.m1.t"]}, "宏观货币供应"),
]

print("=" * 80)
print("理杏仁 API 可用性测试 (已禁用代理)")
print("=" * 80)

results = {"ok": 0, "error": 0, "empty": 0, "total": len(TEST_CASES)}

for i, (api, params, desc) in enumerate(TEST_CASES, 1):
    try:
        resp = client.query_api(api, params)
        code = resp.get("code", -1)
        data = resp.get("data", [])
        data_len = len(data) if data else 0

        if code == 1 and data_len > 0:
            status = "OK"
            results["ok"] += 1
            detail = f"返回 {data_len} 条"
        elif code == 1 and data_len == 0:
            status = "EMPTY"
            results["empty"] += 1
            detail = "无数据"
        else:
            status = "ERROR"
            results["error"] += 1
            detail = f"code={code}, msg={resp.get('msg', '')}"

        print(f"{i:2d}. [{status:5s}] {desc:30s} | {detail}")

    except Exception as e:
        results["error"] += 1
        print(f"{i:2d}. [ERR  ] {desc:30s} | {type(e).__name__}: {e}")

print("=" * 80)
print(f"总计: {results['total']} 个接口")
print(f"  正常: {results['ok']} ({results['ok']/results['total']*100:.0f}%)")
print(f"  空数据: {results['empty']}")
print(f"  报错/无权限: {results['error']}")
