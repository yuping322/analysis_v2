"""Probe all reachable minute-timestamp sources for A-share announcements.

Independent research script. No imports from analysis_v2. Run as:
  uv run -q python scripts/debug/akshare_research/probe_sources.py
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProbeResult:
    name: str
    status: str
    rows: int = 0
    timestamp_field: str | None = None
    sample_raw: dict[str, Any] = field(default_factory=dict)
    note: str = ""


def _http_json(
    url: str,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    method: str = "GET",
    timeout: int = 30,
) -> tuple[int, dict | list | str, dict]:
    req = urllib.request.Request(url, headers=headers or {}, data=body, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8", errors="replace")
        try:
            return r.status, json.loads(text), dict(r.headers)
        except json.JSONDecodeError:
            return r.status, text, dict(r.headers)


# 1. Cninfo direct API (the legal disclosure platform)
def probe_cninfo() -> list[ProbeResult]:
    out: list[ProbeResult] = []
    # The cninfo eureka search endpoint
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Origin": "http://www.cninfo.com.cn",
        "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    }
    # market=SSE category=category_yjygjxz_szsh (业绩预告) date range
    import urllib.parse

    payload = urllib.parse.urlencode(
        {
            "stock": "600000,gsssh0600000",
            "searchkey": "业绩",
            "category": "category_yjbg_szsh;category_bndbg_szsh;category_yjygjxz_szsh;category_yjdbg_szsh;category_yjkb_szsh",
            "seDate": "2026-07-15~2026-07-23",
            "pageNum": "1",
            "pageSize": "10",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "true",
        }
    ).encode("utf-8")
    try:
        _status, js, _ = _http_json(
            "http://www.cninfo.com.cn/new/hisAnnouncement/query",
            headers=headers,
            body=payload,
            method="POST",
        )
        if isinstance(js, dict):
            announce = js.get("announcements", []) or []
            if announce:
                sample = announce[0]
                keys = list(sample.keys())
                # Look for any time/timestamp field
                ts_keys = [
                    k
                    for k in keys
                    if any(kw in k.lower() for kw in ("time", "date", "publish"))
                ]
                row0 = {k: sample[k] for k in keys}
                out.append(
                    ProbeResult(
                        name="cninfo_eureka_query",
                        status="ok",
                        rows=len(announce),
                        timestamp_field=ts_keys[0] if ts_keys else None,
                        sample_raw=row0,
                        note=f"keys={keys}",
                    )
                )
            else:
                out.append(
                    ProbeResult(
                        name="cninfo_eureka_query",
                        status="empty",
                        rows=0,
                        sample_raw={"raw": js},
                    )
                )
        else:
            out.append(
                ProbeResult(
                    name="cninfo_eureka_query",
                    status="non_json",
                    sample_raw={"raw": str(js)[:500]},
                )
            )
    except Exception as e:
        out.append(
            ProbeResult(name="cninfo_eureka_query", status="error", note=str(e)[:300])
        )
    return out


# 2. Eastmoney detail page (parse HTML for minute timestamp)
def probe_eastmoney_detail() -> list[ProbeResult]:
    out: list[ProbeResult] = []
    # Use the announcement IDs we already have in cache
    import urllib.parse

    urls = [
        (
            "000709_河钢",
            "https://data.eastmoney.com/notices/detail/000709/AN202607231827291234.html",
        ),
        (
            "920580_科创",
            "https://data.eastmoney.com/notices/detail/920580/AN202607231827289879.html",
        ),
        (
            "300857_协创",
            "https://data.eastmoney.com/notices/detail/300857/AN202607231827288451.html",
        ),
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml",
    }
    for name, url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as r:
                html = r.read().decode("utf-8", errors="replace")
            # Look for datetime patterns
            import re

            # JS-embedded datetime
            ts_pat = re.compile(r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}")
            matches = list(set(ts_pat.findall(html)))[:5]
            # Look for a label near a datetime
            label_pat = re.compile(
                r"(发布时间|披露时间|公告时间|publish_time|noticeTime|notice_time)[^<]{0,80}?(\d{4}-\d{2}-\d{2}[T\s]?\d{2}:\d{2}:\d{2})?",
                re.IGNORECASE,
            )
            label_matches = [
                (m.group(1), m.group(2)) for m in label_pat.finditer(html) if m.group(2)
            ][:5]
            out.append(
                ProbeResult(
                    name=f"eastmoney_detail/{name}",
                    status="ok" if html else "empty",
                    rows=len(matches),
                    timestamp_field="<inline>" if matches else None,
                    sample_raw={"matches": matches, "label_matches": label_matches[:3]},
                    note=f"html_len={len(html)}",
                )
            )
        except Exception as e:
            out.append(
                ProbeResult(
                    name=f"eastmoney_detail/{name}", status="error", note=str(e)[:300]
                )
            )
    return out


# 3. Eastmoney announcement API (used by eastmoney detail page)
def probe_eastmoney_announce_api() -> list[ProbeResult]:
    out: list[ProbeResult] = []
    # Eastmoney's announcement detail API
    # art_code is the AN202607231827291234 part
    test_url = "https://np-anotice-stock.eastmoney.com/api/security/ann?cb=jQuery1&sr=-1&page_size=50&page_index=1&ann_type=SHA&client_source=web&stock_list=000709&f_node=0&s_node=0"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Referer": "https://data.eastmoney.com/",
    }
    try:
        _status, text, _ = _http_json(test_url, headers=headers)
        # Strip JSONP wrapper
        if isinstance(text, str) and text.startswith("jQuery"):
            inner = text[text.index("(") + 1 : text.rindex(")")]
            js = json.loads(inner)
        else:
            js = text
        if isinstance(js, dict):
            data = js.get("data", {}).get("list", [])
            if data:
                keys = list(data[0].keys())
                ts_keys = [
                    k
                    for k in keys
                    if any(kw in k.lower() for kw in ("time", "date", "publish"))
                ]
                out.append(
                    ProbeResult(
                        name="eastmoney_ann_api",
                        status="ok",
                        rows=len(data),
                        timestamp_field=ts_keys[0] if ts_keys else None,
                        sample_raw={"keys": keys, "first": data[0]},
                    )
                )
            else:
                out.append(
                    ProbeResult(
                        name="eastmoney_ann_api", status="empty", sample_raw={"raw": js}
                    )
                )
        else:
            out.append(
                ProbeResult(
                    name="eastmoney_ann_api",
                    status="non_json",
                    sample_raw={"raw": str(text)[:500]},
                )
            )
    except Exception as e:
        out.append(
            ProbeResult(name="eastmoney_ann_api", status="error", note=str(e)[:300])
        )
    return out


# 4. AKShare's various interfaces
def probe_akshare() -> list[ProbeResult]:
    out: list[ProbeResult] = []
    import warnings

    warnings.filterwarnings("ignore")
    try:
        import akshare as ak
    except ImportError:
        out.append(ProbeResult(name="akshare", status="not_installed"))
        return out

    out.append(
        ProbeResult(
            name="akshare_version",
            status="info",
            sample_raw={"version": ak.__version__},
        )
    )

    interfaces = [
        (
            "stock_zh_a_disclosure_report_cninfo",
            lambda: ak.stock_zh_a_disclosure_report_cninfo(
                symbol="600000", start_date="20260715", end_date="20260723"
            ),
        ),
        (
            "stock_notice_report",
            lambda: ak.stock_notice_report(symbol="000709", date="2026-07-23"),
        ),
        (
            "stock_individual_notice_report",
            lambda: ak.stock_individual_notice_report(
                symbol="000709", date="2026-07-23"
            ),
        ),
        (
            "stock_lhb_detail_em",
            lambda: ak.stock_lhb_detail_em(start_date="20260715", end_date="20260723"),
        ),
        (
            "stock_lhb_jgstatistic_em",
            lambda: ak.stock_lhb_jgstatistic_em(
                start_date="20260715", end_date="20260723"
            ),
        ),
        ("stock_yjkb_em", lambda: ak.stock_yjkb_em(date="2026-07-23")),
        ("stock_yjyg_cninfo", lambda: ak.stock_yjyg_cninfo(date="2026-07-23")),
        ("stock_yjbb_em", lambda: ak.stock_yjbb_em(date="2026-07-23")),
    ]
    for name, fn in interfaces:
        try:
            df = fn()
            if df is None or df.empty:
                out.append(ProbeResult(name=f"akshare/{name}", status="empty", rows=0))
                continue
            cols = list(df.columns)
            ts_cols = [
                c
                for c in cols
                if any(
                    kw in c.lower() for kw in ("time", "date", "time", "时间", "日期")
                )
            ]
            sample = {c: df[c].iloc[0] for c in cols}
            # Check for non-zero time portions in any date-like column
            any_minute = False
            for c in cols:
                v = str(df[c].iloc[0])
                if ":" in v and len(v) >= 16:
                    any_minute = True
                    break
            out.append(
                ProbeResult(
                    name=f"akshare/{name}",
                    status="ok",
                    rows=len(df),
                    timestamp_field=ts_cols[0] if ts_cols else None,
                    sample_raw=sample,
                    note=f"columns_with_time_colon={any_minute}",
                )
            )
        except Exception as e:
            out.append(
                ProbeResult(name=f"akshare/{name}", status="error", note=str(e)[:200])
            )
    return out


def main() -> None:
    all_results: list[ProbeResult] = []
    all_results.extend(probe_cninfo())
    all_results.extend(probe_eastmoney_detail())
    all_results.extend(probe_eastmoney_announce_api())
    all_results.extend(probe_akshare())

    # Print summary
    print("=" * 80)
    print(f"Probe complete. {len(all_results)} sources tested.")
    print("=" * 80)
    for r in all_results:
        marker = "✓" if r.timestamp_field else "✗"
        print(
            f"  [{marker}] {r.name:<60} status={r.status:<10} rows={r.rows:<5} ts={r.timestamp_field}"
        )
        if r.sample_raw:
            sample_json = json.dumps(r.sample_raw, default=str, ensure_ascii=False)
            if len(sample_json) > 400:
                sample_json = sample_json[:400] + "..."
            print(f"      sample: {sample_json}")
        if r.note:
            print(f"      note: {r.note[:200]}")


if __name__ == "__main__":
    main()
