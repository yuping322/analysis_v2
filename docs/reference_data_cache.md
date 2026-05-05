# 参考数据定期更新方案

## 背景

当前系统中部分数据接口更新不频繁，但每次天级因子计算都会重复调用。这类数据适合作为**基础参考数据**定期更新、持久化缓存，而非每次实时查询。

## 需要缓存的数据

| 数据项 | 接口 | 更新频率 | 当前调用方式 | 说明 |
|--------|------|---------|-------------|------|
| **行业分类** | `get_industry_classification()` | 月 | DataLoader 每次加载都调用 | 申万行业映射，用于因子中性化 |
| **指数成分股** | `get_index_components()` | 月 | DataLoader + risk.py + api/core.py | 沪深300/中证500等成分股 |

### 明确不缓存的数据

| 数据项 | 原因 |
|--------|------|
| ~~股票基础信息~~ | 已加载但因子计算未实际使用，行业分类有独立接口 |
| ~~交易日历~~ | AKShare 内置新浪数据，一次返回全部，无需缓存 |
| ~~分红/分析师/股东~~ | 天级获取，不属于参考数据 |

## 数据使用位置

### 行业分类

```
factors/pipeline.py:185  →  get_industry_classification(symbols)
daily_job/data_loader.py:448  →  get_industry_classification(symbols)
factors/base.py:64  →  get_industry_classification(symbols)
```

用于因子中性化时的行业分组。

### 指数成分股

```
factors/risk.py:317  →  get_index_components(index_code, end_date)
factors/api/core.py:275  →  get_index_component("000300.XSHG", date=date)
daily_job/data_loader.py:387  →  get_index_components(idx, date)
```

用于确定股票池（沪深300成分股等）。

## 方案设计

### 目录结构

```
analysis_v2/
├── data_cache/
│   └── reference/                    # 新增：参考数据缓存目录
│       ├── industry.parquet          # 行业分类缓存
│       └── index_components.parquet  # 指数成分股缓存
├── reference_data/                   # 新增：更新工具模块
│   ├── __init__.py
│   ├── config.py
│   ├── updater.py
│   └── cli.py
└── daily_job/
    └── data_loader.py                # 修改：优先读缓存
```

### 缓存格式

**industry.parquet**
```
symbol      industry    industry_code
000001.SZ   银行        801780
000002.SZ   房地产      801180
```

**index_components.parquet**
```
index_symbol    symbol      date
000300.SH       000001.SZ   2026-04-25
000300.SH       000002.SZ   2026-04-25
000905.SH       000001.SZ   2026-04-25
```

### DataLoader 集成（修改 data_loader.py）

在 `_load_industry()` 和 `_load_index_components()` 中增加缓存优先逻辑：

```python
from pathlib import Path

REF_DATA_DIR = Path(__file__).parent.parent.parent / "data_cache" / "reference"

class DataLoader:
    
    def _load_industry(self, symbols: List[str]) -> pd.DataFrame:
        # 1. 优先读缓存
        cache_file = REF_DATA_DIR / "industry.parquet"
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            if not df.empty:
                return df[df["symbol"].isin(symbols)].copy()
        
        # 2. 缓存不存在时 fallback 到 API
        logger.info("Loading industry classification from API...")
        try:
            df = get_industry_classification(symbols)
            if df is not None and not df.empty:
                return df.copy()
        except Exception as e:
            logger.warning("Failed to load industry: %s", e)
        return pd.DataFrame()
    
    def _load_index_components(self, date: str) -> pd.DataFrame:
        # 1. 优先读缓存
        cache_file = REF_DATA_DIR / "index_components.parquet"
        if cache_file.exists():
            return pd.read_parquet(cache_file)
        
        # 2. fallback 到 API
        logger.info("Loading index components from API...")
        rows = []
        for idx in INDICES:
            try:
                components = get_index_components(idx, date)
                for symbol in components:
                    rows.append({"index_symbol": idx, "symbol": symbol})
            except Exception as e:
                logger.debug("Failed to load index components for %s: %s", idx, e)
        
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
```

**优点**：
- 对现有因子代码完全透明
- cache miss 时自动 fallback，不影响正常运行
- 改动集中在 data_loader.py，无需新增抽象层

### 手动更新工具

#### config.py

```python
"""参考数据更新配置"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
REF_DATA_DIR = PROJECT_ROOT / "data_cache" / "reference"

# 需要缓存的指数
INDICES = [
    "000300.SH",   # 沪深300
    "000016.SH",   # 上证50
    "000905.SH",   # 中证500
    "399006.SZ",   # 创业板指
]

# 默认股票池（用于行业分类逐只查询）
# 可替换为全市场股票列表
DEFAULT_SYMBOLS = [
    "000001.SZ", "000002.SZ", "600000.SH",
]
```

#### updater.py

```python
"""参考数据更新器"""
import logging
from datetime import datetime
from typing import List
import pandas as pd

from ..data import get_industry_classification, get_index_components
from .config import REF_DATA_DIR, INDICES, DEFAULT_SYMBOLS

logger = logging.getLogger(__name__)

REF_DATA_DIR.mkdir(parents=True, exist_ok=True)


def update_industry(symbols: List[str] = None) -> dict:
    """更新行业分类缓存"""
    symbols = symbols or DEFAULT_SYMBOLS
    logger.info("Updating industry classification for %d symbols...", len(symbols))
    
    df = get_industry_classification(symbols)
    if df is None or df.empty:
        return {"status": "error", "reason": "no data returned"}
    
    cache_file = REF_DATA_DIR / "industry.parquet"
    df.to_parquet(cache_file, index=False)
    
    logger.info("Industry cache saved: %s (%d rows)", cache_file, len(df))
    return {
        "status": "success",
        "category": "industry",
        "rows": len(df),
        "file": str(cache_file),
        "updated_at": datetime.now().isoformat(),
    }


def update_index_components(date: str = None, indices: List[str] = None) -> dict:
    """更新指数成分股缓存"""
    date = date or datetime.now().strftime("%Y-%m-%d")
    indices = indices or INDICES
    
    logger.info("Updating index components for date=%s...", date)
    
    rows = []
    errors = []
    for idx in indices:
        try:
            components = get_index_components(idx, date)
            for symbol in components:
                rows.append({"index_symbol": idx, "symbol": symbol, "date": date})
            logger.info("  %s: %d components", idx, len(components))
        except Exception as e:
            errors.append({"index": idx, "error": str(e)})
            logger.warning("  %s failed: %s", idx, e)
    
    if not rows:
        return {"status": "error", "reason": "no data returned", "errors": errors}
    
    df = pd.DataFrame(rows)
    cache_file = REF_DATA_DIR / "index_components.parquet"
    df.to_parquet(cache_file, index=False)
    
    logger.info("Index components cache saved: %s (%d rows)", cache_file, len(df))
    return {
        "status": "success",
        "category": "index_components",
        "rows": len(df),
        "indices": len(indices),
        "file": str(cache_file),
        "date": date,
        "updated_at": datetime.now().isoformat(),
        "errors": errors,
    }


def update_all(symbols: List[str] = None, date: str = None, force: bool = False) -> dict:
    """更新所有参考数据"""
    results = {}
    
    results["industry"] = update_industry(symbols)
    results["index_components"] = update_index_components(date)
    
    success = all(r["status"] == "success" for r in results.values())
    return {
        "status": "success" if success else "partial",
        "results": results,
        "updated_at": datetime.now().isoformat(),
    }


def get_status() -> dict:
    """查看缓存状态"""
    status = {}
    
    industry_file = REF_DATA_DIR / "industry.parquet"
    if industry_file.exists():
        stat = industry_file.stat()
        df = pd.read_parquet(industry_file)
        status["industry"] = {
            "exists": True,
            "rows": len(df),
            "symbols": df["symbol"].nunique() if "symbol" in df.columns else 0,
            "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "file_size_mb": round(stat.st_size / 1024 / 1024, 2),
        }
    else:
        status["industry"] = {"exists": False}
    
    index_file = REF_DATA_DIR / "index_components.parquet"
    if index_file.exists():
        stat = index_file.stat()
        df = pd.read_parquet(index_file)
        status["index_components"] = {
            "exists": True,
            "rows": len(df),
            "indices": df["index_symbol"].nunique() if "index_symbol" in df.columns else 0,
            "date": df["date"].iloc[0] if "date" in df.columns else "unknown",
            "updated_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "file_size_mb": round(stat.st_size / 1024 / 1024, 2),
        }
    else:
        status["index_components"] = {"exists": False}
    
    return status
```

#### cli.py

```python
"""参考数据更新 CLI

Usage:
    python -m analysis_v2.reference_data.cli status
    python -m analysis_v2.reference_data.cli update
    python -m analysis_v2.reference_data.cli update --force
    python -m analysis_v2.reference_data.cli update --industry
    python -m analysis_v2.reference_data.cli update --index-components
    python -m analysis_v2.reference_data.cli update --date 2026-04-25
"""

import argparse
import sys
import logging
import json

from .updater import update_all, update_industry, update_index_components, get_status


def cmd_status():
    status = get_status()
    print("\n参考数据缓存状态")
    print("=" * 50)
    for name, info in status.items():
        if info["exists"]:
            print(f"\n{name}:")
            for k, v in info.items():
                print(f"  {k}: {v}")
        else:
            print(f"\n{name}: 未缓存")
    print()


def cmd_update(args):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    if args.industry and not args.index_components:
        result = update_industry()
    elif args.index_components and not args.industry:
        result = update_index_components(date=args.date)
    else:
        result = update_all(date=args.date)
    
    print(f"\n更新结果: {json.dumps(result, indent=2, ensure_ascii=False, default=str)}\n")
    return 0 if result.get("status") == "success" else 1


def main():
    parser = argparse.ArgumentParser(description="参考数据定期更新工具")
    subparsers = parser.add_subparsers(dest="command")
    
    # status
    subparsers.add_parser("status", help="查看缓存状态")
    
    # update
    update_parser = subparsers.add_parser("update", help="更新参考数据")
    update_parser.add_argument("--date", type=str, help="指数成分股查询日期")
    update_parser.add_argument("--industry", action="store_true", help="仅更新行业分类")
    update_parser.add_argument("--index-components", action="store_true", help="仅更新指数成分股")
    update_parser.add_argument("--force", action="store_true", help="强制更新（忽略缓存）")
    
    args = parser.parse_args()
    
    if args.command == "status":
        cmd_status()
    elif args.command == "update":
        sys.exit(cmd_update(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
```

## 使用方式

### 1. 首次全量更新

```bash
# 更新行业分类 + 指数成分股
python -m analysis_v2.reference_data.cli update

# 指定日期更新指数成分股
python -m analysis_v2.reference_data.cli update --date 2026-04-25
```

### 2. 定期更新（建议每月执行一次）

```bash
# 查看缓存状态
python -m analysis_v2.reference_data.cli status

# 更新到期的数据
python -m analysis_v2.reference_data.cli update
```

### 3. 单独更新某项

```bash
# 仅更新行业分类
python -m analysis_v2.reference_data.cli update --industry

# 仅更新指数成分股
python -m analysis_v2.reference_data.cli update --index-components
```

### 4. 配合 crontab 自动更新

```cron
# 每月1号凌晨2点更新参考数据
0 2 1 * * cd /path/to/analysis_v2 && python -m analysis_v2.reference_data.cli update
```

### 5. 日常因子计算（无需修改）

```bash
# DataLoader 自动优先读取缓存，cache miss 时 fallback 到 API
python -m analysis_v2.daily_job.runner --date 2026-04-25
```

## 与现有架构的关系

```
外部 API (巨潮资讯/同花顺)
    |
    | 手动触发，每月1-2次
    v
reference_data/updater.py
    |
    | 写入 Parquet
    v
data_cache/reference/
    ├── industry.parquet
    └── index_components.parquet
    |
    | 每次因子计算时读取
    v
daily_job/data_loader.py  ← 修改：优先读缓存，fallback 到 API
    |
    v
FactorComputer → 因子计算
```

## 注意事项

1. **行业分类**：申万行业分类通常每季度或半年调整一次，月度更新足够
2. **指数成分股**：沪深300/中证500等每半年调仓（6月和12月），但日常可能有临时调整，月度更新较安全
3. **缓存失效**：如果数据源 API 返回格式变化，删除 `data_cache/reference/` 下的 parquet 文件后重新更新即可
4. **股票池扩展**：当股票池扩大时，需要重新运行 `update --industry` 以覆盖新股票的行业信息
