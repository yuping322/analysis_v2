"""JoinQuant CLI 数据源实现

通过调用 joinquant_data_cli.js 执行数据获取操作。
用于在本地环境（无 jqdata/jqdatasdk）下通过 Notebook 执行 API。

使用方法:
    from analysis_v2.data.joinquant_cli_adapter import JoinQuantCLIDataSource

    ds = JoinQuantCLIDataSource()
    df = ds.get_stock_daily("000001.XSHE", count=5)

环境变量:
    JOINQUANT_NOTEBOOK_URL     # Notebook URL
    JOINQUANT_CLI_PATH          # CLI 脚本路径 (可选)
"""

import json
import logging
import os
import re
import subprocess
from io import StringIO
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# 默认 CLI 路径
DEFAULT_CLI_PATH = "/Users/fengzhi/Downloads/git/testlixingren/skills/joinquant_notebook/data_source/joinquant_data_cli.js"


def _parse_df_from_string(data_str: str) -> pd.DataFrame:
    """从字符串解析 DataFrame"""
    lines = data_str.strip().split("\n")
    if not lines:
        return pd.DataFrame()

    # 尝试解析为制表符分隔的表格
    try:
        # 找到数据开始的位置（跳过索引列）
        headers = lines[0].split()
        if not headers:
            return pd.DataFrame()

        # 解析数据行
        data = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= len(headers):
                data.append(parts[:len(headers)])

        if data:
            return pd.DataFrame(data, columns=headers)
    except:
        pass

    return pd.DataFrame()


class JoinQuantCLIDataSource:
    """JoinQuant CLI 数据源

    通过调用 Node.js CLI 执行 JoinQuant Notebook API。
    适用于本地环境无 jqdata/jqdatasdk 的情况。
    """

    def __init__(
        self,
        cli_path: Optional[str] = None,
        notebook_url: Optional[str] = None,
        timeout_ms: int = 120000,
    ):
        """初始化 CLI 数据源

        Args:
            cli_path: joinquant_data_cli.js 路径，默认使用 skills/joinquant_notebook/data_source/
            notebook_url: Notebook URL，默认从环境变量 JOINQUANT_NOTEBOOK_URL 获取
            timeout_ms: 超时时间（毫秒），默认 120 秒
        """
        self.cli_path = cli_path or os.environ.get("JOINQUANT_CLI_PATH", DEFAULT_CLI_PATH)
        self.notebook_url = notebook_url or os.environ.get("JOINQUANT_NOTEBOOK_URL", "")
        self.timeout_ms = timeout_ms

        if not os.path.exists(self.cli_path):
            raise FileNotFoundError(f"CLI script not found: {self.cli_path}")

    def _call_cli(self, function_name: str, params: Dict[str, Any]) -> Any:
        """调用 CLI 并返回结果

        Args:
            function_name: API 函数名
            params: 参数字典

        Returns:
            解析后的结果（DataFrame, list, dict 等）

        Raises:
            RuntimeError: CLI 调用失败
        """
        # 构建命令
        node_cmd = [
            "node",
            self.cli_path,
            "--function", function_name,
            "--params", json.dumps(params, ensure_ascii=False),
        ]

        if self.notebook_url:
            node_cmd.extend(["--notebook-url", self.notebook_url])

        node_cmd.extend(["--timeout-ms", str(self.timeout_ms)])

        logger.debug(f"Executing: {' '.join(node_cmd)}")

        try:
            result = subprocess.run(
                node_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_ms // 1000 + 30,  # 加一些缓冲
                cwd=os.path.dirname(self.cli_path),
            )

            if result.returncode != 0:
                logger.error(f"CLI error: {result.stderr}")
                raise RuntimeError(f"CLI failed: {result.stderr}")

            # 解析输出
            output = result.stdout
            return self._parse_output(output)

        except subprocess.TimeoutExpired:
            raise RuntimeError(f"CLI timeout after {self.timeout_ms}ms")
        except Exception as e:
            raise RuntimeError(f"CLI call failed: {e}")

    def _parse_output(self, output: str) -> Any:
        """解析 CLI 输出

        输出格式:
            __RESULT_TYPE__DataFrame
            __RESULT_SHAPE__(5, 6)
            __RESULT_DATA__
            ...DataFrame string...

        Returns:
            DataFrame, dict, list 或 原始值
        """
        if not output.strip():
            return None

        # 清理输出 - 只保留最后一个 ======== 之后的内容
        lines = output.split('\n')
        clean_lines = []
        skip = False
        for line in lines:
            if '==========' in line and '执行结果' not in line:
                skip = True
            if skip:
                if '==========' in line and '执行结果' not in line:
                    skip = False
                continue
            clean_lines.append(line)

        output = '\n'.join(clean_lines)

        # 检查是否是错误
        if "__RESULT_ERROR__" in output:
            lines = output.split("\n")
            for i, line in enumerate(lines):
                if "__RESULT_ERROR__" in line:
                    error_msg = lines[i + 1] if i + 1 < len(lines) else "unknown error"
                    raise RuntimeError(f"API error: {error_msg}")

        # 解析结果
        if "__RESULT_TYPE__" in output:
            parts = output.split("__RESULT_DATA__")
            if len(parts) >= 2:
                header = parts[0].strip()
                data_str = parts[1].strip()

                if "DataFrame" in header:
                    return _parse_df_from_string(data_str)

                elif "dict" in header.lower():
                    try:
                        return json.loads(data_str)
                    except:
                        pass

                elif "list" in header.lower():
                    try:
                        return json.loads(data_str)
                    except:
                        pass

        return output

    # =========================================================================
    # 简化封装 - 直接映射到 CLI 方法
    # =========================================================================

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """获取单只股票的日线行情数据"""
        params = {"symbol": symbol}
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        if count:
            params["count"] = count
        params["adjust"] = adjust

        result = self._call_cli("get_stock_daily", params)
        if isinstance(result, pd.DataFrame):
            return result
        if isinstance(result, str):
            parsed = _parse_df_from_string(result)
            return parsed if not parsed.empty else pd.DataFrame()
        return pd.DataFrame()

    def get_all_securities(
        self,
        types: Optional[List[str]] = None,
        date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取股票列表"""
        params = {}
        if types:
            params["types"] = types
        else:
            params["types"] = ["stock"]
        if date:
            params["date"] = date

        result = self._call_cli("get_all_securities", params)
        if isinstance(result, pd.DataFrame):
            return result
        if isinstance(result, str):
            parsed = _parse_df_from_string(result)
            return parsed if not parsed.empty else pd.DataFrame()
        return pd.DataFrame()

    def get_trade_days(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DatetimeIndex:
        """获取交易日列表"""
        params = {}
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        if count:
            params["count"] = count

        result = self._call_cli("get_trade_days", params)
        if isinstance(result, list):
            return pd.DatetimeIndex(result)
        if isinstance(result, str):
            # 尝试解析
            try:
                # 简单的日期解析
                dates = re.findall(r'\d{4}-\d{2}-\d{2}', result)
                return pd.DatetimeIndex(dates)
            except:
                pass
        return pd.DatetimeIndex([])

    def get_index_stocks(self, index_symbol: str, date: Optional[str] = None) -> List[str]:
        """获取指数成分股"""
        params = {"index_symbol": index_symbol}
        if date:
            params["date"] = date

        result = self._call_cli("get_index_components", params)
        if isinstance(result, list):
            return result
        if isinstance(result, str):
            try:
                return json.loads(result)
            except:
                pass
        return []

    def get_industry(self, symbol: str) -> Dict:
        """获取股票行业信息"""
        params = {"symbol": symbol}
        result = self._call_cli("get_stock_industry", params)
        if isinstance(result, dict):
            return result
        if isinstance(result, str):
            try:
                return json.loads(result)
            except:
                pass
        return {}

    def get_money_flow(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """获取资金流向"""
        params = {"symbol": symbol}
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

        result = self._call_cli("get_money_flow", params)
        if isinstance(result, pd.DataFrame):
            return result
        if isinstance(result, str):
            parsed = _parse_df_from_string(result)
            return parsed if not parsed.empty else pd.DataFrame()
        return pd.DataFrame()

    def get_price(
        self,
        security: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        frequency: str = "daily",
    ) -> pd.DataFrame:
        """获取行情数据 (get_price 的简化封装)"""
        if frequency == "daily":
            return self.get_stock_daily(security, start_date, end_date, count)
        # 其他频率暂不支持
        return pd.DataFrame()

    def get_index_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
    ) -> pd.DataFrame:
        """获取指数日线行情"""
        params = {"symbol": symbol}
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        if count:
            params["count"] = count

        result = self._call_cli("get_index_daily", params)
        if isinstance(result, pd.DataFrame):
            return result
        if isinstance(result, str):
            parsed = _parse_df_from_string(result)
            return parsed if not parsed.empty else pd.DataFrame()
        return pd.DataFrame()

    # =========================================================================
    # 测试方法
    # =========================================================================

    def test_connection(self) -> bool:
        """测试连接是否正常"""
        try:
            df = self.get_all_securities(["stock"], "2024-01-02")
            return not df.empty
        except:
            return False


# ============================================================
# 测试函数
# ============================================================

def test_cli_source():
    """测试 CLI 数据源"""
    import os

    notebook_url = os.environ.get("JOINQUANT_NOTEBOOK_URL", "")
    cli_path = os.environ.get(
        "JOINQUANT_CLI_PATH",
        DEFAULT_CLI_PATH
    )

    if not notebook_url:
        print("错误: 请设置 JOINQUANT_NOTEBOOK_URL 环境变量")
        print("示例: export JOINQUANT_NOTEBOOK_URL='https://www.joinquant.com/user/xxxx/notebooks/test.ipynb'")
        return

    ds = JoinQuantCLIDataSource(
        cli_path=cli_path,
        notebook_url=notebook_url,
        timeout_ms=120000,
    )

    print("测试 JoinQuant CLI 数据源...")
    print(f"CLI: {cli_path}")
    print(f"Notebook: {notebook_url}")

    # 测试 get_all_securities
    print("\n1. 测试 get_all_securities...")
    try:
        df = ds.get_all_securities(["stock"], "2024-01-02")
        print(f"   结果: {df.shape}")
        print(df.head(2))
    except Exception as e:
        print(f"   错误: {e}")

    # 测试 get_stock_daily
    print("\n2. 测试 get_stock_daily...")
    try:
        df = ds.get_stock_daily("000001.XSHE", count=5)
        print(f"   结果: {df.shape}")
        print(df.head(2))
    except Exception as e:
        print(f"   错误: {e}")

    # 测试 get_trade_days
    print("\n3. 测试 get_trade_days...")
    try:
        dates = ds.get_trade_days("2024-01-01", "2024-01-10")
        print(f"   结果: {len(dates)} 个交易日")
        print(list(dates))
    except Exception as e:
        print(f"   错误: {e}")

    # 测试 get_index_stocks
    print("\n4. 测试 get_index_stocks...")
    try:
        stocks = ds.get_index_stocks("000300.XSHG")
        print(f"   结果: {len(stocks)} 只成分股")
        print(f"   前5只: {stocks[:5]}")
    except Exception as e:
        print(f"   错误: {e}")

    # 测试 get_industry
    print("\n5. 测试 get_industry...")
    try:
        ind = ds.get_industry("000001.XSHE")
        print(f"   结果: {ind}")
    except Exception as e:
        print(f"   错误: {e}")

    print("\n测试完成!")


if __name__ == "__main__":
    test_cli_source()