"""
v3 OSS 客户端

独立的 OSS bucket 初始化，从 .env 读取配置，不依赖 v2 模块。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import oss2

logger = logging.getLogger(__name__)


def _load_oss_credentials() -> tuple[str | None, str | None, str, str]:
    """
    从 .env 文件加载 OSS 凭证。
    
    Returns:
        tuple: (access_key_id, access_key_secret, endpoint, bucket_name)
    """
    # 查找 .env 文件（从当前文件所在目录向上查找项目根目录）
    current_file = Path(__file__).resolve()
    search_dir = current_file.parent
    
    # 向上查找包含 .env 的目录
    env_file = None
    while search_dir.parent != search_dir:  # 直到根目录
        candidate = search_dir / ".env"
        if candidate.exists():
            env_file = candidate
            break
        search_dir = search_dir.parent
    
    # 加载 .env 文件（如果存在）
    if env_file and env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file, override=True)
            logger.info(f"已从 .env 文件加载 OSS 配置: {env_file}")
        except ImportError:
            logger.warning("未安装 python-dotenv，将直接使用环境变量")
    else:
        logger.warning("未找到 .env 文件，将使用环境变量")
    
    # 从环境变量读取
    access_key_id = os.getenv("OSS_ACCESS_KEY_ID")
    access_key_secret = os.getenv("OSS_ACCESS_KEY_SECRET")
    endpoint = os.getenv("OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com")
    bucket_name = os.getenv("OSS_BUCKET_NAME", "test123432")
    
    return access_key_id, access_key_secret, endpoint, bucket_name


def _init_bucket() -> oss2.Bucket | None:
    """
    初始化 OSS Bucket 实例。
    
    Returns:
        oss2.Bucket 实例，如果凭证未配置则返回 None
    """
    access_key_id, access_key_secret, endpoint, bucket_name = _load_oss_credentials()
    
    if not access_key_id or not access_key_secret:
        logger.warning(
            "OSS 访问凭证未配置，bucket 初始化失败。"
            "请检查 .env 文件或环境变量中的 OSS_ACCESS_KEY_ID 和 OSS_ACCESS_KEY_SECRET"
        )
        return None
    
    auth = oss2.Auth(access_key_id, access_key_secret)
    bucket = oss2.Bucket(auth, endpoint, bucket_name)
    logger.info(f"v3 OSS 已初始化: endpoint={endpoint}, bucket={bucket_name}")
    
    return bucket


# 模块级别的 bucket 实例（延迟初始化）
_bucket: oss2.Bucket | None = None


def get_bucket() -> oss2.Bucket:
    """
    获取 OSS Bucket 实例（单例模式）。
    
    Returns:
        oss2.Bucket 实例
        
    Raises:
        RuntimeError: 如果 OSS 凭证未配置
    """
    global _bucket
    
    if _bucket is None:
        _bucket = _init_bucket()
        if _bucket is None:
            raise RuntimeError(
                "OSS bucket 初始化失败：凭证未配置。"
                "请在 .env 文件中设置 OSS_ACCESS_KEY_ID 和 OSS_ACCESS_KEY_SECRET"
            )
    
    return _bucket
