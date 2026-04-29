"""Configuration management for alt_data_pipeline.

Uses Pydantic BaseSettings for type-safe configuration with YAML and environment variables.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

try:
    from pydantic_settings import BaseSettings
    from pydantic import Field
except ImportError:
    # Fallback for older pydantic versions
    from pydantic import BaseSettings, Field


class DataSourceConfig(BaseSettings):
    """Data source configuration."""

    default_source: str = Field(default="auto", description="Default data source")
    adjust_type: str = Field(default="qfq", description="Default adjust type")
    industry_level: str = Field(default="sw_l1", description="Default industry level")

    # API keys
    tushare_token: Optional[str] = Field(default=None, description="Tushare API token")
    jk2bt_api_key: Optional[str] = Field(default=None, description="JK2BT API key")
    jk2bt_data_license: Optional[str] = Field(default=None, description="JK2BT data license")
    lixinger_token: Optional[str] = Field(default=None, description="Lixinger token")
    tickflow_api_key: Optional[str] = Field(default=None, description="TickFlow API key")

    # Timeouts and retries
    connect_timeout: int = Field(default=10, description="API connect timeout (seconds)")
    read_timeout: int = Field(default=30, description="API read timeout (seconds)")
    request_timeout: int = Field(default=15, description="API request timeout (seconds)")
    retry_max_attempts: int = Field(default=3, description="Max retry attempts")
    retry_delay: float = Field(default=1.0, description="Retry delay (seconds)")
    rate_limit_delay: float = Field(default=0.1, description="Rate limit delay (seconds)")
    batch_size: int = Field(default=50, description="API batch size")


class CacheConfig(BaseSettings):
    """Cache configuration."""

    max_items: int = Field(default=2000, description="Max cache items")
    ttl_seconds: int = Field(default=7200, description="Cache TTL in seconds")


class LoggingConfig(BaseSettings):
    """Logging configuration."""

    level: str = Field(default="INFO", description="Log level")
    to_console: bool = Field(default=True, description="Log to console")
    to_file: bool = Field(default=False, description="Log to file")
    max_bytes: int = Field(default=10 * 1024 * 1024, description="Max log file size")
    backup_count: int = Field(default=5, description="Log backup count")


class PathConfig(BaseSettings):
    """Path configuration."""

    project_root: Path = Field(default_factory=lambda: Path(__file__).parent.parent, description="Project root")
    cache_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data_cache", description="Cache directory")
    raw_cache_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data_cache" / "raw", description="Raw cache directory")
    factor_cache_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data_cache" / "factors", description="Factor cache directory")
    log_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "logs", description="Log directory")
    temp_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "tmp", description="Temp directory")


class TradingCalendarConfig(BaseSettings):
    """Trading calendar configuration."""

    days_per_year: int = Field(default=252, description="Trading days per year")
    days_per_month: int = Field(default=21, description="Trading days per month")
    days_per_quarter: int = Field(default=63, description="Trading days per quarter")
    timezone: str = Field(default="Asia/Shanghai", description="Timezone")


class IndicesConfig(BaseSettings):
    """Indices configuration."""

    default_benchmark: str = Field(default="000300.SH", description="Default benchmark index")
    main_indices: List[str] = Field(default=["000300.SH", "000016.SH", "000905.SH", "399006.SZ"], description="Main indices")
    index_map: Dict[str, str] = Field(default={
        "hs300": "000300.SH",
        "csi500": "000905.SH",
        "csi1000": "000852.SH",
        "zz800": "000906.SH",
        "zzqz": "000985.SH",
    }, description="Index code mapping")


class AppConfig(BaseSettings):
    """Main application configuration."""

    env: str = Field(default="prod", description="Environment")
    trust_env: bool = Field(default=True, description="Trust environment for requests")

    data_source: DataSourceConfig = Field(default_factory=DataSourceConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathConfig = Field(default_factory=PathConfig)
    trading_calendar: TradingCalendarConfig = Field(default_factory=TradingCalendarConfig)
    indices: IndicesConfig = Field(default_factory=IndicesConfig)

    class Config:
        env_prefix = "ALT_DATA_"
        env_nested_delimiter = "__"
        case_sensitive = False

        @classmethod
        def customise_sources(cls, init_settings, env_settings, file_secret_settings):
            return (init_settings, env_settings, file_secret_settings)


class ConfigLoader:
    """Configuration loader with YAML support."""

    def __init__(self, config_file: Optional[Path] = None):
        self.config_file = config_file or Path(__file__).parent.parent / "config.yaml"
        self._config: Optional[AppConfig] = None

    def load(self) -> AppConfig:
        """Load configuration from YAML file and environment variables."""
        if self._config is None:
            # Load from YAML if exists
            yaml_config = {}
            if self.config_file.exists():
                import yaml
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    yaml_config = yaml.safe_load(f) or {}

            # Create config with YAML defaults overridden by env vars
            self._config = AppConfig(**yaml_config)

        return self._config

    def reload(self) -> AppConfig:
        """Reload configuration."""
        self._config = None
        return self.load()

    @property
    def config(self) -> AppConfig:
        """Get current configuration."""
        return self.load()


# Global config instance
config_loader = ConfigLoader()
config = config_loader.config