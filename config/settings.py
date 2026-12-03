"""全局配置模块

通过环境变量与 .env 文件集中管理数据源 Token、Redis 连接等配置。
所有配置项均预留默认值，便于快速启动。
"""
import os
from dataclasses import dataclass, field
from typing import Optional

try:
    from dotenv import load_dotenv
    # 从项目根目录读取 .env
    _env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    load_dotenv(_env_path)
except ImportError:
    pass


def _env(key: str, default: str = "") -> str:
    """读取环境变量，返回字符串"""
    return os.getenv(key, default)


def _env_bool(key: str, default: bool = True) -> bool:
    """读取布尔型环境变量"""
    return _env(key, str(default)).lower() in ("1", "true", "yes", "y")


@dataclass
class Settings:
    """全局配置容器

    通过 get_settings() 获取单例，方便各模块读取统一配置。
    所有字段均支持通过环境变量覆盖，便于部署到不同环境。
    """
    # ===== 数据源 =====
    # 数据源类型：akshare（免 Token）或 tushare（需 Token）
    DATA_SOURCE: str = field(default_factory=lambda: _env("DATA_SOURCE", "akshare"))

    # Tushare Pro Token（仅当 DATA_SOURCE=tushare 时必填）
    TUSHARE_TOKEN: Optional[str] = field(default_factory=lambda: _env("TUSHARE_TOKEN") or None)

    # ===== Redis 缓存 =====
    REDIS_URL: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    USE_CACHE: bool = field(default_factory=lambda: _env_bool("USE_CACHE", True))

    # 实时数据缓存有效期（秒）
    REALTIME_CACHE_TTL: int = field(default_factory=lambda: int(_env("REALTIME_CACHE_TTL", "10")))
    # 历史数据缓存有效期（秒），默认 12 小时
    HISTORY_CACHE_TTL: int = field(default_factory=lambda: int(_env("HISTORY_CACHE_TTL", "43200")))

    # ===== 默认标的 =====
    DEFAULT_ETF_CODE: str = field(default_factory=lambda: _env("DEFAULT_ETF_CODE", "510300"))

    # ===== 日志 =====
    LOG_LEVEL: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    # ===== 强化学习（预留，后续步骤使用） =====
    RL_ALGO: str = field(default_factory=lambda: _env("RL_ALGO", "PPO"))
    RL_WINDOW: int = field(default_factory=lambda: int(_env("RL_WINDOW", "20")))
    RL_INITIAL_BALANCE: float = field(default_factory=lambda: float(_env("RL_INITIAL_BALANCE", "100000")))

    # ===== 消息推送 =====
    NOTIFY_ENABLED: bool = field(default_factory=lambda: _env_bool("NOTIFY_ENABLED", False))
    NOTIFY_WEBHOOK_URL: str = field(default_factory=lambda: _env("NOTIFY_WEBHOOK_URL", ""))
    NOTIFY_SERVERCHAN_KEY: str = field(default_factory=lambda: _env("NOTIFY_SERVERCHAN_KEY", ""))
    NOTIFY_BARK_URL: str = field(default_factory=lambda: _env("NOTIFY_BARK_URL", ""))

    # ===== 因子库 / 多因子选股 =====
    # 默认核心因子池（多因子选股默认勾选的因子）
    FACTOR_DEFAULT_POOL: str = field(default_factory=lambda: _env(
        "FACTOR_DEFAULT_POOL",
        "ret_20,ma_deviation,vol_20,atr_percent,volume_ratio,obv_trend,rsi,macd",
    ))
    # 因子截面数据默认前视期（IC 分析默认持有天数）
    FACTOR_FORWARD_DAYS: int = field(default_factory=lambda: int(_env("FACTOR_FORWARD_DAYS", "5")))
    # 多因子选股默认 Top N
    FACTOR_TOP_N: int = field(default_factory=lambda: int(_env("FACTOR_TOP_N", "3")))
    # 多因子选股默认调仓间隔（交易日）
    FACTOR_REBALANCE_DAYS: int = field(default_factory=lambda: int(_env("FACTOR_REBALANCE_DAYS", "5")))
    # 因子数据缓存有效期（秒），默认 24 小时
    FACTOR_CACHE_TTL: int = field(default_factory=lambda: int(_env("FACTOR_CACHE_TTL", "86400")))

    # ===== API / CORS =====
    # 允许的跨域来源白名单（逗号分隔）。默认仅本地开发来源。
    # 生产环境务必改成实际的前端域名，不要使用 *
    CORS_ALLOW_ORIGINS: str = field(default_factory=lambda: _env(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:3000,http://localhost:8080,http://127.0.0.1:3000,http://127.0.0.1:8080",
    ))

    # ===== 模拟盘 =====
    PAPER_TRADING_DIR: str = field(default_factory=lambda: _env(
        "PAPER_TRADING_DIR",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"),
    ))
    PAPER_INITIAL_CAPITAL: float = field(default_factory=lambda: float(_env("PAPER_INITIAL_CAPITAL", "100000")))

    # ===== 券商实盘 =====
    BROKER_TYPE: str = field(default_factory=lambda: _env("BROKER_TYPE", "sim"))
    BROKER_ACCOUNT_ID: str = field(default_factory=lambda: _env("BROKER_ACCOUNT_ID", ""))
    BROKER_ALLOW_LIVE: bool = field(default_factory=lambda: _env_bool("BROKER_ALLOW_LIVE", False))
    BROKER_QMT_PATH: str = field(default_factory=lambda: _env("BROKER_QMT_PATH", ""))

    # ===== 策略寻优 =====
    OPTUNA_N_TRIALS: int = field(default_factory=lambda: int(_env("OPTUNA_N_TRIALS", "50")))
    OPTUNA_OBJECTIVE: str = field(default_factory=lambda: _env("OPTUNA_OBJECTIVE", "sharpe"))

    # ===== LLM（AI 策略生成器） =====
    # 优先读 LLM_API_KEY；未设置时回退到统一的 ARK_API_KEY 环境变量
    LLM_API_KEY: str = field(default_factory=lambda: _env("LLM_API_KEY") or _env("ARK_API_KEY"))
    LLM_BASE_URL: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    LLM_MODEL: str = field(default_factory=lambda: _env("LLM_MODEL", "deepseek-chat"))
    LLM_TEMPERATURE: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.2")))
    LLM_MAX_TOKENS: int = field(default_factory=lambda: int(_env("LLM_MAX_TOKENS", "2048")))

    # ===== LLM 限速 / 重试（避免触发方舟"流量突发保护"） =====
    # 任意两次 LLM 请求之间的最小间隔（秒）
    LLM_MIN_INTERVAL: float = field(default_factory=lambda: float(_env("LLM_MIN_INTERVAL", "1.2")))
    # 请求附加随机抖动（秒），避免固定节奏被判为突发
    LLM_REQUEST_JITTER: float = field(default_factory=lambda: float(_env("LLM_REQUEST_JITTER", "0.3")))
    # 被限流/服务波动时的最大重试次数
    LLM_MAX_RETRIES: int = field(default_factory=lambda: int(_env("LLM_MAX_RETRIES", "4")))
    # 退避重试基础延迟（秒），按 2^n 指数增长
    LLM_RETRY_BASE_DELAY: float = field(default_factory=lambda: float(_env("LLM_RETRY_BASE_DELAY", "1.5")))
    # 单次请求超时（秒）
    LLM_REQUEST_TIMEOUT: float = field(default_factory=lambda: float(_env("LLM_REQUEST_TIMEOUT", "60")))
    # 是否启用相同请求的结果缓存（减少重复请求量）
    LLM_CACHE_ENABLED: bool = field(default_factory=lambda: _env_bool("LLM_CACHE_ENABLED", True))
    # 缓存有效期（秒）
    LLM_CACHE_TTL: float = field(default_factory=lambda: float(_env("LLM_CACHE_TTL", "120")))


# 模块级单例
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局配置单例"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
