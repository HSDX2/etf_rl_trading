"""统一日志配置

集中配置日志格式、级别与轮转，避免各入口（main / api / app）各自
``logging.basicConfig`` 导致格式不一致、日志无限增长。长期运行的服务
应调用 :func:`setup_logging` 以获得 RotatingFileHandler 轮转保护。
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Optional

# 统一格式（含 logger 名，便于定位来源）
_DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    format_str: str = _DEFAULT_FORMAT,
) -> None:
    """配置根日志记录器

    Parameters
    ----------
    level : str, optional
        日志级别，默认 INFO。
    log_file : str, optional
        日志文件路径。提供时启用 RotatingFileHandler 轮转；否则仅控制台。
    max_bytes : int, optional
        单个日志文件最大字节数，默认 5MB。
    backup_count : int, optional
        轮转保留的备份文件数，默认 3。
    format_str : str, optional
        日志格式。
    """
    handlers: list[logging.Handler] = []

    # 控制台
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(format_str, _DATE_FORMAT))
    handlers.append(console)

    # 文件（轮转）
    if log_file:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setFormatter(logging.Formatter(format_str, _DATE_FORMAT))
            handlers.append(file_handler)
        except OSError as e:  # pragma: no cover - 依赖文件系统
            logging.getLogger(__name__).warning(f"日志文件初始化失败: {e}")

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    # 清掉已有 handler，避免重复打印
    for h in root.handlers[:]:
        root.removeHandler(h)
    for h in handlers:
        root.addHandler(h)
