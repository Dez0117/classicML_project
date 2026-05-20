from __future__ import annotations

import logging
from logging.config import dictConfig

from src.common.config import get_settings


def configure_logging() -> None:
    settings = get_settings()
    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                }
            },
            "handlers": {
                "default": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                }
            },
            "root": {"handlers": ["default"], "level": settings.log_level},
        }
    )


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)

