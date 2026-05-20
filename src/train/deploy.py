from __future__ import annotations

import requests

from src.common.config import get_settings
from src.common.logging import get_logger

logger = get_logger(__name__)


def trigger_inference_reload(timeout: int = 20) -> tuple[bool, str]:
    settings = get_settings()
    logger.info("Triggering inference reload endpoint=%s", settings.inference_reload_url)
    try:
        response = requests.post(settings.inference_reload_url, timeout=timeout)
    except requests.RequestException as exc:
        logger.exception("Inference reload request failed")
        return False, str(exc)

    if response.ok:
        logger.info("Inference reload succeeded status_code=%s", response.status_code)
        return True, response.text

    logger.error("Inference reload returned non-success status_code=%s body=%s", response.status_code, response.text)
    return False, response.text

