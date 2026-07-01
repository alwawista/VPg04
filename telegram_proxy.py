"""
Настройка SOCKS5-прокси (Tor) для PyTelegramBotAPI.
"""

from __future__ import annotations

import logging
import os
import time

import requests
import telebot
from telebot import apihelper

logger = logging.getLogger(__name__)

LOCAL_TOR_PROXY = "socks5h://127.0.0.1:9050"
TELEGRAM_PROBE_URL = "https://api.telegram.org/"


def _normalize_proxy_url(proxy_url: str) -> str:
    """socks5h — DNS резолвится через Tor (нужно в Docker и локально)."""
    if proxy_url.startswith("socks5://"):
        return "socks5h://" + proxy_url[len("socks5://") :]
    return proxy_url


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _probe_telegram_api(proxy_url: str | None = None, timeout: float = 8) -> bool:
    proxies = None
    if proxy_url:
        proxies = {"http": proxy_url, "https": proxy_url}
    try:
        response = requests.get(TELEGRAM_PROBE_URL, proxies=proxies, timeout=timeout)
        return response.status_code in (200, 302)
    except Exception:
        return False


def _apply_proxy(proxy_url: str) -> str:
    proxy_url = _normalize_proxy_url(proxy_url)
    apihelper.proxy = {"http": proxy_url, "https": proxy_url}
    apihelper.CONNECT_TIMEOUT = 30
    apihelper.READ_TIMEOUT = 60
    logger.info("Telegram API через прокси: %s", proxy_url)
    return proxy_url


def configure_telegram_proxy() -> str | None:
    proxy_url = os.getenv("TELEGRAM_PROXY_URL", "").strip()

    if proxy_url:
        normalized = _normalize_proxy_url(proxy_url)
        if _probe_telegram_api(normalized):
            return _apply_proxy(proxy_url)

        logger.warning(
            "Прокси %s задан, но пока недоступен — ожидание Tor (до ~3 мин)...",
            normalized,
        )
        wait_for_proxy_ready(normalized, attempts=36, delay=5)
        if _probe_telegram_api(normalized):
            return _apply_proxy(proxy_url)

        raise RuntimeError(
            f"TELEGRAM_PROXY_URL={proxy_url!r} задан, но Telegram API через прокси недоступен.\n"
            "1) Запустите Docker Desktop\n"
            "2) Выполните: .\\scripts\\start-tor.ps1\n"
            "   или: docker compose up -d --build tor\n"
            "3) Дождитесь в логах: Bootstrapped 100%\n"
            "4) Перезапустите бота\n"
            "Альтернатива: Tor Browser → TELEGRAM_PROXY_URL=socks5h://127.0.0.1:9150"
        )

    if _probe_telegram_api():
        logger.info("Прямой доступ к Telegram API доступен")
        return None

    logger.warning("api.telegram.org недоступен напрямую (типично для РФ)")

    if _env_truthy("TELEGRAM_AUTO_TOR", default=True):
        local_proxy = _normalize_proxy_url(LOCAL_TOR_PROXY)
        if _probe_telegram_api(local_proxy):
            logger.info("Авто-fallback: используем локальный Tor %s", local_proxy)
            return _apply_proxy(local_proxy)

    raise RuntimeError(
        "Telegram API недоступен. Добавьте в .env:\n"
        "  TELEGRAM_PROXY_URL=socks5h://127.0.0.1:9050\n"
        "и запустите Tor:\n"
        "  docker compose up -d tor\n"
        "или: .\\scripts\\start-tor.ps1\n"
        "Затем перезапустите бота."
    )


def wait_for_proxy_ready(proxy_url: str, attempts: int = 36, delay: float = 5) -> None:
    proxy_url = _normalize_proxy_url(proxy_url)
    for attempt in range(1, attempts + 1):
        if _probe_telegram_api(proxy_url):
            logger.info("Tor/прокси готов")
            return
        logger.info("Ожидание Tor, попытка %s/%s", attempt, attempts)
        if attempt < attempts:
            time.sleep(delay)
    logger.warning("Tor/прокси не ответил за отведённое время, продолжаем")


def delete_webhook_with_retry(bot: telebot.TeleBot, attempts: int = 5, delay: float = 3) -> None:
    for attempt in range(1, attempts + 1):
        try:
            bot.delete_webhook()
            logger.info("Telegram webhook удалён (режим polling)")
            return
        except Exception as exc:
            logger.warning("delete_webhook попытка %s/%s: %s", attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(delay)
    raise RuntimeError(
        "Не удалось подключиться к Telegram Bot API. "
        "Проверьте TELEGRAM_PROXY_URL и что Tor запущен (docker compose up -d tor)."
    )


def prepare_telegram_bot(bot: telebot.TeleBot) -> str | None:
    """Настраивает прокси и снимает webhook перед polling."""
    proxy = configure_telegram_proxy()
    if _env_truthy("TELEGRAM_USE_POLLING", default=True):
        delete_webhook_with_retry(bot)
    return proxy
