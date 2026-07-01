"""
Telegram-бот — интерфейс для RAG-агента (PyTelegramBotAPI).
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Optional

import telebot
from telebot import types

from rag_agent import create_rag_agent_from_env
from telegram_proxy import prepare_telegram_bot
from user_memory import extract_memory_facts, parse_remember_command

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TELEGRAM_MSG_LIMIT = 4096
POLLING_ALLOWED_UPDATES = ["message", "callback_query"]
URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)

HELP_TEXT = """\
Я умный RAG-помощник. Умею:

• Отвечать на вопросы с поиском в векторной базе Pinecone
• Индексировать веб-страницы по ссылке
• Добавлять новые знания в базу
• Запоминать важные факты о вас (через эвристику и эмбеддинги)

Команды:
/start — приветствие
/help — эта справка
/search <запрос> — поиск в базе знаний
/index <url> — загрузить и проиндексировать страницу
/add <текст> — добавить текст в базу знаний
/remember <факт> — явно запомнить факт о вас
/memory — что я помню о вас

Просто напишите вопрос — я поищу контекст в базе и отвечу.
Если в сообщении есть URL, могу проиндексировать страницу.
Фразы вроде «меня зовут…», «я работаю…», «запомни: …» сохраняются автоматически."""


def _load_bot_token() -> str:
    from rag_agent import _load_env_key

    token = _load_env_key("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Установите TELEGRAM_BOT_TOKEN в .env (получить у @BotFather)")
    return token


def _split_message(text: str, limit: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    while text:
        parts.append(text[:limit])
        text = text[limit:]
    return parts


def _send_long(bot: telebot.TeleBot, chat_id: int, text: str) -> None:
    for chunk in _split_message(text):
        bot.send_message(chat_id, chunk, disable_web_page_preview=True)


def _process_user_memories(agent, user_id: int, text: str) -> list[str]:
    """Извлекает и сохраняет факты о пользователе. Возвращает список сохранённых."""
    saved: list[str] = []
    for fact in extract_memory_facts(text):
        if agent.save_user_memory(str(user_id), fact, source="telegram"):
            saved.append(fact)
            logger.info("Сохранена память user=%s: %s", user_id, fact[:80])
    return saved


def create_bot(agent=None) -> telebot.TeleBot:
    rag_agent = agent or create_rag_agent_from_env()
    bot = telebot.TeleBot(_load_bot_token(), parse_mode=None)

    def _run_in_thread(chat_id: int, action, on_done) -> None:
        def worker() -> None:
            try:
                bot.send_chat_action(chat_id, "typing")
                result = action()
                on_done(result)
            except Exception as exc:
                logger.exception("Ошибка обработки сообщения")
                bot.send_message(chat_id, f"Ошибка: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    @bot.message_handler(commands=["start"])
    def cmd_start(message: types.Message) -> None:
        name = message.from_user.first_name or "друг"
        bot.reply_to(
            message,
            f"Привет, {name}! Я RAG-помощник с долговременной памятью.\n\n"
            "Задайте вопрос или отправьте /help для списка команд.",
        )

    @bot.message_handler(commands=["help"])
    def cmd_help(message: types.Message) -> None:
        bot.reply_to(message, HELP_TEXT)

    @bot.message_handler(commands=["search"])
    def cmd_search(message: types.Message) -> None:
        query = (message.text or "").replace("/search", "", 1).strip()
        if not query:
            bot.reply_to(message, "Укажите запрос: /search ваш запрос")
            return

        def action() -> str:
            return rag_agent._search_vector_db(query)

        def on_done(result: str) -> None:
            _send_long(bot, message.chat.id, result)

        _run_in_thread(message.chat.id, action, on_done)

    @bot.message_handler(commands=["index"])
    def cmd_index(message: types.Message) -> None:
        text = (message.text or "").replace("/index", "", 1).strip()
        urls = URL_PATTERN.findall(text)
        if not urls:
            bot.reply_to(message, "Укажите URL: /index https://example.com")
            return
        url = urls[0]

        bot.reply_to(message, f"Индексирую {url}…")

        def action() -> str:
            return rag_agent._fetch_and_index_url(url)

        def on_done(result: str) -> None:
            _send_long(bot, message.chat.id, result)

        _run_in_thread(message.chat.id, action, on_done)

    @bot.message_handler(commands=["add"])
    def cmd_add(message: types.Message) -> None:
        text = (message.text or "").replace("/add", "", 1).strip()
        if not text:
            bot.reply_to(message, "Укажите текст: /add ваш текст для базы знаний")
            return

        def action() -> str:
            return rag_agent._index_text(
                text,
                metadata={"source": "telegram", "doc_type": "knowledge"},
            )

        def on_done(result: str) -> None:
            bot.send_message(message.chat.id, result)

        _run_in_thread(message.chat.id, action, on_done)

    @bot.message_handler(commands=["remember"])
    def cmd_remember(message: types.Message) -> None:
        text = (message.text or "").replace("/remember", "", 1).strip()
        if not text:
            bot.reply_to(message, "Укажите факт: /remember меня зовут Алекс")
            return
        user_id = message.from_user.id
        ok = rag_agent.save_user_memory(str(user_id), text, source="explicit")
        if ok:
            bot.reply_to(message, "Запомнил.")
        else:
            bot.reply_to(message, "Не удалось сохранить.")

    @bot.message_handler(commands=["memory"])
    def cmd_memory(message: types.Message) -> None:
        user_id = message.from_user.id
        memories = rag_agent.list_user_memories(str(user_id))
        if not memories:
            bot.reply_to(message, "Пока ничего не запомнил о вас.")
            return
        lines = "\n".join(f"• {m}" for m in memories)
        bot.reply_to(message, f"Что я помню о вас:\n{lines}")

    @bot.message_handler(func=lambda m: m.content_type == "text")
    def handle_text(message: types.Message) -> None:
        text = (message.text or "").strip()
        if not text or text.startswith("/"):
            return

        user_id = message.from_user.id

        # Явная команда «запомни» без слэш-команды
        if parse_remember_command(text):
            saved = _process_user_memories(rag_agent, user_id, text)
            if saved:
                bot.reply_to(message, "Запомнил.")
                return

        bot.send_chat_action(message.chat.id, "typing")

        def action() -> tuple[str, list[str]]:
            saved_facts = _process_user_memories(rag_agent, user_id, text)
            question = text
            urls = URL_PATTERN.findall(text)
            if urls:
                question = (
                    f"{text}\n\n"
                    f"(В сообщении есть URL: {urls[0]}. "
                    "При необходимости используй fetch_and_index_url для индексации страницы.)"
                )
            answer = rag_agent.ask(question, user_id=str(user_id))
            return answer, saved_facts

        def on_done(result: tuple[str, list[str]]) -> None:
            answer, saved_facts = result
            if saved_facts:
                prefix = "📝 Запомнил о вас новое.\n\n"
                _send_long(bot, message.chat.id, prefix + answer)
            else:
                _send_long(bot, message.chat.id, answer)

        _run_in_thread(message.chat.id, action, on_done)

    return bot


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    bot = create_bot()
    proxy = prepare_telegram_bot(bot)
    logger.info(
        "Бот запущен (polling, proxy=%s). Ожидание сообщений…",
        proxy or "прямое подключение",
    )
    bot.infinity_polling(
        timeout=60,
        long_polling_timeout=60,
        allowed_updates=POLLING_ALLOWED_UPDATES,
    )


if __name__ == "__main__":
    main()
