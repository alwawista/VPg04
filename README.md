# VPg04 — RAG-агент и Telegram-бот

Учебный проект: RAG-агент на **LangChain + Pinecone + OpenAI (ProxyAPI)** с Telegram-интерфейсом.  
Тема демо: **плавание с горбатыми китами на Тонга**.

Репозиторий: [github.com/alwawista/VPg04](https://github.com/alwawista/VPg04)

## Возможности

| Компонент | Описание |
|-----------|----------|
| **RAGAgent** | Pinecone, эмбеддинги, LangChain-агент с инструментами `@tool` |
| **Поиск** | Семантический поиск в векторной БД (`search_vector_db`) |
| **URL** | Парсинг HTML, чанки 1000/200, индексация в Pinecone (`fetch_and_index_url`) |
| **API** | GET к [OpenWeather API](https://openweathermap.org/api) — погода в Нукуалофа (`get_tonga_travel_info`) |
| **Telegram-бот** | Команды, память о пользователе, RAG-ответы |
| **Tor** | Обход блокировки `api.telegram.org` через SOCKS5 (Docker) |

## Структура проекта

```
VPg04/
├── rag_agent.py          # RAG-агент (ядро)
├── telegram_bot.py       # Telegram-бот (PyTelegramBotAPI)
├── telegram_proxy.py     # SOCKS5 / Tor для Telegram API
├── user_memory.py        # Эвристики запоминания фактов о пользователе
├── requirements.txt
├── EnvExample            # Шаблон переменных окружения → скопировать в .env
├── install.ps1           # Установка зависимостей (Windows)
├── docker-compose.yml    # Tor + бот
├── Dockerfile            # Образ бота
├── Dockerfile.tor        # Образ Tor (webtunnel-мосты)
├── deploy/torrc.snowflake
└── scripts/
    ├── start-tor.ps1
    └── test-telegram-tor.sh
```

## Домашнее задание (соответствие)

1. **RAG + Pinecone** — `RAGAgent`, тест: `python rag_agent.py`
2. **Обработка URL** — `fetch_and_index_url`, команда бота `/index <url>`
3. **API вместо заглушки** — `get_tonga_travel_info` → GET [OpenWeather](https://openweathermap.org/api) (погода на Тонга)

### Рекомендуемый URL для индексации (пункт 2)

```
/index https://www.divessi.com/ru/blog/swimming-with-humpbacks-in-tonga-9699.html
```

## Быстрый старт (Windows)

### 1. Окружение

```powershell
python -m venv venv
.\install.ps1
```

Скопируйте `EnvExample` → `.env` и заполните ключи:

- `PINECONE_API_KEY` — [Pinecone Console](https://app.pinecone.io)
- `PROXYAPI_KEY` / `OPENAI_BASE_URL` — ProxyAPI или OpenAI
- `OW_API_KEY` — [OpenWeather](https://openweathermap.org/api) (погода на Тонга)
- `TELEGRAM_BOT_TOKEN` — [@BotFather](https://t.me/BotFather)
- `CHAT_MODEL` — например `gpt-5.4-nano`

### 2. Тест RAG-агента

```powershell
.\venv\Scripts\python.exe rag_agent.py
```

### 3. Tor (если Telegram заблокирован)

```powershell
# Запустите Docker Desktop, затем:
.\scripts\start-tor.ps1
```

В `.env`:

```env
TELEGRAM_PROXY_URL=socks5h://127.0.0.1:9050
TELEGRAM_USE_POLLING=true
```

### 4. Telegram-бот

```powershell
.\venv\Scripts\python.exe telegram_bot.py
```

## Команды бота

| Команда | Действие |
|---------|----------|
| `/start` | Приветствие |
| `/help` | Справка |
| `/search <запрос>` | Поиск в Pinecone |
| `/index <url>` | Индексация страницы |
| `/add <текст>` | Добавить знание в базу |
| `/remember <факт>` | Запомнить факт о вас |
| `/memory` | Что бот помнит о вас |

Примеры вопросов:

- `Расскажи погоду на Тонга через API`
- `Когда сезон горбатых китов на Тонга?` (после `/index` статьи DIVE SSI)
- `Меня зовут …, планирую тур на Тонга в августе`

## Docker (VPS / продакшен)

```bash
docker compose up -d --build
bash scripts/test-telegram-tor.sh
docker compose logs telegram-bot -f
```

## Зависимости

- Python 3.12–3.14 (для 3.14: `langchain-pinecone` ставится через `install.ps1` с `--no-deps`)
- `requests`, `PySocks` — API и SOCKS5 для Telegram
- Полный список: `requirements.txt`

## Безопасность

- Не коммитьте `.env` — он в `.gitignore`
- Токены бота и API-ключи храните только локально
- При утечке токена — перевыпустите в @BotFather

## Лицензия

Учебный проект.
