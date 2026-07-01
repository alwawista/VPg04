"""
RAG-агент на базе LangChain и Pinecone для интеграции с Telegram-ботом.
"""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional
from uuid import uuid4

import requests

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import RecursiveUrlLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import Pinecone as PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)

OPEN_METEO_TONGA_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=-21.1393&longitude=-175.2018"
    "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
    "&timezone=Pacific/Tongatapu"
)

WEATHER_CODE_RU: dict[int, str] = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "изморозь",
    51: "морось",
    61: "дождь",
    63: "дождь",
    65: "сильный дождь",
    80: "ливни",
    95: "гроза",
}

SYSTEM_PROMPT = """Ты — полезный RAG-ассистент в Telegram. Твои возможности:
- search_vector_db: поиск информации в векторной базе данных Pinecone
- fetch_and_index_url: загрузка веб-страницы по URL, разбиение на чанки и индексация
- add_knowledge_text: добавление нового текстового фрагмента в базу знаний
- get_tonga_travel_info: GET к Open-Meteo API — текущая погода в Нукуалофа (Тонга) для туристов

Перед ответом на вопрос о фактах из базы знаний сначала используй search_vector_db.
Если пользователь прислал URL — используй fetch_and_index_url.
Если спрашивают про погоду на Тонга, условия в море, подготовку к выходу на китов — get_tonga_travel_info.
Если пользователь просит сохранить информацию — используй add_knowledge_text.

Отвечай на русском языке. Если в базе нет данных — честно сообщи об этом."""


def _html_text_extractor(html: str) -> str:
    """Извлекает читаемый текст из HTML-страницы."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


class RAGAgent:
    """
    RAG-агент с поддержкой:
    - векторной базы данных Pinecone
    - инструментов LangChain (декоратор @tool)
    - загрузки и индексации URL-страниц
    """

    def __init__(
        self,
        pinecone_api_key: str,
        openai_api_key: str,
        index_name: str = "rag-agent-index",
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "openai:gpt-4o-mini",
        openai_base_url: Optional[str] = None,
        dimension: int = 1536,
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        """
        Инициализация RAG-агента.

        Args:
            pinecone_api_key: API-ключ Pinecone.
            openai_api_key: API-ключ OpenAI или ProxyAPI.
            index_name: Имя индекса в Pinecone.
            embedding_model: Модель для эмбеддингов OpenAI.
            llm_model: Модель LLM в формате ``provider:model``.
            openai_base_url: Базовый URL API (например, ProxyAPI).
            dimension: Размерность векторов эмбеддингов.
            cloud: Облачный провайдер Pinecone Serverless.
            region: Регион Pinecone Serverless.
        """
        try:
            self.pinecone_api_key = pinecone_api_key
            self.openai_api_key = openai_api_key
            self.index_name = index_name
            self.llm_model = llm_model

            os.environ["PINECONE_API_KEY"] = pinecone_api_key
            os.environ["OPENAI_API_KEY"] = openai_api_key
            if openai_base_url:
                os.environ["OPENAI_BASE_URL"] = openai_base_url

            self.pc = Pinecone(api_key=pinecone_api_key)
            self._ensure_index(index_name, dimension, cloud, region)

            self.index = self.pc.Index(index_name)

            embedding_kwargs: dict = {
                "model": embedding_model,
                "openai_api_key": openai_api_key,
            }
            if openai_base_url:
                embedding_kwargs["base_url"] = openai_base_url
            self.embeddings = OpenAIEmbeddings(**embedding_kwargs)
            self.vector_store = PineconeVectorStore(
                index=self.index,
                embedding=self.embeddings,
            )
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len,
            )

            self.tools: List[BaseTool] = self._build_tools()
            self.agent = create_agent(
                model=self.llm_model,
                tools=self.tools,
                system_prompt=SYSTEM_PROMPT,
            )
        except Exception as exc:
            error_text = str(exc)
            if "401" in error_text or "Invalid API key" in error_text:
                raise RuntimeError(
                    "Не удалось инициализировать RAGAgent: неверный PINECONE_API_KEY. "
                    "Создайте ключ в https://app.pinecone.io → API Keys и укажите его в .env "
                    "(формат: pcsk_...). Убедитесь, что ключ из того же проекта, где создан индекс."
                ) from exc
            raise RuntimeError(f"Не удалось инициализировать RAGAgent: {exc}") from exc

    def _ensure_index(
        self,
        index_name: str,
        dimension: int,
        cloud: str,
        region: str,
    ) -> None:
        """Создаёт индекс Pinecone, если он ещё не существует."""
        if not self.pc.has_index(index_name):
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )

    def _build_tools(self) -> List[BaseTool]:
        """
        Создаёт инструменты агента с декоратором @tool.

        Инструменты определяются как замыкания, чтобы корректно обращаться к состоянию экземпляра.
        """

        @tool
        def search_vector_db(query: str) -> str:
            """
            Выполняет семантический поиск по векторной базе данных Pinecone.

            Используй этот инструмент, когда нужно найти ранее проиндексированную информацию
            по смыслу запроса пользователя. Возвращает до 5 наиболее релевантных фрагментов текста.
            """
            return self._search_vector_db(query)

        @tool
        def fetch_and_index_url(url: str, user_question: Optional[str] = None) -> str:
            """
            Загружает содержимое веб-страницы по URL, разбивает на чанки и индексирует в Pinecone.

            Используй, когда пользователь просит прочитать, проиндексировать или проанализировать URL.
            Если передан user_question, после индексации выполняется поиск по проиндексированным данным
            и возвращается релевантный контекст для ответа.
            """
            return self._fetch_and_index_url(url, user_question)

        @tool
        def add_knowledge_text(text: str, source: str = "agent") -> str:
            """
            Добавляет новый текстовый фрагмент в векторную базу знаний Pinecone.

            Используй, когда пользователь просит сохранить, запомнить или добавить
            информацию в общую базу знаний (не личные предпочтения).
            """
            return self._index_text(text, metadata={"source": source, "doc_type": "knowledge"})

        @tool
        def get_tonga_travel_info(query: str) -> str:
            """
            Выполняет GET-запрос к Open-Meteo API и возвращает текущую погоду в Нукуалофа (Тонга).

            Используй для вопросов о погоде на Тонга перед туром, плаванием с горбатыми китами,
            ветре и температуре в районе столицы Тонга.
            """
            return self._get_tonga_travel_info(query)

        return [search_vector_db, fetch_and_index_url, add_knowledge_text, get_tonga_travel_info]

    def _search_vector_db(self, query: str) -> str:
        """Внутренняя реализация поиска в векторной БД."""
        try:
            results: List[Document] = self.vector_store.similarity_search(query, k=5)
            if not results:
                return "В базе данных ничего не найдено по вашему запросу."
            return "\n\n".join(doc.page_content for doc in results)
        except Exception as exc:
            return f"Ошибка при поиске в векторной БД: {exc}"

    def _fetch_and_index_url(
        self,
        url: str,
        user_question: Optional[str] = None,
    ) -> str:
        """Внутренняя реализация загрузки URL и индексации в Pinecone."""
        try:
            loader = RecursiveUrlLoader(
                url=url,
                max_depth=1,
                extractor=_html_text_extractor,
            )
            docs = loader.load()

            if not docs:
                return f"Не удалось загрузить содержимое по адресу {url}."

            chunks = self.text_splitter.split_documents(docs)
            for chunk in chunks:
                chunk.metadata["source"] = url
                chunk.metadata["doc_type"] = "url"
                chunk.metadata["chunk_id"] = str(uuid4())

            self.vector_store.add_documents(chunks)

            if user_question:
                results = self.vector_store.similarity_search(user_question, k=3)
                if results:
                    context = "\n\n".join(doc.page_content for doc in results)
                    return (
                        f"Страница {url} проиндексирована ({len(chunks)} чанков). "
                        f"Контекст для вопроса «{user_question}»:\n{context}"
                    )
                return (
                    f"Страница {url} проиндексирована ({len(chunks)} чанков), "
                    "но релевантный ответ на вопрос не найден."
                )

            return f"Страница {url} успешно проиндексирована ({len(chunks)} чанков)."
        except Exception as exc:
            return f"Ошибка при загрузке или индексации URL {url}: {exc}"

    def _index_text(self, text: str, metadata: Optional[dict] = None) -> str:
        """Индексирует произвольный текст в Pinecone."""
        try:
            meta = dict(metadata or {})
            meta.setdefault("doc_type", "knowledge")
            meta.setdefault("chunk_id", str(uuid4()))
            doc = Document(page_content=text, metadata=meta)
            chunks = self.text_splitter.split_documents([doc])
            for chunk in chunks:
                chunk.metadata.update(meta)
                chunk.metadata["chunk_id"] = str(uuid4())
            self.vector_store.add_documents(chunks)
            return f"Текст добавлен в базу знаний ({len(chunks)} чанков)."
        except Exception as exc:
            return f"Ошибка при индексации текста: {exc}"

    def save_user_memory(self, user_id: str, fact: str, source: str = "heuristic") -> bool:
        """Сохраняет факт о пользователе в векторной БД с эмбеддингом."""
        try:
            self.vector_store.add_documents(
                [
                    Document(
                        page_content=fact,
                        metadata={
                            "doc_type": "user_memory",
                            "user_id": str(user_id),
                            "source": source,
                            "chunk_id": str(uuid4()),
                        },
                    )
                ]
            )
            return True
        except Exception:
            return False

    def get_user_memory_context(self, user_id: str, query: str, k: int = 4) -> str:
        """Возвращает релевантные воспоминания о пользователе."""
        try:
            results = self.vector_store.similarity_search(
                query,
                k=k,
                filter={
                    "user_id": {"$eq": str(user_id)},
                    "doc_type": {"$eq": "user_memory"},
                },
            )
            if not results:
                return ""
            lines = "\n".join(f"- {doc.page_content}" for doc in results)
            return f"Известные факты о пользователе:\n{lines}"
        except Exception:
            return ""

    def list_user_memories(self, user_id: str, k: int = 10) -> List[str]:
        """Возвращает последние/релевантные факты о пользователе."""
        try:
            results = self.vector_store.similarity_search(
                "информация о пользователе предпочтения имя работа",
                k=k,
                filter={
                    "user_id": {"$eq": str(user_id)},
                    "doc_type": {"$eq": "user_memory"},
                },
            )
            return [doc.page_content for doc in results]
        except Exception:
            return []

    def _prefetch_knowledge(self, query: str, k: int = 4) -> str:
        """Предварительный поиск по общей базе знаний (без личной памяти)."""
        try:
            results = self.vector_store.similarity_search(
                query,
                k=k,
                filter={"doc_type": {"$ne": "user_memory"}},
            )
            if not results:
                return ""
            blocks = "\n\n".join(doc.page_content for doc in results)
            return f"Контекст из базы знаний:\n{blocks}"
        except Exception:
            return ""

    def _get_tonga_travel_info(self, query: str) -> str:
        """GET-запрос к Open-Meteo API — погода в Нукуалофа, Тонга."""
        try:
            logger.info("API GET %s | user_query=%s", OPEN_METEO_TONGA_URL, query)
            response = requests.get(OPEN_METEO_TONGA_URL, timeout=15)
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            current = payload.get("current", {})
            if not current:
                return "Open-Meteo API не вернул текущих данных о погоде."

            weather_code = int(current.get("weather_code", -1))
            weather_text = WEATHER_CODE_RU.get(weather_code, f"код {weather_code}")
            temperature = current.get("temperature_2m")
            humidity = current.get("relative_humidity_2m")
            wind = current.get("wind_speed_10m")
            time_local = current.get("time", "—")

            return (
                "Погода в Нукуалофа, Тонга (Open-Meteo API):\n"
                f"- Время (местное): {time_local}\n"
                f"- Температура воздуха: {temperature} °C\n"
                f"- Влажность: {humidity} %\n"
                f"- Ветер: {wind} км/ч\n"
                f"- Условия: {weather_text}\n"
                f"(Запрос пользователя: {query})"
            )
        except requests.RequestException as exc:
            logger.exception("Ошибка Open-Meteo API")
            return f"Ошибка при запросе к Open-Meteo API: {exc}"
        except Exception as exc:
            return f"Ошибка обработки ответа API: {exc}"

    def ask(self, question: str, user_id: Optional[str] = None) -> str:
        """
        Отправляет вопрос пользователя агенту и возвращает текстовый ответ.

        Args:
            question: Вопрос пользователя.
            user_id: ID пользователя Telegram для персонального контекста.

        Returns:
            Ответ агента в виде строки.
        """
        try:
            context_parts: List[str] = []
            if user_id:
                user_ctx = self.get_user_memory_context(user_id, question)
                if user_ctx:
                    context_parts.append(user_ctx)

            kb_ctx = self._prefetch_knowledge(question)
            if kb_ctx:
                context_parts.append(kb_ctx)

            prompt = question
            if context_parts:
                prompt = "\n\n".join(context_parts) + f"\n\nВопрос пользователя: {question}"

            result = self.agent.invoke(
                {"messages": [HumanMessage(content=prompt)]},
            )
            messages = result.get("messages", [])
            if not messages:
                return "Агент не вернул ответа."

            last_message = messages[-1]
            if isinstance(last_message, AIMessage):
                content = last_message.content
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "text"
                    ]
                    return "\n".join(part for part in parts if part)
                return str(content)

            if hasattr(last_message, "content"):
                return str(last_message.content)

            return "Агент не вернул текстового ответа."
        except Exception as exc:
            return f"Ошибка при обращении к агенту: {exc}"


def _load_env_key(name: str) -> Optional[str]:
    """Читает ключ из окружения и убирает пробелы/кавычки."""
    value = os.getenv(name)
    if value is None:
        return None
    return value.strip().strip('"').strip("'")


def _resolve_llm_model() -> str:
    """Формирует идентификатор LLM из CHAT_MODEL или значения по умолчанию."""
    chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    if ":" in chat_model:
        return chat_model
    return f"openai:{chat_model}"


def create_rag_agent_from_env(index_name: Optional[str] = None) -> RAGAgent:
    """Создаёт RAGAgent из переменных окружения."""
    load_dotenv()

    pinecone_api_key = _load_env_key("PINECONE_API_KEY")
    openai_api_key = _load_env_key("PROXYAPI_KEY") or _load_env_key("OPENAI_API_KEY")
    openai_base_url = _load_env_key("OPENAI_BASE_URL")

    if not pinecone_api_key or not openai_api_key:
        raise RuntimeError(
            "Установите PINECONE_API_KEY и PROXYAPI_KEY (или OPENAI_API_KEY) в .env"
        )

    return RAGAgent(
        pinecone_api_key=pinecone_api_key,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        llm_model=_resolve_llm_model(),
        index_name=index_name or os.getenv("PINECONE_INDEX_NAME", "rag-agent-index"),
        cloud=os.getenv("PINECONE_CLOUD", "aws"),
        region=os.getenv("PINECONE_REGION", "us-east-1"),
    )


if __name__ == "__main__":
    agent = create_rag_agent_from_env(index_name="test-rag-index")

    test_question = "Что такое Retrieval-Augmented Generation?"
    print(f"Тестовый запрос: {test_question}")
    print("Ожидание ответа от агента...")

    response = agent.ask(test_question)
    print(f"Ответ агента:\n{response}")
