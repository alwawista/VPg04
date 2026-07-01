FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir langchain-pinecone --no-deps

COPY rag_agent.py user_memory.py telegram_proxy.py telegram_bot.py ./

CMD ["python", "-u", "telegram_bot.py"]
