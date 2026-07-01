"""
Эвристики для извлечения и сохранения важных фактов о пользователе.
"""

from __future__ import annotations

import re
from typing import List

# Явная команда «запомни»
REMEMBER_PREFIX = re.compile(
    r"^(?:запомни|remember)\s*[:,-]?\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)

# Маркеры персональной информации (рус/англ)
MEMORY_MARKERS: tuple[str, ...] = (
    r"\bменя зовут\b",
    r"\bмне \d{1,3} (?:лет|год)",
    r"\bя работаю\b",
    r"\bя живу\b",
    r"\bя из\b",
    r"\bмой (?:email|e-mail|телефон|номер|адрес|город)\b",
    r"\bмоя (?:работа|должность|профессия|компания)\b",
    r"\bя (?:люблю|ненавижу|предпочитаю|изучаю|учусь)\b",
    r"\bmy name is\b",
    r"\bi am from\b",
    r"\bi work (?:as|at)\b",
    r"\bi live in\b",
    r"\bremember that\b",
)

COMPILED_MARKERS = [re.compile(p, re.IGNORECASE) for p in MEMORY_MARKERS]

MIN_MEMORY_LENGTH = 8
MAX_MEMORY_LENGTH = 500


def parse_remember_command(text: str) -> str | None:
    """Извлекает факт из явной команды «запомни: ...»."""
    match = REMEMBER_PREFIX.match(text.strip())
    if not match:
        return None
    fact = match.group(1).strip()
    if len(fact) < MIN_MEMORY_LENGTH:
        return None
    return fact[:MAX_MEMORY_LENGTH]


def is_memory_worthy(text: str) -> bool:
    """Проверяет, содержит ли сообщение персональные маркеры."""
    normalized = text.strip()
    if len(normalized) < MIN_MEMORY_LENGTH:
        return False
    return any(pattern.search(normalized) for pattern in COMPILED_MARKERS)


def extract_memory_facts(text: str) -> List[str]:
    """
    Возвращает список фактов для сохранения в векторной БД.

    Приоритет: явная команда «запомни», затем эвристика по маркерам.
    """
    explicit = parse_remember_command(text)
    if explicit:
        return [explicit]

    normalized = text.strip()
    if not is_memory_worthy(normalized):
        return []

    # Сохраняем осмысленное предложение целиком (обрезаем по лимиту)
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", normalized) if s.strip()]
    facts: List[str] = []
    for sentence in sentences:
        if any(pattern.search(sentence) for pattern in COMPILED_MARKERS):
            facts.append(sentence[:MAX_MEMORY_LENGTH])
    if not facts and is_memory_worthy(normalized):
        facts.append(normalized[:MAX_MEMORY_LENGTH])
    return facts
