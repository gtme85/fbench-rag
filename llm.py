"""Вызов LLM через OpenRouter: structured output, только провайдер Anthropic, кеш ответов в SQLite.

Уроки проекта 1: temperature не передаём (Haiku 5.5 падает на нестандартной), thinking всегда
включён и входит в max_tokens -> ставим ~2000.
Кеш по sha256(модель + сообщения + схема): повторный прогон eval'а бесплатен и детерминирован.
"""
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

import requests

HAIKU = "anthropic/claude-haiku-5.5"
CACHE = Path("out/llm_cache.sqlite")


def _db() -> sqlite3.Connection:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE)
    db.execute("CREATE TABLE IF NOT EXISTS llm (key TEXT PRIMARY KEY, response TEXT)")
    return db


SONNET = "anthropic/claude-sonnet-5.5"


def _call(body: dict, parse_json: bool) -> tuple[str | dict, dict]:
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    db = _db()
    # LLM_CACHE=refresh: не читать кеш (честный замер задержки), но записать свежие ответы
    row = None if os.environ.get("LLM_CACHE") == "refresh" else \
        db.execute("SELECT response FROM llm WHERE key = ?", (key,)).fetchone()
    if row:
        data = json.loads(row[0])
        content = data["choices"][0]["message"]["content"]
        return (json.loads(content) if parse_json else content), {**data.get("usage", {}), "cached": True, "seconds": 0.0}

    for attempt in range(4):
        t0 = time.perf_counter()
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                              json=body, timeout=180)
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            result = json.loads(content) if parse_json else content  # не JSON -> повтор
            if not parse_json and not content.strip():
                raise ValueError("empty completion (thinking съел max_tokens?)")
            seconds = time.perf_counter() - t0
            break
        except (requests.RequestException, KeyError, json.JSONDecodeError, TypeError, ValueError) as e:
            if attempt == 3:
                detail = e.response.text[:500] if getattr(e, "response", None) is not None else ""
                raise RuntimeError(f"LLM call failed: {e!r} {detail}")
            time.sleep(2 ** attempt * 3)
    db.execute("INSERT OR REPLACE INTO llm VALUES (?, ?)", (key, json.dumps(data)))
    db.commit()
    return result, {**data.get("usage", {}), "cached": False, "seconds": seconds}


def _body(model: str, messages: list[dict], max_tokens: int) -> dict:
    return {"model": model, "messages": messages, "max_tokens": max_tokens,
            "provider": {"order": ["anthropic"], "allow_fallbacks": False, "require_parameters": True}}


def call_json(messages: list[dict], schema: dict, name: str, model: str = HAIKU,
              max_tokens: int = 2000) -> tuple[dict, dict]:
    """-> (распарсенный JSON по схеме, usage). usage: cached, seconds, prompt/completion_tokens."""
    body = _body(model, messages, max_tokens)
    body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
    return _call(body, parse_json=True)


def call_text(messages: list[dict], model: str = HAIKU, max_tokens: int = 3000) -> tuple[str, dict]:
    """-> (текст ответа, usage)."""
    return _call(_body(model, messages, max_tokens), parse_json=False)