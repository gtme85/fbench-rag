"""Этап 4г: небольшой документ целиком вместо его кусков (вопросы «о чём этот 8-K»).

Провал (FinanceBench «key agenda of Amcor's 8-K dated July 1, 2022», v5_046): поиск приносит титульную страницу,
подписи и Item 9.01, а суть (Item 8.01 / 5.07) лежит в соседних чанках. 8-K короткий: его основной текст
занимает несколько тысяч символов, поэтому проще всего отдать генератору весь документ.

Правило (самое простое, что лечит измеренный провал): если среди top-N есть чанк из 8-K, все чанки этого 8-K
в контексте заменяются ОДНИМ отрывком — основной текст документа целиком (+ начало приложений, в пределах лимита).
Другие типы документов (10-K, 10-Q, пресс-релизы) не трогаем: они большие, и провалов такого рода на них нет.

По умолчанию включено после A/B; DOC_EXPAND=0 — прежний путь.
"""
import os
from functools import lru_cache
from types import SimpleNamespace

from qdrant_client import models

import s07_index

DOC_EXPAND = os.environ.get("DOC_EXPAND", "1") == "1"  # по умолчанию ВКЛ после A/B (FB 18->19/20, v5 document 3/3); DOC_EXPAND=0 — выкл
SMALL_DOC_TYPES = {"8k"}
MAX_CHARS = 8000  # основной текст 8-K в корпусе — 1.5–6 тыс. символов


@lru_cache(maxsize=64)
def _whole_doc(doc_name: str) -> SimpleNamespace | None:
    client = s07_index.get_client()
    flt = models.Filter(must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name))])
    offset, chunks = None, []
    while True:
        pts, offset = client.scroll(s07_index.COLLECTION, scroll_filter=flt, limit=1000, offset=offset,
                                                    with_payload=["chunk_id", "pages", "is_exhibit", "text"])
        chunks += [p.payload for p in pts]
        if offset is None:
            break
    chunks.sort(key=lambda c: c["chunk_id"])
    body = [c for c in chunks if not c["is_exhibit"]]
    exhibits = [c for c in chunks if c["is_exhibit"]]
    picked, size = [], 0
    for c in body + exhibits:
        if size + len(c["text"]) > MAX_CHARS:
            break
        picked.append(c)
        size += len(c["text"])
    if not picked:
        return None
    return SimpleNamespace(payload={"doc_name": doc_name, "pages": sorted({p for c in picked for p in c["pages"]}),
                                    "section": ["whole document"], "text": "\n\n".join(c["text"] for c in picked)},
                           llm_score=3)


def expand(client, top: list) -> list:
    """Чанки небольших документов -> один отрывок «документ целиком» на месте первого из них."""
    if not DOC_EXPAND:
        return top
    out, done = [], set()
    for h in top:
        name = h.payload["doc_name"]
        if s07_index.get_meta(name)["doc_type"] not in SMALL_DOC_TYPES:
            out.append(h)
        elif name not in done:
            done.add(name)
            whole = _whole_doc(name)
            out.append(whole or h)
    return out