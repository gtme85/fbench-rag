"""Этап 3: инкрементальная индексация data/raw/*.pdf -> Qdrant.

Синхронизация папки с индексом (как rsync, только для чанков):
  new       — файла нет в индексе           -> parse -> normalize -> chunk -> embed -> upsert
  changed   — имя то же, хеш другой         -> индексируем новую версию, ПОТОМ удаляем старую
  deleted   — в индексе есть, файла нет     -> удаляем все его точки
  unchanged — хеш совпал                    -> ничего не делаем (идемпотентность)
  stale     — PDF тот же, но поменялась ОБРАБОТКА (нормализация/чанкинг, INDEX_VERSION) -> как changed

Версия документа в индексе = (doc_sha256, index_version). Хеш ловит новый файл, INDEX_VERSION — новый код:
без неё исправление в s05/s06 не дошло бы до индекса, потому что сами PDF не менялись.

Источник правды о том, что проиндексировано, — сам Qdrant (payload doc_name + doc_sha256),
а не отдельный файл-реестр: так реестр и индекс не могут разойтись после сбоя.

  python s07_index.py --dry-run     # только план: что будет добавлено/заменено/удалено
  python s07_index.py               # синхронизация
Переменные окружения: OPENROUTER_API_KEY, QDRANT_URL (по умолчанию http://localhost:6333)
"""
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from qdrant_client import QdrantClient, models

import s03_parse
import s05_normalize
import s06_chunk

RAW = Path("data/raw")
# INDEX_MODE=skeleton: таблицы ищутся по «скелету» (паспорт + шапка + названия строк, без чисел), а генератор
# получает полную таблицу. Отдельная коллекция -> старый индекс остаётся для A/B.
# Причина: чанк-таблица — это в основном числа; векторы и BM25 его не находят (баланс Amcor 10-K,
# cash flow Amcor 10-K, отчёты о прибылях Tesla 10-Q и квартальная таблица из презентации: места 12–14 / нет в BM25).
INDEX_MODE = os.environ.get("INDEX_MODE", "skeleton")  # по умолчанию скелет после A/B (FB page@5 80->90%); plain — прежний индекс
COLLECTION = "financebench_skel" if INDEX_MODE == "skeleton" else "financebench"
SEARCH_FIELD = "search_text" if INDEX_MODE == "skeleton" else "text"  # по какому полю строится BM25
EMB_MODEL = "openai/text-embedding-3-small"
EMB_DIM = 1536
EMB_PRICE_PER_M = 0.02
EMB_BATCH = 64
EMB_CACHE = Path("out/emb_cache.sqlite")
INDEX_VERSION = 4  # поменял s05/s06 (то, из чего строятся чанки) -> увеличь; v2 = заголовки-периоды; v3 = подпись единиц не заголовок; v4 = заголовки вразрядку
# Полнотекстовый индекс с BM25 по payload "text" (Qdrant >= 1.20): гибридный поиск без отдельных sparse-векторов
# и без переиндексации — Qdrant строит индекс из уже сохранённого текста чанков.
TEXT_INDEX = models.TextIndexParams(
    type=models.TextIndexType.TEXT, lowercase=True, scoring=True,
    stemmer=models.SnowballParams(type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH),
    stopwords=models.Language.ENGLISH)
POINT_NS = uuid.UUID("6f1c2a4e-1b7d-4c55-9a51-0f6a3c2b9d10")  # фиксированный namespace -> стабильные id точек


# ---------- Qdrant ----------
def get_client() -> QdrantClient:
    return QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"), timeout=60)


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION):
        # коллекция из v1: индекса по index_version ещё нет (повторное создание индекса безопасно)
        client.create_payload_index(COLLECTION, field_name="index_version", field_schema="integer")
        return
    client.create_collection(
        COLLECTION, vectors_config=models.VectorParams(size=EMB_DIM, distance=models.Distance.COSINE))
    # индексы по полям, по которым будем фильтровать и удалять
    for field, schema in [("doc_name", "keyword"), ("doc_sha256", "keyword"), ("company", "keyword"),
                          ("doc_type", "keyword"), ("doc_period", "integer"), ("is_exhibit", "bool"),
                          ("index_version", "integer")]:
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema)
    client.create_payload_index(COLLECTION, field_name=SEARCH_FIELD, field_schema=TEXT_INDEX)
    print(f"Создана коллекция {COLLECTION}")


def indexed_docs(client: QdrantClient) -> dict[str, set[str]]:
    """doc_name -> множество версий в индексе ('<sha256>|v<index_version>'). Больше одной = прерванная замена."""
    state: dict[str, set[str]] = {}
    offset = None
    while True:
        points, offset = client.scroll(COLLECTION, limit=1000, offset=offset,
                                       with_payload=["doc_name", "doc_sha256", "index_version"], with_vectors=False)
        for p in points:
            state.setdefault(p.payload["doc_name"], set()).add(version_key(p.payload["doc_sha256"],
                                                                           p.payload.get("index_version", 1)))
        if offset is None:
            return state


def version_key(sha: str, index_version: int) -> str:
    return f"{sha}|v{index_version}"


def by_doc(name: str, keep_sha: str | None = None) -> models.FilterSelector:
    """Все точки документа; если keep_sha задан — кроме точек ТЕКУЩЕЙ версии (этот хеш И этот INDEX_VERSION)."""
    must_not = None
    if keep_sha:
        must_not = [models.Filter(must=[
            models.FieldCondition(key="doc_sha256", match=models.MatchValue(value=keep_sha)),
            models.FieldCondition(key="index_version", match=models.MatchValue(value=INDEX_VERSION))])]
    return models.FilterSelector(filter=models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=name))], must_not=must_not))


# ---------- эмбеддинги с кешем ----------
def _emb_db() -> sqlite3.Connection:
    EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(EMB_CACHE)
    db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
    return db


def _call_openrouter(texts: list[str]) -> list[list[float]]:
    for attempt in range(4):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                json={"model": EMB_MODEL, "input": texts}, timeout=120)
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]
        except (requests.RequestException, KeyError) as e:
            if attempt == 3:
                raise
            wait = 2 ** attempt * 5
            print(f"    embeddings: {e!r}; повтор через {wait}с")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def embed(texts: list[str]) -> np.ndarray:
    """Кеш по sha256(модель+текст): один и тот же текст не оплачиваем дважды
    (перезапуск после сбоя, новая версия документа с почти тем же текстом)."""
    db = _emb_db()
    keys = [hashlib.sha256(f"{EMB_MODEL}\n{t}".encode()).hexdigest() for t in texts]
    found = {k: np.frombuffer(v, dtype=np.float32)
             for k, v in db.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(keys))})", keys)}
    todo = [i for i, k in enumerate(keys) if k not in found]
    for start in range(0, len(todo), EMB_BATCH):
        idx = todo[start:start + EMB_BATCH]
        vecs = _call_openrouter([texts[i] for i in idx])
        rows = [(keys[i], np.asarray(v, dtype=np.float32).tobytes()) for i, v in zip(idx, vecs)]
        db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
        db.commit()
        found.update({k: np.frombuffer(b, dtype=np.float32) for k, b in rows})
    print(f"    эмбеддинги: {len(texts)} чанков, из кеша {len(texts) - len(todo)}, новых {len(todo)}")
    return np.stack([found[k] for k in keys])


# ---------- метаданные документа ----------
FB_META = s06_chunk.doc_meta()


REGISTRY = Path("out/doc_registry.json")  # метаданные документов, загруженных через s20_ingest (распознаны LLM)


def registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}


def get_meta(doc_name: str) -> dict:
    """FinanceBench -> реестр загруженных документов (s20) -> имя файла COMPANY_YYYY[Qn]_TYPE[...]."""
    if doc_name in FB_META:
        return FB_META[doc_name]
    reg = registry()
    if doc_name in reg:
        return reg[doc_name]
    m = re.match(r"([A-Z0-9&]+)_(\d{4})(Q\d)?_?([0-9A-Z]+)", doc_name)
    if not m:
        raise ValueError(f"Не могу понять метаданные из имени {doc_name!r}: ожидаю COMPANY_YYYY[Qn]_TYPE")
    company, year, _q, kind = m.groups()
    return {"company": company.title(), "doc_period": int(year),
            "doc_type": {"10K": "10k", "10Q": "10q", "8K": "8k", "EARNINGS": "Earnings"}.get(kind, kind.lower())}


# ---------- один документ ----------
def build_chunks(pdf: Path) -> tuple[str, list[dict]]:
    s03_parse.parse_doc(pdf)  # парсинг с кешем по хешу: уже разобранный файл не парсится
    sha = s03_parse.sha256(pdf)
    record = json.loads((s03_parse.CACHE / f"{sha}.json").read_text(encoding="utf-8"))
    # Кеш адресуется СОДЕРЖИМЫМ, а имя — свойство файла. Тот же PDF под другим именем
    # (копия, переименование) должен попасть в индекс под СВОИМ именем, а не под тем, с каким парсился впервые.
    record["doc_name"] = pdf.stem
    norm = s05_normalize.normalize(record)
    chunks = s06_chunk.chunk_doc(norm, get_meta(pdf.stem))
    return sha, chunks


NUM_CELL = re.compile(r"^[\s$€£(),.%*\-–—0-9]*$")
YEAR_CELL = re.compile(r"^(19|20)\d{2}$")


def skeleton(text: str) -> str:
    """Текст для поиска: строки вне таблиц как есть; из таблиц — только ячейки со словами (шапка, названия строк)
    и годы, без чисел и без повторов. «| Income from operations | 398 | 923 |» -> «Income from operations»."""
    out, labels, seen = [], [], set()

    def flush():
        if labels:
            out.append("Table: " + "; ".join(labels))
            labels.clear()

    for line in text.splitlines():
        st = line.strip()
        if not st.startswith("|"):
            flush()
            out.append(line)
            continue
        for cell in (c.strip() for c in st.strip("|").split("|")):
            if not cell or re.fullmatch(r"[-: ]+", cell) or (NUM_CELL.match(cell) and not YEAR_CELL.match(cell)):
                continue
            if cell.lower() not in seen:
                seen.add(cell.lower())
                labels.append(cell)
    flush()
    return "\n".join(out).strip()


def search_text(chunk: dict) -> str:
    return skeleton(chunk["text"]) if INDEX_MODE == "skeleton" and chunk.get("has_table") else chunk["text"]


def index_doc(client: QdrantClient, pdf: Path) -> int:
    sha, chunks = build_chunks(pdf)
    texts = [search_text(c) for c in chunks]
    vectors = embed(texts)
    # id = имя + хеш + номер чанка: стабилен между запусками (upsert не плодит дублей),
    # и две копии одного PDF под разными именами не перезаписывают друг друга
    # версия обработки входит в id: новые точки не перезаписывают старые на месте, а старые (в т.ч. «лишний хвост»,
    # если чанков стало меньше) удаляются ниже целиком
    points = [models.PointStruct(id=str(uuid.uuid5(POINT_NS, f"{pdf.stem}|v{INDEX_VERSION}|{c['chunk_id']}")),
                                 vector=v.tolist(), payload={**c, "index_version": INDEX_VERSION,
                                                             **({"search_text": t} if INDEX_MODE == "skeleton" else {})})
              for c, v, t in zip(chunks, vectors, texts)]
    for start in range(0, len(points), 256):
        client.upsert(COLLECTION, points=points[start:start + 256], wait=True)
    # только ПОСЛЕ успешной вставки новой версии убираем старые — документ ни на секунду не пропадает из поиска
    client.delete(COLLECTION, points_selector=by_doc(pdf.stem, keep_sha=sha), wait=True)
    return len(points)


# ---------- синхронизация ----------
def plan(client: QdrantClient) -> dict[str, list]:
    on_disk = {p.stem: p for p in sorted(RAW.glob("*.pdf"))}
    in_index = indexed_docs(client)
    result = {"new": [], "changed": [], "deleted": [], "unchanged": []}
    for name, pdf in on_disk.items():
        sha = s03_parse.sha256(pdf)
        if name not in in_index:
            result["new"].append(pdf)
        elif in_index[name] != {version_key(sha, INDEX_VERSION)}:  # другой хеш, старая обработка или хвост замены
            result["changed"].append(pdf)
        else:
            result["unchanged"].append(pdf)
    result["deleted"] = sorted(set(in_index) - set(on_disk))
    return result


def main() -> None:
    client = get_client()
    ensure_collection(client)
    p = plan(client)
    print("План: " + ", ".join(f"{k}={len(v)}" for k, v in p.items()))
    for k in ("new", "changed", "deleted"):
        for x in p[k]:
            print(f"  {k:8} {x.stem if isinstance(x, Path) else x}")
    if "--dry-run" in sys.argv:
        return

    for name in p["deleted"]:
        client.delete(COLLECTION, points_selector=by_doc(name), wait=True)
        print(f"[deleted] {name}")
    for pdf in p["new"] + p["changed"]:
        t0 = time.perf_counter()
        print(f"== {pdf.stem}")
        n = index_doc(client, pdf)
        print(f"[indexed] {pdf.stem}: {n} точек за {time.perf_counter() - t0:.0f}с")

    total = client.count(COLLECTION, exact=True).count
    print(f"\nВ коллекции {COLLECTION}: {total} точек, документов: {len(indexed_docs(client))}")


if __name__ == "__main__":
    main()