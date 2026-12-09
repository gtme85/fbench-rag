"""Тесты инкрементальной индексации: Qdrant в памяти, фальшивые эмбеддинги, docling-заглушка.
Без сети и без денег; ~10 секунд. Запуск: pytest -q test_incremental.py
"""
import hashlib
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from qdrant_client import QdrantClient

import s03_parse
import s07_index

PROJECT = Path(__file__).resolve().parent
DOCS = ["PEPSICO_2023_8K_dated-2023-05-05", "AMCOR_2022_8K_dated-2022-07-01"]  # маленькие


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "data/raw").mkdir(parents=True)
    shutil.copytree(PROJECT / "data/meta", tmp_path / "data/meta")
    for d in DOCS:
        shutil.copy(PROJECT / f"data/raw/{d}.pdf", tmp_path / "data/raw")
    monkeypatch.chdir(tmp_path)  # все пути в скриптах относительные -> работаем в песочнице
    warnings.filterwarnings("ignore")  # локальный Qdrant предупреждает, что payload-индексы ему не нужны

    client = QdrantClient(":memory:")
    monkeypatch.setattr(s07_index, "get_client", lambda: client)
    monkeypatch.setattr(s03_parse, "docling_page", lambda doc, i, ocr: "| Revenue | 100 |\n|---|---|\n| Cost | 50 |")
    calls = {"texts": 0}

    def fake_embed(texts):
        calls["texts"] += len(texts)
        return [np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=1536).tolist()
                for t in texts]

    monkeypatch.setattr(s07_index, "_call_openrouter", fake_embed)
    monkeypatch.setattr(sys, "argv", ["s07_index.py"])
    return client, calls


def state(client):
    return {k: len(v) for k, v in s07_index.indexed_docs(client).items()}, client.count(s07_index.COLLECTION).count


def resave(path: Path):
    """Новая версия файла: другой хеш (метаданные PDF), тот же текст."""
    doc = pymupdf.open(path)
    doc.set_metadata({"title": "v2"})
    tmp = path.with_suffix(".tmp")
    doc.save(tmp)
    doc.close()
    tmp.replace(path)


def test_first_run_then_idempotent(env):
    client, calls = env
    s07_index.main()
    docs, n = state(client)
    assert set(docs) == set(DOCS) and n > 0
    paid = calls["texts"]
    s07_index.main()  # повтор: ни новых точек, ни новых вызовов API
    assert state(client) == (docs, n)
    assert calls["texts"] == paid


def test_new_version_replaces_old(env):
    client, calls = env
    s07_index.main()
    _, n = state(client)
    paid = calls["texts"]
    resave(Path("data/raw") / f"{DOCS[0]}.pdf")
    assert [p.stem for p in s07_index.plan(client)["changed"]] == [DOCS[0]]
    s07_index.main()
    docs, n2 = state(client)
    assert docs[DOCS[0]] == 1          # в индексе ровно одна версия
    assert n2 == n                     # старые чанки удалены, новые вставлены
    assert calls["texts"] == paid      # текст тот же -> эмбеддинги из кеша, $0


def test_deleted_file_removed(env):
    client, _ = env
    s07_index.main()
    (Path("data/raw") / f"{DOCS[1]}.pdf").unlink()
    s07_index.main()
    docs, _ = state(client)
    assert set(docs) == {DOCS[0]}


def test_same_content_two_names(env):
    """Копия PDF под другим именем: обе в индексе под своими именами, никто никого не перезаписал."""
    client, _ = env
    s07_index.main()
    _, n = state(client)
    copy = Path("data/raw/AMCOR_2024_8K_copy.pdf")
    shutil.copy(Path("data/raw") / f"{DOCS[1]}.pdf", copy)
    s07_index.main()
    docs, n2 = state(client)
    assert set(docs) == set(DOCS) | {"AMCOR_2024_8K_copy"}
    s07_index.main()  # и повторный запуск не удаляет копию
    assert state(client) == (docs, n2)
    assert n2 > n


def test_interrupted_replace_is_repaired(env):
    """Сбой между вставкой новой версии и удалением старой: в индексе две версии -> следующий запуск чинит."""
    client, _ = env
    s07_index.main()
    pdf = Path("data/raw") / f"{DOCS[0]}.pdf"
    resave(pdf)
    real_delete = client.delete
    client.delete = lambda *a, **k: None   # «упали» до удаления старой версии
    s07_index.main()
    client.delete = real_delete
    assert state(client)[0][DOCS[0]] == 2  # грязное состояние
    s07_index.main()
    assert state(client)[0][DOCS[0]] == 1  # починено


def test_new_processing_version_reindexes_without_tail(env, monkeypatch):
    # PDF не менялись, но поменялась обработка (s05/s06) -> все документы переиндексируются,
    # а старые точки удаляются целиком, даже если новых чанков стало МЕНЬШЕ
    client, _ = env
    s07_index.main()
    _, n = state(client)
    monkeypatch.setattr(s07_index, "INDEX_VERSION", s07_index.INDEX_VERSION + 1)
    real = s07_index.s06_chunk.chunk_doc
    monkeypatch.setattr(s07_index.s06_chunk, "chunk_doc", lambda norm, meta: real(norm, meta)[:-1])  # на 1 чанк меньше
    assert sorted(p.stem for p in s07_index.plan(client)["changed"]) == sorted(DOCS)
    s07_index.main()
    docs, n2 = state(client)
    assert all(v == 1 for v in docs.values())   # одна версия на документ
    assert n2 == n - len(DOCS)                   # ни одной точки старой обработки
    assert s07_index.plan(client)["changed"] == []