"""Почему BM25 не находит страницу? Показывает чанки страницы и их место в выдаче ТОЛЬКО BM25 (без векторов).

  python bm25_probe.py AMCOR_2023_10K 52 "quick ratio"
Аргументы: документ, страница (как в PDF, с 1), подстрока вопроса FinanceBench (берётся его search_query из кеша).
"""
import os
import sys

from qdrant_client import models

import s07_index
from s08_retrieval_eval import gold_questions
from s09_query_filters import analyze, to_filter

doc, page, needle = sys.argv[1], int(sys.argv[2]) - 1, sys.argv[3].lower()
client = s07_index.get_client()
docs = s07_index.indexed_docs(client)
companies = sorted({s07_index.get_meta(d)["company"] for d in docs})
q = next(q for q in gold_questions(set(docs)) if needle in q["question"].lower())
a, _ = analyze(q["question"], companies)

flt_doc = models.Filter(must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc))])
pts, _ = client.scroll(s07_index.COLLECTION, scroll_filter=flt_doc, limit=2000, with_payload=True)
target = {p.id: p for p in pts if page in p.payload["pages"]}
print(f"Чанков на стр.{page + 1} в {doc}: {len(target)}")
for p in target.values():
    t = p.payload["text"]
    print(f"  {p.payload['chunk_id']} | {' › '.join(p.payload['section'])[:80]} | символов {len(t)} | "
          f"'current liabilities' ×{t.lower().count('current liabilities')}")
    print(f"     начало: {t[:160]!r}")

for label, text in (("search_query анализатора", a["search_query"]),
                    ("короткий запрос", "total current assets total current liabilities balance sheet")):
    res = client.query_points(s07_index.COLLECTION, query=models.TextQuery(text=text), using=s07_index.SEARCH_FIELD,
                              query_filter=to_filter(a), limit=200, with_payload=["doc_name", "pages"]).points
    ranks = [i + 1 for i, r in enumerate(res) if r.id in target]
    print(f"\nBM25 по «{text[:90]}»")
    print(f"  места чанков страницы среди 200: {ranks or 'нет'}")
    print("  top5: " + ", ".join(f"{r.payload['doc_name']} стр.{[x + 1 for x in r.payload['pages']]}" for r in res[:5]))