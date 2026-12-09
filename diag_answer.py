"""Разбор ответа из веб-приложения: почему бот не нашёл то, что есть в документах.

  python diag_answer.py                                   # последний ответ из out/app/answers.jsonl
  python diag_answer.py --doc TESLA_2026Q3_EARNINGS --find "income from operations"

Печатает: как анализатор понял вопрос (включая search_query — на каком ЯЗЫКЕ ищем), под-вопросы,
какие источники попали в ответ; затем чанки документа, где есть искомая фраза, и их места
в выдаче векторного поиска и BM25 по тому же запросу (всё из кеша, без новых вызовов LLM, кроме разбора).
"""
import json
import sys
from pathlib import Path

from qdrant_client import models

import s07_index
from s09_query_filters import analyze, to_filter


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# --q "вопрос" — разобрать произвольный вопрос (например, провал из тест-сета) вместо последнего ответа приложения
row = ({"question": arg("--q"), "sources": [], "sub_questions": []} if arg("--q")
       else json.loads(Path("out/app/answers.jsonl").read_text(encoding="utf-8").splitlines()[-1]))
client = s07_index.get_client()
companies = sorted({s07_index.get_meta(d)["company"] for d in s07_index.indexed_docs(client)})
a, _ = analyze(row["question"], companies)
print(f"Вопрос: {row['question']}\n")
for k in ("company", "fiscal_years", "period_type", "doc_types", "search_query"):
    print(f"  {k:13} {a[k]}")
for s in row.get("sub_questions", []):
    print(f"  под-вопрос    {s}")
print("\nИсточники ответа:")
for s in row["sources"]:
    print(f"  [{s['n']}] оценка {s['score']}  {s['doc_name']} стр.{s['pages']}  {s['section'][:70]}")

doc, needle = arg("--doc"), (arg("--find") or "").lower()
if not doc:
    sys.exit()
flt_doc = models.Filter(must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc))])
pts, _ = client.scroll(s07_index.COLLECTION, scroll_filter=flt_doc, limit=2000, with_payload=True)
print(f"\nЧанков в {doc}: {len(pts)}; с «{needle}»: ", end="")
hits = [p for p in pts if needle in p.payload["text"].lower()]
print(len(hits))
targets = {p.id for p in hits}
for p in sorted(hits, key=lambda p: p.payload["chunk_id"])[:6]:
    t = p.payload["text"]
    i = t.lower().index(needle)
    print(f"\n  {p.payload['chunk_id']} стр.{[x + 1 for x in p.payload['pages']]} | {' › '.join(p.payload['section'])[:80]}")
    print("   ..." + t[max(0, i - 300): i + 400].replace("\n", "\n   ") + "...")

vec = s07_index.embed([a["search_query"]])[0]
dense = client.query_points(s07_index.COLLECTION, query=vec.tolist(), query_filter=to_filter(a), limit=100,
                           with_payload=["doc_name", "pages"]).points
bm25 = client.query_points(s07_index.COLLECTION, query=models.TextQuery(text=a["search_query"]), using=s07_index.SEARCH_FIELD,
                           query_filter=to_filter(a), limit=100, with_payload=["doc_name", "pages"]).points
print(f"\nМеста этих чанков среди 100: векторы {[i + 1 for i, p in enumerate(dense) if p.id in targets] or 'нет'}, "
      f"BM25 {[i + 1 for i, p in enumerate(bm25) if p.id in targets] or 'нет'}")
print("Топ-5 векторов: " + ", ".join(f"{p.payload['doc_name']} стр.{[x + 1 for x in p.payload['pages']]}" for p in dense[:5]))
print("Топ-5 BM25:     " + ", ".join(f"{p.payload['doc_name']} стр.{[x + 1 for x in p.payload['pages']]}" for p in bm25[:5]))