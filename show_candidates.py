"""Все 20 кандидатов поиска и их оценки реранкера для одного вопроса FinanceBench (из кеша -> бесплатно).
Отвечает на вопрос: эталонной страницы нет в top-5 потому, что её не нашёл ПОИСК, или потому, что её занизил РЕРАНК?

  ANALYZER=2 python show_candidates.py "quick ratio"
"""
import sys

import s07_index
from s08_retrieval_eval import gold_questions
from s09_query_filters import analyze, to_filter
from s10_rerank import RETRIEVAL, candidates, rerank

needle = sys.argv[1].lower()
client = s07_index.get_client()
docs = s07_index.indexed_docs(client)
companies = sorted({s07_index.get_meta(d)["company"] for d in docs})
q = next(q for q in gold_questions(set(docs)) if needle in q["question"].lower())
gold = {e["evidence_page_num"] for e in q["evidence"]}
print(f"Эталон: {q['doc_name']} стр.{sorted(p + 1 for p in gold)}\n")

a, _ = analyze(q["question"], companies)
hits = candidates(client, s07_index.embed([a["search_query"]])[0], to_filter(a), a["search_query"])  # текст нужен для BM25
print(f"Режим поиска: {RETRIEVAL}")
ranked, _ = rerank(q["question"], hits)
vec_rank = {id(h.payload): i + 1 for i, h in enumerate(hits)}
print(" реранк   поиск  оценка  документ")
for i, h in enumerate(ranked, 1):
    ok = "✓" if h.payload["doc_name"] == q["doc_name"] and gold & set(h.payload["pages"]) else " "
    print(f"  {i:>4}  {vec_rank.get(id(h.payload), '?'):>6}  {h.llm_score:>6}  {ok} {h.payload['doc_name']} "
          f"стр.{[p + 1 for p in h.payload['pages']]} {' › '.join(h.payload['section'])[:60]}")
if not any(h.payload["doc_name"] == q["doc_name"] and gold & set(h.payload["pages"]) for h in hits):
    print("\nЭталонной страницы нет среди кандидатов: её не нашёл ПОИСК (реранк её даже не видел).")