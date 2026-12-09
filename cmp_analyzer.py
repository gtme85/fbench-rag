"""Сравнить разбор вопроса анализатором версий 1 и 2 (оба ответа уже в кеше LLM -> бесплатно).

  python cmp_analyzer.py "quick ratio"      # подстрока вопроса FinanceBench
Печатает для каждой версии: годы, тип периода, тип документа, search_query, фильтр и top-5 после поиска+реранка.
"""
import importlib
import os
import sys

import s07_index
from s08_retrieval_eval import gold_questions

needle = sys.argv[1].lower()
client = s07_index.get_client()
docs = s07_index.indexed_docs(client)
companies = sorted({s07_index.get_meta(d)["company"] for d in docs})
q = next(q for q in gold_questions(set(docs)) if needle in q["question"].lower())
gold = sorted({e["evidence_page_num"] + 1 for e in q["evidence"]})
print(f"Вопрос: {q['question']}\nЭталон: {q['doc_name']} стр.{gold}\n")

os.environ["DECOMPOSE"] = "1"
for version in ("1", "2"):
    os.environ["ANALYZER"] = version
    import s09_query_filters, s15_decompose
    importlib.reload(s09_query_filters)
    importlib.reload(s15_decompose)
    a, u = s09_query_filters.analyze(q["question"], companies)
    top, _, _, subs = s15_decompose.retrieve(client, q["question"], a, 5)
    print(f"=== ANALYZER={version} {'(из кеша)' if u.get('cached') else '(НОВЫЙ вызов)'}")
    for k in ("fiscal_years", "period_type", "doc_types", "search_query"):
        print(f"  {k:13} {a[k]}")
    for s in subs:
        print(f"  под-вопрос:   {s[:140]}")
    for h in top:
        mark = "✓" if h.payload["doc_name"] == q["doc_name"] and set(p + 1 for p in h.payload["pages"]) & set(gold) else " "
        print(f"  {mark} [{h.llm_score}] {h.payload['doc_name']} стр.{[p + 1 for p in h.payload['pages']]} "
              f"{' › '.join(h.payload['section'])[:70]}")
    print()