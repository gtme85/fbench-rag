"""Этап 4в: гибридный поиск (векторы + BM25) — индекс и замер ПОИСКА до прогона ответов.

  python s16_hybrid.py index    # создать полнотекстовый индекс с BM25 по полю text (один раз; без переиндексации)
  ANALYZER=2 python s16_hybrid.py eval     # dense vs hybrid на 20 вопросах FinanceBench

Замер: page@5 / page@20 у КАНДИДАТОВ (до реранка) и page@5 после реранка — что увидит генератор.
Разбор вопросов анализатором и реранк берутся из кеша LLM там, где кандидаты не изменились.
"""
import sys
import time

import s07_index
from s08_retrieval_eval import gold_questions
from s09_query_filters import analyze, score, to_filter
from s10_rerank import candidates, rerank


def build_index() -> None:
    client = s07_index.get_client()
    t0 = time.perf_counter()
    client.create_payload_index(s07_index.COLLECTION, field_name="text", field_schema=s07_index.TEXT_INDEX, wait=True)
    info = client.get_collection(s07_index.COLLECTION)
    print(f"Индекс по text создан за {time.perf_counter() - t0:.0f}с; "
          f"payload-индексы: {sorted(info.payload_schema)}; точек: {info.points_count}")


def evaluate() -> None:
    client = s07_index.get_client()
    docs = s07_index.indexed_docs(client)
    questions = gold_questions(set(docs))
    companies = sorted({s07_index.get_meta(d)["company"] for d in docs})

    rows = {"dense": [], "hybrid": []}
    for q in questions:
        a, _ = analyze(q["question"], companies)
        vec = s07_index.embed([a["search_query"]])[0]
        for mode in rows:
            hits = candidates(client, vec, to_filter(a), a["search_query"], mode=mode)
            ranked, _ = rerank(q["question"], hits)
            rows[mode].append({"cand": score(q, hits), "rr": score(q, ranked), "q": q["question"]})

    n = len(questions)
    print(f"\n{'':8} {'кандидаты page@5':>17} {'page@20':>8} {'после реранка page@5':>22} {'MRR':>6}")
    for mode, rs in rows.items():
        print(f"{mode:8} {sum(r['cand']['page@5'] for r in rs) / n:17.0%} {sum(r['cand']['page@20'] for r in rs) / n:8.0%}"
              f" {sum(r['rr']['page@5'] for r in rs) / n:22.0%} {sum(r['rr']['rr'] for r in rs) / n:6.2f}")

    print("\nГде режимы разошлись (после реранка page@5):")
    for d, h in zip(rows["dense"], rows["hybrid"]):
        if d["rr"]["page@5"] != h["rr"]["page@5"] or d["cand"]["page@20"] != h["cand"]["page@20"]:
            print(f"  dense {'✓' if d['rr']['page@5'] else '✗'} (в 20: {'✓' if d['cand']['page@20'] else '✗'})  "
                  f"hybrid {'✓' if h['rr']['page@5'] else '✗'} (в 20: {'✓' if h['cand']['page@20'] else '✗'})  {d['q'][:80]}")
            print(f"      hybrid top3: {h['rr']['top3']}")


if __name__ == "__main__":
    {"index": build_index, "eval": evaluate}[sys.argv[1]]()