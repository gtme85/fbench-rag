"""Этап 4а: качество поиска на реальных вопросах FinanceBench (только retrieval, без LLM).

Метрики для каждого вопроса (k = 1, 3, 5, 10, 20):
  doc@k   — среди top-k есть чанк из нужного документа
  page@k  — среди top-k есть чанк из нужного документа, покрывающий evidence-страницу (главная метрика)
  MRR     — 1/позиция первого чанка с нужной страницей (0, если не нашли в top-20)

Конфигурации сравниваются на ОДНИХ И ТЕХ ЖЕ вопросах:
  all          — поиск по всей коллекции
  no_exhibits  — без приложений (is_exhibit = false)

  python s08_retrieval_eval.py
Выход: таблица метрик + разбор промахов top-5; out/eval/retrieval_<config>.jsonl
"""
import json
from pathlib import Path

from qdrant_client import models

import s07_index

META = Path("data/meta")
OUT = Path("out/eval")
KS = (1, 3, 5, 10, 20)

CONFIGS = {
    "all": None,
    "no_exhibits": models.Filter(must=[models.FieldCondition(key="is_exhibit", match=models.MatchValue(value=False))]),
}


def gold_questions(indexed: set[str]) -> list[dict]:
    qs = [json.loads(x) for x in (META / "financebench_open_source.jsonl").read_text().splitlines() if x.strip()]
    return [q for q in qs if q["doc_name"] in indexed]


def evaluate(client, questions: list[dict], qvecs, flt) -> list[dict]:
    rows = []
    for q, vec in zip(questions, qvecs):
        hits = client.query_points(s07_index.COLLECTION, query=vec.tolist(), limit=max(KS), query_filter=flt,
                                   with_payload=["doc_name", "pages", "section", "is_exhibit"]).points
        gold_pages = {e["evidence_page_num"] for e in q["evidence"]}
        is_doc = [h.payload["doc_name"] == q["doc_name"] for h in hits]
        is_page = [d and bool(gold_pages & set(h.payload["pages"])) for d, h in zip(is_doc, hits)]
        first = next((i + 1 for i, ok in enumerate(is_page) if ok), None)
        rows.append({
            "id": q["financebench_id"], "question": q["question"], "doc_name": q["doc_name"],
            "gold_pages": sorted(gold_pages),
            **{f"doc@{k}": any(is_doc[:k]) for k in KS},
            **{f"page@{k}": any(is_page[:k]) for k in KS},
            "rr": 1 / first if first else 0.0,
            "top5": [{"doc": h.payload["doc_name"], "pages": h.payload["pages"], "score": round(h.score, 3),
                      "section": " › ".join(h.payload["section"][-2:])[:70]} for h in hits[:5]],
        })
    return rows


def main() -> None:
    client = s07_index.get_client()
    indexed = set(s07_index.indexed_docs(client))
    questions = gold_questions(indexed)
    qvecs = s07_index.embed([q["question"] for q in questions])  # кешируются, как и чанки
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Вопросов с документом в индексе: {len(questions)}\n")

    header = f"{'config':12}" + "".join(f"{'doc@' + str(k):>8}" for k in (1, 5, 20)) \
        + "".join(f"{'page@' + str(k):>9}" for k in KS) + f"{'MRR':>7}"
    print(header)
    results = {}
    for name, flt in CONFIGS.items():
        rows = evaluate(client, questions, qvecs, flt)
        results[name] = rows
        with open(OUT / f"retrieval_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows)
        line = f"{name:12}" + "".join(f"{sum(r[f'doc@{k}'] for r in rows) / n:8.0%}" for k in (1, 5, 20)) \
            + "".join(f"{sum(r[f'page@{k}'] for r in rows) / n:9.0%}" for k in KS) \
            + f"{sum(r['rr'] for r in rows) / n:7.2f}"
        print(line)

    print("\nПромахи page@5 (конфиг no_exhibits) — что нашлось вместо нужного:")
    for r in results["no_exhibits"]:
        if r["page@5"]:
            continue
        print(f"\n✗ {r['question'][:100]}")
        print(f"  ждали: {r['doc_name']} стр. {[p + 1 for p in r['gold_pages']]}   "
              f"(нужный документ в top-20: {'да' if r['doc@20'] else 'НЕТ'}, страница в top-20: {'да' if r['page@20'] else 'НЕТ'})")
        for h in r["top5"]:
            mark = "≈" if h["doc"] == r["doc_name"] else " "
            print(f"   {mark} {h['score']:.3f} {h['doc']:34} стр.{[p + 1 for p in h['pages']]}  {h['section']}")


if __name__ == "__main__":
    main()