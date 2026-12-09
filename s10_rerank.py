"""Этап 4в: LLM-реранкер поверх filter+rewrite (top-20 -> оценка Haiku -> top-5).

Реранкер только ПЕРЕСТАВЛЯЕТ 20 кандидатов: page@20 не меняется (это его потолок),
меняются page@1/3/5 и MRR. Сравниваем с filter+rewrite на тех же 20 вопросах.

  python s10_rerank.py
Выход: таблица, разбор изменений page@5, задержка и токены реранкера; out/eval/rerank.jsonl
"""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from qdrant_client import models

import llm
import s07_index
from s08_retrieval_eval import KS, gold_questions
from s09_query_filters import analyze, score, to_filter

OUT = Path("out/eval")
N_CANDIDATES = int(os.environ.get("N_CANDIDATES", "20"))  # сколько кандидатов получает реранк (цена реранка ~ линейна)
# RETRIEVAL=hybrid: кандидаты = RRF-слияние векторного поиска и BM25 по тексту чанка (тот же фильтр, тот же лимит 20,
# поэтому реранк стоит столько же). По умолчанию hybrid после A/B; RETRIEVAL=dense — только векторы.
RETRIEVAL = os.environ.get("RETRIEVAL", "hybrid")  # по умолчанию hybrid (FB page@5 75% -> 85%); RETRIEVAL=dense — только векторы
PAYLOAD = ["doc_name", "pages", "section", "text"]
PASSAGE_CHARS = 1800  # обрезка длинных чанков (таблиц) в промпте реранкера

SYSTEM = """You rank passages from company filings by how useful they are for answering a question.
Each passage starts with a header: company, document type, fiscal period | section.

Score every passage:
3 = contains the specific facts or numbers needed to answer (right company AND right fiscal period)
2 = directly relevant and contains part of the needed facts, or the right facts for an adjacent period that the question also asks about
1 = same topic, but not the facts needed (e.g. discussion without the figures, wrong period)
0 = irrelevant

Judge only the passage content and header; do not answer the question. Return a score for every passage id."""

SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "score": {"type": "integer", "enum": [0, 1, 2, 3]}},
        "required": ["id", "score"], "additionalProperties": False}}},
    "required": ["scores"], "additionalProperties": False,
}


def candidates(client, vec, flt, text: str | None = None, mode: str | None = None) -> list:
    """text — поисковый запрос для BM25 (нужен только в режиме hybrid)."""
    if (mode or RETRIEVAL) == "hybrid" and text:
        hits = client.query_points(
            s07_index.COLLECTION,
            prefetch=[models.Prefetch(query=vec.tolist(), filter=flt, limit=N_CANDIDATES),
                      models.Prefetch(query=models.TextQuery(text=text), using=s07_index.SEARCH_FIELD, filter=flt, limit=N_CANDIDATES)],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=N_CANDIDATES, with_payload=PAYLOAD).points
    else:
        hits = client.query_points(s07_index.COLLECTION, query=vec.tolist(), limit=N_CANDIDATES, query_filter=flt,
                                   with_payload=PAYLOAD).points
    if flt is not None and len(hits) < N_CANDIDATES:  # та же страховка, что в s09
        seen = {h.id for h in hits}
        extra = client.query_points(s07_index.COLLECTION, query=vec.tolist(), limit=N_CANDIDATES,
                                    with_payload=PAYLOAD).points
        hits += [h for h in extra if h.id not in seen][: N_CANDIDATES - len(hits)]
    return hits


def rerank(question: str, hits: list) -> tuple[list, dict]:
    passages = "\n\n".join(f"<passage id={i}>\n{h.payload['text'][:PASSAGE_CHARS]}\n</passage>"
                           for i, h in enumerate(hits))
    t0 = time.perf_counter()
    out, usage = llm.call_json(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": f"Question: {question}\n\n{passages}"}],
        SCHEMA, name="rerank", max_tokens=3000)
    usage["seconds"] = 0.0 if usage.get("cached") else time.perf_counter() - t0
    scores = {s["id"]: s["score"] for s in out["scores"] if 0 <= s["id"] < len(hits)}
    # сортировка: оценка LLM, при равенстве — исходный векторный порядок (стабильная сортировка)
    order = sorted(range(len(hits)), key=lambda i: -scores.get(i, 0))
    return [SimpleNamespace(payload=hits[i].payload, llm_score=scores.get(i, 0)) for i in order], usage


def main() -> None:
    client = s07_index.get_client()
    questions = gold_questions(set(s07_index.indexed_docs(client)))
    companies = sorted({s07_index.get_meta(d)["company"] for d in s07_index.indexed_docs(client)})
    analyses = [analyze(q["question"], companies)[0] for q in questions]  # из кеша s09
    vecs = s07_index.embed([a["search_query"] for a in analyses])

    before, after, usages, log = [], [], [], []
    for q, a, v in zip(questions, analyses, vecs):
        hits = candidates(client, v, to_filter(a))
        b = score(q, hits)
        ranked, usage = rerank(q["question"], hits)
        r = score(q, ranked)
        before.append(b), after.append(r), usages.append(usage)
        log.append({"question": q["question"], "gold_doc": q["doc_name"],
                    "gold_pages": [e["evidence_page_num"] + 1 for e in q["evidence"]],
                    "before_top5": b["top3"], "after": [
                        {"doc": h.payload["doc_name"], "pages": [p + 1 for p in h.payload["pages"]], "score": h.llm_score}
                        for h in ranked[:8]],
                    "page@5": [b["page@5"], r["page@5"]]})

    n = len(questions)
    print(f"{'config':18}" + "".join(f"{'page@' + str(k):>9}" for k in KS) + f"{'MRR':>7}")
    for name, rows in (("filter+rewrite", before), ("+ rerank", after)):
        print(f"{name:18}" + "".join(f"{sum(r[f'page@{k}'] for r in rows) / n:9.0%}" for k in KS) +
              f"{sum(r['rr'] for r in rows) / n:7.2f}")

    fresh = [u for u in usages if not u.get("cached")]
    if fresh:
        sec = sorted(u["seconds"] for u in fresh)
        print(f"\nРеранкер: {len(fresh)} вызовов, задержка медиана {sec[len(sec) // 2]:.1f}с / макс {sec[-1]:.1f}с, "
              f"токены in/out на вопрос ≈ {sum(u.get('prompt_tokens', 0) for u in fresh) // len(fresh)}"
              f"/{sum(u.get('completion_tokens', 0) for u in fresh) // len(fresh)}")

    print("\nИзменения page@5 и оставшиеся промахи:")
    for row in log:
        b5, r5 = row["page@5"]
        if b5 and r5:
            continue
        mark = {(False, True): "▲", (True, False): "▼"}.get((b5, r5), "✗")
        print(f"\n{mark} {row['question'][:95]}")
        print(f"   gold: {row['gold_doc']} стр.{row['gold_pages']}")
        for h in row["after"][:6]:
            ok = "←" if h["doc"] == row["gold_doc"] and set(h["pages"]) & set(row["gold_pages"]) else " "
            print(f"   {h['score']}  {h['doc']:34} стр.{h['pages']} {ok}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "rerank.jsonl", "w", encoding="utf-8") as f:
        for row in log:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()