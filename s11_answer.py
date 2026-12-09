"""Этап 4г: полный пайплайн ответа + правильность против эталонов FinanceBench.

  вопрос -> разбор (Haiku) -> фильтр+поиск top-20 -> реранкер top-5 -> ответ с цитатами (Haiku)
         -> судья: Haiku по всем, Sonnet перепроверяет вердикты «неверно» (каскад) + канарейка

  python s11_answer.py
Выход: точность, таблица page@5 × правильность, задержка по этапам, стоимость; out/eval/answers.jsonl
Повторный запуск бесплатный (кеш LLM); чтобы честно померить задержку — смотри на первый прогон.
"""
import json
import statistics
import time
from pathlib import Path

import llm
import s07_index
from s08_retrieval_eval import gold_questions
from s09_query_filters import analyze, score, to_filter
from s10_rerank import RETRIEVAL
from s15_decompose import DECOMPOSE, retrieve
from s19_doc_context import DOC_EXPAND

OUT = Path("out/eval")
TOP_N = 5
PRICE = {llm.HAIKU: (0.10, 0.50)}  # $ за 1M токенов in/out (OpenRouter); Sonnet считаем отдельно, только судья

GEN_SYSTEM = """You answer questions about company financial filings using ONLY the numbered sources below.
Rules:
- Cite the source after every fact or number, like [2]. Use only facts present in the sources.
- Pay attention to the company, document and fiscal period of each source; prefer full-year figures for fiscal-year questions.
- If a calculation is needed, show the formula and the input numbers with citations, then the result.
- If the sources do not contain what is needed, say so plainly and do not guess.
- Be concise: the answer first, then a short justification."""

JUDGE_SYSTEM = """You grade an answer to a financial question against the reference answer.
Verdict "correct" if the candidate's final answer agrees with the reference in substance:
- numbers match after rounding and unit conversion (e.g. "$4.6 billion" = "4,625 million"; 16.5% vs 16.46%);
- extra correct detail is fine; a different but equivalent wording is fine.
Verdict "incorrect" if the key figure or conclusion differs, is missing, or the candidate refuses to answer.
Judge only against the reference; do not use outside knowledge."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": ["correct", "incorrect"]}},
    "required": ["reason", "verdict"], "additionalProperties": False,
}


def sources_block(hits) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        pages = ", ".join(str(p + 1) for p in h.payload["pages"])
        parts.append(f"[{i}] {h.payload['doc_name']}, p. {pages}\n{h.payload['text']}")
    return "\n\n".join(parts)


def generate(question: str, hits) -> tuple[str, dict]:
    return llm.call_text([{"role": "system", "content": GEN_SYSTEM},
                          {"role": "user", "content": f"Sources:\n\n{sources_block(hits)}\n\nQuestion: {question}"}])


def judge(question: str, reference: str, candidate: str, model: str = llm.HAIKU) -> dict:
    out, _ = llm.call_json(
        [{"role": "system", "content": JUDGE_SYSTEM},
         {"role": "user", "content": f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {candidate}"}],
        JUDGE_SCHEMA, name="judge", model=model)
    return out


def cost(usage: dict, model: str = llm.HAIKU) -> float:
    pin, pout = PRICE[model]
    return (usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout) / 1e6


def main() -> None:
    client = s07_index.get_client()
    docs = s07_index.indexed_docs(client)
    questions = gold_questions(set(docs))
    companies = sorted({s07_index.get_meta(d)["company"] for d in docs})

    # канарейка: судья ОБЯЗАН забраковать выдуманный ответ, иначе его вердиктам верить нельзя
    canary_q = next(q for q in questions if "capital expenditure" in q["question"])
    canary = judge(canary_q["question"], canary_q["answer"],
                   "PepsiCo's FY2021 capital expenditure was $12.9 billion [1].")
    print(f"Канарейка (выдуманный ответ): судья сказал «{canary['verdict']}» "
          f"{'✓' if canary['verdict'] == 'incorrect' else '✗ СУДЬЕ НЕЛЬЗЯ ВЕРИТЬ'}\n")

    rows, stage_sec, total_cost = [], {"analyze": [], "decompose": [], "rerank": [], "generate": [], "search+rerank": []}, 0.0
    for q in questions:
        a, u_an = analyze(q["question"], companies)
        t0 = time.perf_counter()
        top, u_dec, u_rr, subs = retrieve(client, q["question"], a, TOP_N)
        t_search = time.perf_counter() - t0
        answer, u_gen = generate(q["question"], top)

        for name, u in (("analyze", u_an), ("decompose", u_dec), ("rerank", u_rr), ("generate", u_gen)):
            if u and not u.get("cached"):
                stage_sec[name].append(u["seconds"])
                total_cost += cost(u)
        stage_sec["search+rerank"].append(t_search)

        v = judge(q["question"], q["answer"], answer)
        verdict, by = v["verdict"], "haiku"
        if verdict == "incorrect":  # каскад: Sonnet перепроверяет только провалы
            v2 = judge(q["question"], q["answer"], answer, model=llm.SONNET)
            verdict, by = v2["verdict"], "sonnet" if v2["verdict"] != v["verdict"] else "haiku+sonnet"
            v = v2
        rows.append({"question": q["question"], "gold_answer": q["answer"], "answer": answer,
                     "verdict": verdict, "judged_by": by, "judge_reason": v["reason"], "subs": subs,
                     "page@5": score(q, top)["page@5"], "gold_doc": q["doc_name"],
                     "sources": [f"{h.payload['doc_name']} p.{[p + 1 for p in h.payload['pages']]}" for h in top]})

    n = len(rows)
    correct = sum(r["verdict"] == "correct" for r in rows)
    print(f"Правильных ответов: {correct}/{n} = {correct / n:.0%}   "
          f"(Sonnet отменил провалов Haiku: {sum(r['judged_by'] == 'sonnet' for r in rows)})\n")

    print("              ответ верен  ответ неверен")
    for hit in (True, False):
        sub = [r for r in rows if r["page@5"] == hit]
        print(f"page@5 {'✓' if hit else '✗'}      {sum(r['verdict'] == 'correct' for r in sub):11}  "
              f"{sum(r['verdict'] != 'correct' for r in sub):13}")

    print("\nЗадержка по этапам (только реальные вызовы, не кеш):")
    total_med = 0.0
    for name, secs in stage_sec.items():
        if secs:
            med = statistics.median(secs)
            total_med += med
            print(f"  {name:9} медиана {med:4.1f}с  макс {max(secs):4.1f}с  (n={len(secs)})")
        else:
            print(f"  {name:9} — всё из кеша")
    print(f"  сумма медиан ≈ {total_med:.1f}с;  новые вызовы Haiku в этом прогоне: ${total_cost:.4f}")

    print("\nНеверные ответы:")
    for r in rows:
        if r["verdict"] == "correct":
            continue
        print(f"\n✗ {r['question'][:100]}")
        print(f"  эталон: {r['gold_answer'][:150]}")
        print(f"  ответ:  {r['answer'][:300].replace(chr(10), ' ')}")
        print(f"  судья:  {r['judge_reason'][:200]}")
        print(f"  page@5 {'✓' if r['page@5'] else '✗'}; источники: {r['sources']}")

    OUT.mkdir(parents=True, exist_ok=True)
    name = "answers" + ("_dec" if DECOMPOSE else "") + ("_hyb" if RETRIEVAL == "hybrid" else "") + ("_doc" if DOC_EXPAND else "") + ".jsonl"
    with open(OUT / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()