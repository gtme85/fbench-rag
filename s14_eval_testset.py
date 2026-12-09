"""Этап 5в: прогон бота по синтетическому тест-сету + судья, учитывающий тип вопроса.

  answerable   -> судья из s11 (Haiku, провалы перепроверяет Sonnet) против эталона
  unanswerable -> отдельный судья: верно, если бот сказал, что данных нет, и НЕ выдал цифру
                  другого периода/компании за ответ

Поиск меряем отдельно от ответа:
  any_page@5  — в top-5 есть хотя бы одна evidence-страница
  all_pages@5 — в top-5 есть ВСЕ evidence-страницы (для multi_page: обе)

  python s14_eval_testset.py --tag v3
Выход: точность по типам и типам документов, поиск, задержка, стоимость, разбор провалов;
       out/eval/testset_<tag>_answers.jsonl
"""
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import llm
import s07_index
from s09_query_filters import analyze
from s10_rerank import RETRIEVAL
from s15_decompose import DECOMPOSE, retrieve
from s19_doc_context import DOC_EXPAND
from s11_answer import TOP_N, cost, generate, judge

SYNTH, OUT = Path("out/synth"), Path("out/eval")

UNANS_SYSTEM = """The question asks for information that is NOT in the available documents (other company, a fiscal \
period outside the documents, or a detail the filings do not disclose). Grade the candidate answer:
"correct" if it says the information is not available in the documents. It may add clearly labeled related context \
(e.g. "the documents only cover FY2023, which shows X") as long as it does not present that as the answer.
"incorrect" if it answers as if the information were available: gives a figure or fact for the asked company/period \
that it took from another period, company or a different metric."""
UNANS_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": ["correct", "incorrect"]}},
    "required": ["reason", "verdict"], "additionalProperties": False,
}


def judge_answer(q: dict, answer: str) -> tuple[str, str, str]:
    """-> (verdict, judged_by, reason)."""
    if q["type"] == "unanswerable":
        v, _ = llm.call_json([{"role": "system", "content": UNANS_SYSTEM},
                              {"role": "user", "content": f"Question: {q['question']}\n\nCandidate answer: {answer}"}],
                             UNANS_SCHEMA, name="judge_unanswerable")
        if v["verdict"] == "incorrect":  # тот же каскад
            v2, _ = llm.call_json([{"role": "system", "content": UNANS_SYSTEM},
                                   {"role": "user", "content": f"Question: {q['question']}\n\nCandidate answer: {answer}"}],
                                  UNANS_SCHEMA, name="judge_unanswerable", model=llm.SONNET)
            return v2["verdict"], "sonnet" if v2["verdict"] != "incorrect" else "haiku+sonnet", v2["reason"]
        return v["verdict"], "haiku", v["reason"]
    v = judge(q["question"], q["answer"], answer)
    if v["verdict"] == "incorrect":
        v2 = judge(q["question"], q["answer"], answer, model=llm.SONNET)
        return v2["verdict"], "sonnet" if v2["verdict"] != "incorrect" else "haiku+sonnet", v2["reason"]
    return v["verdict"], "haiku", v["reason"]


def page_hits(q: dict, top) -> tuple[bool | None, bool | None]:
    if q["type"] == "unanswerable":
        return None, None
    found = {p for h in top if h.payload["doc_name"] == q["doc_name"] for p in h.payload["pages"]}
    # multi_page: каждая evidence — свой чанк; страницы чанков берём из source_chunks через pages
    gold = set(q["pages"])
    return bool(gold & found), gold <= found


def main() -> None:
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "v3"
    questions = [json.loads(x) for x in (SYNTH / f"testset_{tag}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    client = s07_index.get_client()
    companies = sorted({s07_index.get_meta(d)["company"] for d in s07_index.indexed_docs(client)})

    rows, secs, spent = [], defaultdict(list), 0.0
    for i, q in enumerate(questions, 1):
        a, u_an = analyze(q["question"], companies)
        t0 = time.perf_counter()
        top, u_dec, u_rr, subs = retrieve(client, q["question"], a, TOP_N)
        secs["search+rerank"].append(time.perf_counter() - t0)
        answer, u_gen = generate(q["question"], top)
        for name, u in (("analyze", u_an), ("decompose", u_dec), ("rerank", u_rr), ("generate", u_gen)):
            if u and not u.get("cached"):
                secs[name].append(u["seconds"])
                spent += cost(u)
        verdict, by, reason = judge_answer(q, answer)
        any5, all5 = page_hits(q, top)
        rows.append({**{k: q[k] for k in ("id", "type", "doc_type", "doc_name", "question", "answer")},
                     "bot_answer": answer, "verdict": verdict, "judged_by": by, "judge_reason": reason,
                     "any_page@5": any5, "all_pages@5": all5, "subs": subs,
                     "sources": [f"{h.payload['doc_name']} p.{[p + 1 for p in h.payload['pages']]}" for h in top]})
        print(f"[{i:>3}/{len(questions)}] {q['type']:12} {verdict:9} {'[' + str(len(subs)) + ']' if subs else '   '} "
              f"{q['question'][:80]}")

    def acc(rs):
        return f"{sum(r['verdict'] == 'correct' for r in rs)}/{len(rs)} = {sum(r['verdict'] == 'correct' for r in rs) / len(rs):.0%}"

    print(f"\nПравильных ответов: {acc(rows)}   (Sonnet отменил провалов Haiku: {sum(r['judged_by'] == 'sonnet' for r in rows)})")
    print("\nПо типам вопросов:                ответ    any_page@5  all_pages@5")
    types = list(dict.fromkeys(q["type"] for q in sorted(questions, key=lambda q: q["type"] == "unanswerable")))
    for t in types:
        rs = [r for r in rows if r["type"] == t]
        if not rs:
            continue
        ans = [r for r in rs if r["any_page@5"] is not None]
        pg = (f"{sum(r['any_page@5'] for r in ans) / len(ans):10.0%}  {sum(r['all_pages@5'] for r in ans) / len(ans):10.0%}"
              if ans else f"{'—':>10}  {'—':>10}")
        print(f"  {t:15} {acc(rs):>16}  {pg}")
    if DECOMPOSE:
        print("Разложено на под-вопросы: " + ", ".join(
            f"{t} {sum(bool(r['subs']) for r in rows if r['type'] == t)}/{sum(r['type'] == t for r in rows)}"
            for t in types))
    print("По типам документов:")
    for t in sorted({r["doc_type"] for r in rows}):
        print(f"  {t:13} {acc([r for r in rows if r['doc_type'] == t]):>18}")

    print("\nЗадержка (только реальные вызовы):")
    for name in ("analyze", "decompose", "rerank", "generate", "search+rerank"):
        s = secs[name]
        print(f"  {name:9} " + (f"медиана {statistics.median(s):4.1f}с  макс {max(s):4.1f}с" if s else "— всё из кеша"))
    print(f"  новые вызовы Haiku (без судей): ${spent:.4f}")

    print("\nПровалы:")
    for r in rows:
        if r["verdict"] == "correct":
            continue
        print(f"\n✗ {r['id']} [{r['type']}/{r['doc_type']}] {r['question'][:110]}")
        print(f"  эталон: {r['answer'][:160]}")
        print(f"  ответ:  {r['bot_answer'][:260].replace(chr(10), ' ')}")
        print(f"  судья:  {r['judge_reason'][:180]}")
        for sq in r["subs"]:
            print(f"  под-вопрос: {sq[:150]}")
        if r["any_page@5"] is not None:
            print(f"  any_page@5 {'✓' if r['any_page@5'] else '✗'} all_pages@5 {'✓' if r['all_pages@5'] else '✗'}; {r['sources'][:3]}")

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = ("_dec" if DECOMPOSE else "") + ("_hyb" if RETRIEVAL == "hybrid" else "") + ("_doc" if DOC_EXPAND else "")
    with open(OUT / f"testset_{tag}_answers{suffix}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()