"""Этап 5е: метрики БЕЗ эталона — то, чем следят за качеством на вопросах пользователей, где ответа-эталона нет.

1) faithfulness — каждое утверждение ответа подтверждается источниками, которые видел генератор.
   Свой судья (Haiku), а не готовая метрика: DeepEval FaithfulnessMetric считает утверждение верным, если оно
   НЕ ПРОТИВОРЕЧИТ контексту, — неподтверждённые цифры «из головы» он пропускает. Нам нужна строгая проверка:
   supported (есть в источниках или правильно ВЫЧИСЛЕНО из цифр источников) / unsupported / contradicted.
   Отдельный вид утверждений — absence («в источниках нет X»): если X в источниках есть, это ЛОЖНЫЙ ОТКАЗ
   (как quick ratio и v5_053), и эталон для его поимки не нужен.
2) context relevance — бесплатно: оценки реранкера 0–3 у top-5 уже посчитаны (есть ли passage с оценкой 3).

Проверка самих метрик: канарейка (выдуманный ответ обязан получить низкий faithfulness) и сверка с вердиктом
судьи С эталоном на FinanceBench + v4 + v5 — где расходятся и почему.

  python s18_reference_free.py              # FB + v4 + v5; ответы/поиск из кеша, новые только вызовы метрики
  python s18_reference_free.py --sets fb    # только FinanceBench
Выход: таблицы + разбор; out/eval/reference_free.jsonl
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import llm
import s07_index
from s08_retrieval_eval import gold_questions
from s09_query_filters import analyze
from s11_answer import TOP_N, generate, sources_block
from s15_decompose import retrieve

OUT, SYNTH = Path("out/eval"), Path("out/synth")

FAITH_SYSTEM = """You check whether an answer about company filings is grounded in the numbered SOURCES it was written from.
List every checkable claim in the ANSWER (skip pure formatting and restatements of the question):
- kind "fact": a number, date, name or statement about the company;
- kind "calculation": a value computed from other numbers (a ratio, difference, percentage, sum);
- kind "absence": a statement that the sources do NOT contain something (e.g. "the sources don't give FY2023 current liabilities");
- kind "background": general financial knowledge or commentary that is not a claim about this company's figures \
(a standard metric definition, a unit convention such as "in millions", an opinion on what analysts usually look at).
Verdict for each claim:
- "supported": stated in the sources (allow rounding and unit conversion), or correctly computed from figures stated \
in the sources; for "absence": the sources indeed do not contain it;
- "unsupported": not found in the sources and not computable from them (possibly from outside knowledge);
- "contradicted": the sources state something different, the arithmetic is wrong, or (for "absence") the sources DO \
contain the information.
For "background" claims: "supported" if they are standard, correct general knowledge; "contradicted" if wrong.
Judge company-specific claims only against the sources, not your own knowledge. Quote the source id(s) you used."""

FAITH_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object",
        "properties": {"claim": {"type": "string"},
                       "kind": {"type": "string", "enum": ["fact", "calculation", "absence", "background"]},
                       "verdict": {"type": "string", "enum": ["supported", "unsupported", "contradicted"]},
                       "sources": {"type": "array", "items": {"type": "integer"}},
                       "note": {"type": "string"}},
        "required": ["claim", "kind", "verdict", "sources", "note"], "additionalProperties": False}}},
    "required": ["claims"], "additionalProperties": False,
}
# v2 (живой тест Tesla): прежний refusal = «есть подтверждённое утверждение об отсутствии» срабатывал на 15 из 23
# ответов — почти всегда на ВЕРНЫХ расчётных («прямой цифры нет, считаю: 13,01 − 8,28»). Отказ — это когда ответ
# НЕ ДАЛ то, о чём спросили, а не когда он честно назвал цифру расчётной. Источники для этого не нужны: вопрос + ответ.
ANSWERED_SYSTEM = """Did the ANSWER give the user what the QUESTION asks for?
- "full": it gives the requested value(s) or conclusion. A value the answer computes itself from reported figures \
counts as given, even if the answer says the figure is not stated directly.
- "partial": it gives only part of what was asked (e.g. some of the requested quarters, a combined total instead of \
the single period asked for) and says the rest is missing.
- "none": it gives no value or conclusion for what was asked (declines, says the data is not available).
Judge only completeness against the question, not correctness."""
ANSWERED_SCHEMA = {
    "type": "object",
    "properties": {"answered": {"type": "string", "enum": ["full", "partial", "none"]}, "note": {"type": "string"}},
    "required": ["answered", "note"], "additionalProperties": False,
}


def answered(question: str, answer: str) -> str:
    out, _ = llm.call_json(
        [{"role": "system", "content": ANSWERED_SYSTEM},
         {"role": "user", "content": f"QUESTION:\n{question}\n\nANSWER:\n{answer}"}],
        ANSWERED_SCHEMA, name="answered", max_tokens=300)
    return out["answered"]


CANARY = "PepsiCo's FY2021 capital expenditure was $12.9 billion [1], up 40% from FY2020 [2]."


def faithfulness(top, answer: str, question: str | None = None) -> dict:
    out, usage = llm.call_json(
        [{"role": "system", "content": FAITH_SYSTEM},
         {"role": "user", "content": f"SOURCES:\n\n{sources_block(top)}\n\nANSWER:\n{answer}"}],
        FAITH_SCHEMA, name="faithfulness", max_tokens=4000)
    claims = out["claims"]
    scored = [x for x in claims if x["kind"] != "background"]  # общие знания в оценку не входят (v1: шум «in millions»)
    n = len(scored)
    c = Counter(x["verdict"] for x in scored)
    res = {"claims": claims, "n_claims": n, "score": c["supported"] / n if n else 1.0,
            "unsupported": c["unsupported"], "contradicted": c["contradicted"],
            "false_refusal": any(x["kind"] == "absence" and x["verdict"] == "contradicted" for x in claims),
            # отказ: бот сказал «в источниках нет», и это ПРАВДА относительно того, что он получил.
            # faithfulness такой отказ не ловит (он честный) — поэтому считаем долю отказов отдельным сигналом
            "refusal": any(x["kind"] == "absence" and x["verdict"] == "supported" for x in claims),
            "cached": usage.get("cached", False)}
    if question:  # v2: отказ = ответ не дал запрошенное (full / partial / none), а не «упомянул отсутствие»
        res["answered"] = answered(question, answer)
        res["refusal"] = res["answered"] != "full"
    return res


def load_sets(names: list[str], client) -> list[dict]:
    items = []
    if "fb" in names:
        verdicts = {}
        p = OUT / "answers_dec_hyb.jsonl"
        if p.exists():
            verdicts = {r["question"]: r["verdict"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
        docs = s07_index.indexed_docs(client)
        for q in gold_questions(set(docs)):
            items.append({"set": "fb", "id": "fb", "type": "financebench", "question": q["question"],
                          "verdict": verdicts.get(q["question"])})
    for tag in [n for n in names if n != "fb"]:
        p = OUT / f"testset_{tag}_answers_dec_hyb.jsonl"
        verdicts = {r["id"]: r["verdict"] for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())} \
            if p.exists() else {}
        for q in map(json.loads, (SYNTH / f"testset_{tag}.jsonl").read_text(encoding="utf-8").splitlines()):
            items.append({"set": tag, "id": q["id"], "type": q["type"], "question": q["question"],
                          "verdict": verdicts.get(q["id"])})
    return items


def main() -> None:
    names = sys.argv[sys.argv.index("--sets") + 1].split(",") if "--sets" in sys.argv else ["fb", "v4", "v5"]
    client = s07_index.get_client()
    companies = sorted({s07_index.get_meta(d)["company"] for d in s07_index.indexed_docs(client)})
    items = load_sets(names, client)

    rows = []
    for i, it in enumerate(items, 1):
        a, _ = analyze(it["question"], companies)
        top, _, _, _ = retrieve(client, it["question"], a, TOP_N)  # тот же путь, что у бота -> из кеша
        answer, _ = generate(it["question"], top)
        if i == 1:  # канарейка на источниках первого вопроса: выдуманные цифры обязаны провалиться
            can = faithfulness(top, CANARY)
            ok = can["score"] < 0.5
            print(f"Канарейка: faithfulness={can['score']:.2f}, unsupported={can['unsupported']}, "
                  f"contradicted={can['contradicted']} {'✓' if ok else '✗ МЕТРИКЕ НЕЛЬЗЯ ВЕРИТЬ'}\n")
        f = faithfulness(top, answer)
        scores = [getattr(h, "llm_score", 0) for h in top]
        rows.append({**it, "answer": answer, **{k: v for k, v in f.items() if k != "cached"},
                     "ctx_has3": 3 in scores, "ctx_mean": sum(scores) / len(scores) / 3 if scores else 0.0})
        flag = "" if f["score"] == 1 else f"  faith={f['score']:.2f}" + (" ЛОЖНЫЙ ОТКАЗ" if f["false_refusal"] else "")
        print(f"[{i:>3}/{len(items)}] {it['set']:3} {it['type']:14} {str(it['verdict']):9}{flag}")

    print("\n                 вопросов  faith(ср.)  faith=1   contradicted  ложный отказ  отказы  ctx: есть «3»")
    for s in names:
        rs = [r for r in rows if r["set"] == s]
        if rs:
            print(f"  {s:14} {len(rs):9}  {statistics.mean(r['score'] for r in rs):10.2f}  "
                  f"{sum(r['score'] == 1 for r in rs) / len(rs):7.0%}  {sum(r['contradicted'] > 0 for r in rs):13}  "
                  f"{sum(r['false_refusal'] for r in rs):12}  {sum(r['refusal'] for r in rs) / len(rs):6.0%}"
                  f"  {sum(r['ctx_has3'] for r in rs) / len(rs):13.0%}")

    judged = [r for r in rows if r["verdict"] in ("correct", "incorrect")]
    print("\nСверка с судьёй С эталоном (строки — вердикт судьи):")
    print("                 faith=1  faith<1  есть contradicted   отказ   ctx «3» есть  нет")
    for v in ("correct", "incorrect"):
        rs = [r for r in judged if r["verdict"] == v and r["type"] != "unanswerable"]  # отказ там — правильный ответ
        print(f"  {v:12} {sum(r['score'] == 1 for r in rs):9} {sum(r['score'] < 1 for r in rs):8}"
              f" {sum(r['contradicted'] > 0 for r in rs):18} {sum(r['refusal'] for r in rs):7}"
              f"  {sum(r['ctx_has3'] for r in rs):13} {sum(not r['ctx_has3'] for r in rs):4}")

    print("\nОтветы с неподтверждёнными / противоречащими утверждениями (проверить глазами):")
    for r in rows:
        bad = [c for c in r["claims"] if c["verdict"] != "supported" and c["kind"] != "background"]
        if bad:
            print(f"\n• {r['set']} {r['id']} [{r['type']}] судья: {r['verdict']}  faith={r['score']:.2f}\n  {r['question'][:110]}")
            for c in bad[:4]:
                print(f"    {c['verdict']:12} {c['kind']:11} {c['claim'][:110]}\n{'':29}↳ {c['note'][:120]}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "reference_free.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()