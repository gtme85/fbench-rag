"""Этап 4б: разбор вопроса LLM-кой (компания, годы, тип документа, чистый запрос) -> фильтр Qdrant.

Четыре конфигурации на тех же 20 вопросах — меряем вклад каждого изменения отдельно:
  baseline        исходный вопрос, без фильтра            (= s08 'all')
  rewrite         search_query от LLM, без фильтра
  filter          исходный вопрос + фильтр компания/годы
  filter+rewrite  search_query + фильтр

  python s09_query_filters.py
Выход: таблица метрик, разбор вопросов LLM-кой (проверить глазами!), промахи; out/eval/query_analysis.jsonl
"""
import json
from pathlib import Path

from qdrant_client import models

import llm
import s07_index
from s08_retrieval_eval import KS, gold_questions

OUT = Path("out/eval")

import os

# конец финансового года по компаниям: для клиента это строка конфига, а не знание модели
FISCAL_YEAR_END = {"PepsiCo": "the last Saturday of December (fiscal year ~ calendar year)",
                   "Amcor": "June 30 (FY2023 = July 1, 2022 - June 30, 2023)"}
# Документы года Y+1 содержат цифры года Y как сравнение. Но годовую цифру всегда содержит 10-K того же года,
# а соседние документы приносят чужие похожие таблицы (Deed of Cross Guarantee вместо консолидированной).
# PERIOD_EXPAND: "interim" (по умолчанию) — расширять только для промежуточных периодов; "1" — всегда; "0" — никогда.
PERIOD_EXPAND = os.environ.get("PERIOD_EXPAND", "interim")
# ANALYZER=2: два правила про «год документа» (провалы v4_002, v4_030, v3_051). По умолчанию включено после A/B.
ANALYZER = os.environ.get("ANALYZER", "2")  # по умолчанию v2 (год документа); ANALYZER=1 — прежний промпт

SYSTEM = """You analyze questions about company financial filings (10-K, 10-Q, 8-K, earnings releases) \
to build a search filter. Companies in the index: {companies}.
Fiscal year ends: {fiscal}.

Return:
- company: exactly one name from the list above, or null if the question names none of them.
- fiscal_years: every FISCAL year the answer needs, using the company's fiscal year end above to convert calendar dates \
(e.g. "FY2021" -> [2021]; "between FY2022 and FY2023" -> [2022, 2023]; "FY2023Q1" -> [2023]; for Amcor \
"three months ended December 31, 2022" -> [2023]). Empty list if no period is stated.{doc_year_rules}
- period_type: "interim" if the question asks about a quarter, a number of weeks or months shorter than a fiscal year, \
or a balance at a date that is not a fiscal year end; "annual" for full fiscal years or fiscal year-end balances; \
"none" if no period is stated.
- doc_types: only if the question explicitly points to a document type ("8-K filing" -> ["8k"], "10-Q" -> ["10q"], \
"earnings release" -> ["earnings"]); otherwise empty list.
- search_query: a short keyword-rich search query for the needed facts: keep the company, the period and the \
financial terms (add common synonyms, e.g. capex = capital expenditure = purchases of property, plant and equipment); \
drop instructions about answer format, units, rounding or the analyst persona."""

SCHEMA = {
    "type": "object",
    "properties": {
        "company": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "fiscal_years": {"type": "array", "items": {"type": "integer"}},
        "period_type": {"type": "string", "enum": ["annual", "interim", "none"]},
        "doc_types": {"type": "array", "items": {"type": "string", "enum": ["10k", "10q", "8k", "earnings"]}},
        "search_query": {"type": "string"},
    },
    "required": ["company", "fiscal_years", "period_type", "doc_types", "search_query"],
    "additionalProperties": False,
}
DOC_YEAR_RULES = """
  Two more cases, because the needed fact may sit in a document of a DIFFERENT year than the year asked about:
  * The question names a document by its year ("in its 2018 10-K", "per the fiscal 2020 10-K"): include that \
document's fiscal year as well as the years of the figures asked, e.g. "In Amcor's fiscal 2021 10-K, what was the fiscal \
2020 restated figure..." -> [2020, 2021].
  * The question asks what the company EXPECTED, planned, projected or guided for year Y (a forward-looking statement): \
include Y-1 as well, because expectations for Y are published in the documents of the year before, e.g. \
"What capital spending did the company expect for 2020?" -> [2019, 2020]."""

DOC_TYPE_VALUES = {"10k": "10k", "10q": "10q", "8k": "8k", "earnings": "Earnings"}  # как в payload FinanceBench


def analyze(question: str, companies: list[str]) -> tuple[dict, dict]:
    # конец финансового года: вручную для FinanceBench, для загруженных компаний — из реестра s20 (распознан из 10-K)
    fye = {m["company"]: m["fiscal_year_end"] for m in s07_index.registry().values() if m.get("fiscal_year_end")}
    fiscal = "; ".join(f"{c}: {FISCAL_YEAR_END.get(c) or fye[c]}" for c in companies
                       if c in FISCAL_YEAR_END or c in fye) or "calendar year"
    return llm.call_json(
        [{"role": "system", "content": SYSTEM.format(companies=", ".join(companies), fiscal=fiscal,
                                                    doc_year_rules=DOC_YEAR_RULES if ANALYZER == "2" else "")},
         {"role": "user", "content": question}],
        SCHEMA, name="query_analysis")


def to_filter(a: dict) -> models.Filter | None:
    must = []
    if a["company"]:
        must.append(models.FieldCondition(key="company", match=models.MatchValue(value=a["company"])))
    if a["fiscal_years"]:
        years = set(a["fiscal_years"])
        if PERIOD_EXPAND == "1" or (PERIOD_EXPAND == "interim" and a.get("period_type") == "interim"):
            years.add(max(years) + 1)  # следующий год: там эти цифры как сравнение «год назад»
        must.append(models.FieldCondition(key="doc_period", match=models.MatchAny(any=sorted(years))))
    if a["doc_types"]:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=[DOC_TYPE_VALUES[t] for t in a["doc_types"]])))
    return models.Filter(must=must) if must else None


def search(client, vec, flt, limit=max(KS)):
    hits = client.query_points(s07_index.COLLECTION, query=vec.tolist(), limit=limit, query_filter=flt,
                               with_payload=["doc_name", "pages", "section"]).points
    if flt is not None and len(hits) < limit:  # фильтр слишком узкий (LLM ошиблась?) -> добираем без фильтра
        seen = {h.id for h in hits}
        extra = client.query_points(s07_index.COLLECTION, query=vec.tolist(), limit=limit,
                                    with_payload=["doc_name", "pages", "section"]).points
        hits += [h for h in extra if h.id not in seen][: limit - len(hits)]
    return hits


def score(q: dict, hits) -> dict:
    gold = {e["evidence_page_num"] for e in q["evidence"]}
    is_doc = [h.payload["doc_name"] == q["doc_name"] for h in hits]
    is_page = [d and bool(gold & set(h.payload["pages"])) for d, h in zip(is_doc, hits)]
    first = next((i + 1 for i, ok in enumerate(is_page) if ok), None)
    return {**{f"doc@{k}": any(is_doc[:k]) for k in KS}, **{f"page@{k}": any(is_page[:k]) for k in KS},
            "rr": 1 / first if first else 0.0,
            "top3": [f"{h.payload['doc_name']} стр.{[p + 1 for p in h.payload['pages']]}" for h in hits[:3]]}


def main() -> None:
    client = s07_index.get_client()
    indexed = set(s07_index.indexed_docs(client))
    questions = gold_questions(indexed)
    companies = sorted({s07_index.get_meta(d)["company"] for d in indexed})

    analyses, tokens = [], {"prompt": 0, "completion": 0, "calls": 0}
    for q in questions:
        a, usage = analyze(q["question"], companies)
        analyses.append(a)
        if not usage.get("cached"):
            tokens["calls"] += 1
            tokens["prompt"] += usage.get("prompt_tokens", 0)
            tokens["completion"] += usage.get("completion_tokens", 0)
    print(f"Разбор вопросов: новых вызовов LLM {tokens['calls']}, токенов in/out {tokens['prompt']}/{tokens['completion']}\n")

    q_vecs = s07_index.embed([q["question"] for q in questions])
    r_vecs = s07_index.embed([a["search_query"] for a in analyses])
    configs = {
        "baseline": [(v, None) for v in q_vecs],
        "rewrite": [(v, None) for v in r_vecs],
        "filter": [(v, to_filter(a)) for v, a in zip(q_vecs, analyses)],
        "filter+rewrite": [(v, to_filter(a)) for v, a in zip(r_vecs, analyses)],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'config':15}" + "".join(f"{'doc@' + str(k):>8}" for k in (1, 5)) +
          "".join(f"{'page@' + str(k):>9}" for k in KS) + f"{'MRR':>7}")
    per_config = {}
    for name, items in configs.items():
        rows = [score(q, search(client, v, f)) for q, (v, f) in zip(questions, items)]
        per_config[name] = rows
        n = len(rows)
        print(f"{name:15}" + "".join(f"{sum(r[f'doc@{k}'] for r in rows) / n:8.0%}" for k in (1, 5)) +
              "".join(f"{sum(r[f'page@{k}'] for r in rows) / n:9.0%}" for k in KS) +
              f"{sum(r['rr'] for r in rows) / n:7.2f}")

    print("\nРазбор вопросов (проверь глазами: верны ли компания и годы?)  |  page@5: base → filter+rewrite")
    with open(OUT / "query_analysis.jsonl", "w", encoding="utf-8") as f:
        for i, (q, a) in enumerate(zip(questions, analyses)):
            b, fr = per_config["baseline"][i], per_config["filter+rewrite"][i]
            f.write(json.dumps({"question": q["question"], "gold_doc": q["doc_name"], "analysis": a,
                                "baseline": b, "filter+rewrite": fr}, ensure_ascii=False) + "\n")
            mark = {(False, True): "▲", (True, False): "▼"}.get((b["page@5"], fr["page@5"]), " ")
            print(f"\n{mark} {q['question'][:90]}")
            print(f"   gold: {q['doc_name']} стр.{[e['evidence_page_num'] + 1 for e in q['evidence']]}")
            print(f"   LLM:  company={a['company']} years={a['fiscal_years']} types={a['doc_types']}")
            print(f"   query: {a['search_query'][:110]}")
            print(f"   page@5 {'✓' if b['page@5'] else '✗'} → {'✓' if fr['page@5'] else '✗'}   top3: {fr['top3']}")


if __name__ == "__main__":
    main()