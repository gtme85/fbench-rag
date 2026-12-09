"""Этап 5г: декомпозиция вопроса на под-запросы (для вопросов из нескольких цифр).

Проблема (v4): multi_page 61%, all_pages@5 = 25%. Вопрос «EBITDA = operating income + D&A»
превращается в ОДИН поисковый запрос; эмбеддинг тянет MD&A / пресс-релиз с adjusted EBITDA,
а строка D&A из cash flow statement в top-5 не попадает.

Решение: Haiku раскладывает вопрос на 1–3 под-вопроса — по одному на каждую цифру, которая
лежит в ДРУГОЙ таблице/разделе. Каждый под-вопрос: свой поиск (тот же фильтр) + свой реранк.
Итоговые top-5 собираем по очереди (round-robin): лучший чанк под-вопроса 1, лучший 2, ...
так в контекст гарантированно попадает лучший кандидат для КАЖДОЙ цифры.

Если под-вопрос один — путь ровно прежний (тот же вопрос в реранкере -> кеш LLM срабатывает),
поэтому на простых вопросах регрессии быть не может, платим только за вызов декомпозиции.

По умолчанию включено (после A/B на v4 и FinanceBench); DECOMPOSE=0 — прежний путь.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import llm
import s07_index
from s09_query_filters import to_filter
from s10_rerank import candidates, rerank
from s19_doc_context import expand

DECOMPOSE = os.environ.get("DECOMPOSE", "1") == "1"
# DECOMPOSE_PERIODS=1: ряд по периодам из РАЗНЫХ отчётов («по кварталам за 2026») -> под-вопрос на каждый период.
# Провал из живого теста (Tesla): один запрос приносил отчёт одного квартала, остальные бот вычислял или не находил.
DECOMPOSE_PERIODS = os.environ.get("DECOMPOSE_PERIODS", "0") == "1"  # по умолчанию ВКЛ (v4: multi_page 61% -> 100%); DECOMPOSE=0 — выкл
MAX_SUBS = 4  # до 4: «по кварталам» = до четырёх периодов

SYSTEM = """You plan retrieval for questions about company filings (10-K, 10-Q, 8-K, earnings releases).
Decide which separate pieces of data are needed to answer the question.

Return ONE sub-question when all needed data is normally found in one place (one table, one section, \
one paragraph) — this is the case for most questions, including a single line item for two years \
(both years are columns of the same table).
Return 2-3 sub-questions ONLY when the answer combines figures that live in DIFFERENT statements or sections, \
e.g. EBITDA = operating income (income statement) + depreciation and amortization (cash flow statement); \
ROA = net income (income statement) / total assets (balance sheet); \
free cash flow margin = operating cash flow and capital spending (cash flow statement) / net revenue (income statement).
Group figures from the same statement into one sub-question.
A balance at a date (balance sheet: inventories, receivables, total assets, equity, debt, current liabilities) and \
a flow over a period (income statement or cash flow: revenue, cost of sales, operating income, net income, \
operating cash flow) are always in different statements: if the answer needs one of each, return separate \
sub-questions, whatever the metric is called.{period_rule}

Each sub-question must be self-contained: company, fiscal period, the exact line item(s), and the statement \
where they are usually reported. search_query: keyword-rich version for vector search \
(company, fiscal year, statement name, line item names), no answer-format instructions."""

PERIOD_RULE = """
Exception — a series over several periods that are NOT in one table: if the question asks for a figure for several \
quarters (e.g. "by quarter in 2026", "each quarter this year") or several interim periods, each period is reported in a \
different quarterly filing. Return one sub-question per period (up to 4), each naming its period explicitly \
("Tesla income from operations for the three months ended March 31, 2026")."""

SCHEMA = {
    "type": "object",
    "properties": {"subs": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"}, "search_query": {"type": "string"}},
        "required": ["question", "search_query"], "additionalProperties": False}}},
    "required": ["subs"], "additionalProperties": False,
}


def decompose(question: str) -> tuple[list[dict], dict]:
    t0 = time.perf_counter()
    out, usage = llm.call_json([{"role": "system", "content": SYSTEM.format(period_rule=PERIOD_RULE if DECOMPOSE_PERIODS else "")},
                                {"role": "user", "content": question}], SCHEMA, name="decompose")
    usage["seconds"] = 0.0 if usage.get("cached") else time.perf_counter() - t0
    return out["subs"][:MAX_SUBS], usage


def _key(h) -> tuple:
    return h.payload["doc_name"], tuple(h.payload["pages"]), h.payload["text"][:200]


def _merge(ranked_lists: list[list], top_n: int) -> list:
    """Round-robin: i-й лучший каждого под-вопроса, без повторов чанков."""
    out, seen = [], set()
    for i in range(max(len(r) for r in ranked_lists)):
        for r in ranked_lists:
            if i < len(r) and _key(r[i]) not in seen:
                seen.add(_key(r[i]))
                out.append(r[i])
                if len(out) == top_n:
                    return out
    return out


def _sum_usage(us: list[dict]) -> dict:
    real = [u for u in us if not u.get("cached")]
    return {"prompt_tokens": sum(u.get("prompt_tokens", 0) for u in real),
            "completion_tokens": sum(u.get("completion_tokens", 0) for u in real),
            "cached": not real,
            "seconds": max((u["seconds"] for u in real), default=0.0)}  # под-вопросы идут параллельно


def retrieve(client, question: str, a: dict, top_n: int) -> tuple[list, dict | None, dict, list[str]]:
    """-> (top, usage_decompose|None, usage_rerank, sub_questions)."""
    flt = to_filter(a)
    subs, u_dec = (decompose(question) if DECOMPOSE else ([], None))
    if len(subs) <= 1:  # прежний путь, байт-в-байт
        hits = candidates(client, s07_index.embed([a["search_query"]])[0], flt, a["search_query"])
        ranked, u_rr = rerank(question, hits)
        return expand(client, ranked[:top_n]), u_dec, u_rr, []

    vecs = s07_index.embed([s["search_query"] for s in subs])

    def one(i):
        hits = candidates(client, vecs[i], flt, subs[i]["search_query"])
        # реранк против под-вопроса: «3» = в отрывке есть именно ЭТА цифра
        return rerank(f"{subs[i]['question']}\n(Part of the larger question: {question})", hits)

    with ThreadPoolExecutor(len(subs)) as ex:
        results = list(ex.map(one, range(len(subs))))
    top = expand(client, _merge([r for r, _ in results], top_n))
    return top, u_dec, _sum_usage([u for _, u in results]), [s["question"] for s in subs]