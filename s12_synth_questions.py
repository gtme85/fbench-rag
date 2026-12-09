"""Этап 5а (v4): синтетические вопросы из документов (вопрос + эталон + источник).

v4 (после прогона v3): чанк не используется дважды (дубли); multi_page — только пары ОСНОВНЫХ отчётов
(прибыль+cash flow, баланс+прибыль) без отчётности части группы, с подсказкой метрики; unanswerable
«до корпуса» — минимум на 6 лет раньше (10-K содержит прошлые годы), «после» — только фактические итоги.

Что изменилось после ручной проверки v1 (out/synth/review_manual.jsonl):
  * выборка по ТИПУ ДОКУМЕНТА, а не по чанкам (в v1 32 из 33 вопросов были из 10-K);
  * промпт запрещает подсказки «где искать» (Note 13, five-year summary, reconciliation…)
    и вопросы с ложной предпосылкой;
  * unanswerable трёх видов: чужая компания / период вне корпуса (до и ПОСЛЕ) /
    та же компания и год, но показатель, которого в отчётах нет (помечается needs_verification);
  * новый тип multi_page: два чанка с РАЗНЫХ страниц одного отчёта (напр. прибыль + cash flow)
    и метрика, которую считают по обоим — как «metrics-generated» вопросы FinanceBench.

Типы: table, fact, comparison, multi_page, unanswerable.
Проверка №1 (автоматическая): каждая evidence-цитата дословно есть в своём чанке.

  python s12_synth_questions.py --n 40 --tag v2
Выход: out/synth/candidates_<tag>.jsonl
"""
import json
import random
import re
import sys
from pathlib import Path

from qdrant_client import models

import llm
import s07_index

OUT = Path("out/synth")
SEED = 11
MIX = {"table": 0.20, "fact": 0.25, "comparison": 0.15, "multi_page": 0.20, "unanswerable": 0.20}
DOC_TYPE_WEIGHTS = {"10k": 0.5, "Earnings": 0.2, "10q": 0.15, "8k": 0.15}
OTHER_COMPANIES = ["The Coca-Cola Company", "Nestlé", "Berry Global", "Sealed Air"]
# v4: multi_page строится из ОСНОВНЫХ отчётов, а не из любых таблиц с похожими словами
IS_RX = re.compile(r"statements? of (income|operations)|income statement", re.I)
CF_RX = re.compile(r"statements? of cash flows", re.I)
BS_RX = re.compile(r"balance sheets?|statements? of financial position", re.I)
NOT_CONSOLIDATED_RX = re.compile(r"guarantor|obligor|deed of cross|supplemental|parent company|consolidating", re.I)
PAIR_METRICS = {  # какие метрики естественно строятся из пары отчётов
    ("IS", "CF"): ["EBITDA", "EBITDA margin", "free cash flow margin", "capital expenditures as % of revenue"],
    ("BS", "IS"): ["return on assets", "inventory turnover"],
}
YEARS_RX = re.compile(r"\b(20[0-2]\d)\b")

RULES = """Write ONE question that:
- is self-contained: names the company and the fiscal period (and the document type if it matters), as a real analyst \
would ask it WITHOUT seeing the document;
- never names where the answer sits: no note numbers, table or schedule names, section titles or page references \
(not "Note 13", "five-year summary", "reconciliation table", "exhibit index", "according to the passage");
- does not presuppose anything false (do not ask "how much higher was X than Y" unless X really is higher);
- asks what an analyst would actually want to know (headline figures, drivers, changes, commitments, risks), not trivia;
- has one unambiguous answer supported by the passage(s).
Give a short reference answer and evidence quotes: EXACT verbatim substrings of the passage (max 200 characters each). \
If the material is unsuitable (boilerplate, signatures, too little content, no meaningful question), set skip=true."""

GEN_SYSTEM = """You write evaluation questions for a question-answering system over company SEC filings \
(10-K, 10-Q, 8-K, earnings releases). Users are financial analysts.
You get one passage (its header gives company, document type, fiscal period and section) and a question TYPE.
TYPE rules:
- fact: a specific fact stated in the text (a name, date, event, reason, policy, amount).
- table: one specific value from a table, with its units and period.
- comparison: two values from the passage (two years, segments or line items) and the computed difference, direction or \
percentage change; the answer gives both inputs and the result.
""" + RULES + "\nUse evidence_quote for the quote and leave evidence_quote_2 empty."

MULTI_SYSTEM = """You write evaluation questions for a question-answering system over company SEC filings. \
Users are financial analysts.
You get TWO passages from DIFFERENT pages of the SAME filing. Write a question whose answer needs one figure from \
passage A AND one figure from passage B, combined into ONE of these standard metrics:
EBITDA (operating profit + depreciation and amortization); EBITDA margin; gross margin; operating margin; \
free cash flow (operating cash flow - capital expenditures); free cash flow margin; capex as % of revenue; \
effective tax rate (tax provision / pre-tax income); net debt (total debt - cash); net debt / EBITDA; \
current ratio; quick ratio; debt-to-equity; interest coverage (operating profit / interest expense); \
return on assets; inventory turnover.
Period consistency is mandatory: flows (income, cash flow) must cover the SAME period; a ratio of a balance-sheet \
figure to a flow uses the full fiscal year flow, never a quarter or year-to-date figure. \
The answer shows both inputs, the formula and the result. If none of these metrics can be built consistently \
from the two passages, set skip=true.
""" + RULES + "\nevidence_quote is from passage A, evidence_quote_2 from passage B."

UNANSWERABLE_SYSTEM = """You write evaluation questions for a question-answering system over company SEC filings. \
Write ONE realistic, specific, self-contained analyst question in the style and topic of the passage, following the \
TARGET instruction below. Do not mention the passage. Set skip=false, evidence quotes empty and \
answer="Not in the documents"."""

SCHEMA = {
    "type": "object",
    "properties": {
        "skip": {"type": "boolean"},
        "skip_reason": {"type": "string"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence_quote": {"type": "string"},
        "evidence_quote_2": {"type": "string"},
    },
    "required": ["skip", "skip_reason", "question", "answer", "evidence_quote", "evidence_quote_2"],
    "additionalProperties": False,
}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("|", " ")).strip().lower()


def load_chunks(client) -> list[dict]:
    flt = models.Filter(must=[models.FieldCondition(key="is_exhibit", match=models.MatchValue(value=False))])
    out, offset = [], None
    while True:
        pts, offset = client.scroll(s07_index.COLLECTION, scroll_filter=flt, limit=1000, offset=offset,
                                    with_payload=True, with_vectors=False)
        out += [p.payload for p in pts]
        if offset is None:
            break
    # без титульных страниц и коротышек: из них выходят плохие вопросы
    return [c for c in out if len(c["text"]) >= 500 and min(c["pages"]) >= 1]


def pick_doc(by_doc: dict[str, list[dict]], rng: random.Random, types: list[str] | None = None) -> str:
    """Сначала тип документа (по весам), потом документ внутри типа — так малые 10-Q/8-K не тонут в 10-K."""
    available = {t: w for t, w in DOC_TYPE_WEIGHTS.items()
                 if (types is None or t in types) and any(cs[0]["doc_type"] == t for cs in by_doc.values())}
    t = rng.choices(list(available), weights=list(available.values()))[0]
    return rng.choice(sorted(d for d, cs in by_doc.items() if cs[0]["doc_type"] == t))


def pick_chunk(chunks: list[dict], kind: str, rng: random.Random, used: set[str]) -> dict | None:
    # v4: чанк не используется дважды — в v3 маленькие 8-K/10-Q давали дубли вопросов (тот же чанк + кеш LLM)
    chunks = [c for c in chunks if c["chunk_id"] not in used]
    if not chunks:
        return None  # документ исчерпан -> вызывающий берёт другой документ
    tables = [c for c in chunks if c["has_table"]]
    texts = [c for c in chunks if not c["has_table"]]
    if kind == "comparison":
        pool = [c for c in tables if len(set(YEARS_RX.findall(c["text"][:800]))) >= 2] or tables
    elif kind == "table":
        pool = tables
    else:
        pool = texts
    return rng.choice(pool or chunks)


def statement_kind(c: dict) -> str | None:
    # только заголовок раздела: в тексте примечаний и заключения аудитора тоже встречается «statements of income»
    head = " ".join(c["section"][-2:])
    if not c["has_table"] or NOT_CONSOLIDATED_RX.search(head):
        return None  # отчётность части группы (guarantor, Deed of Cross Guarantee) — ловушка, не берём
    for kind, rx in (("IS", IS_RX), ("CF", CF_RX), ("BS", BS_RX)):
        if rx.search(head):
            return kind
    return None


def pick_pair(chunks: list[dict], rng: random.Random, used: set) -> tuple[dict, dict, str] | None:
    """Пара основных отчётов одного документа на разных страницах + метрика, которая из неё строится.
    Одна пара может дать несколько вопросов, но с РАЗНЫМИ метриками: used хранит (chunk_a, chunk_b, metric)."""
    by_kind: dict[str, list[dict]] = {}
    for c in chunks:
        k = statement_kind(c)
        if k:
            by_kind.setdefault(k, []).append(c)
    for k, cs in by_kind.items():  # есть основной «Consolidated …» отчёт -> детализации из примечаний не берём
        main = [c for c in cs if "consolidated" in " ".join(c["section"][-2:]).lower()]
        by_kind[k] = main or cs
    options = [pk for pk in PAIR_METRICS if by_kind.get(pk[0]) and by_kind.get(pk[1])]
    rng.shuffle(options)
    for ka, kb in options:
        for _ in range(10):
            a, b = rng.choice(by_kind[ka]), rng.choice(by_kind[kb])
            if set(a["pages"]) & set(b["pages"]) and len(set(a["pages"]) | set(b["pages"])) == 1:
                continue  # нужен вопрос с двух РАЗНЫХ страниц
            free = [m for m in PAIR_METRICS[(ka, kb)] if (a["chunk_id"], b["chunk_id"], m) not in used]
            if free:
                return a, b, rng.choice(free)
    return None


def unanswerable_target(ch: dict, years: dict[str, set[int]], rng: random.Random) -> tuple[str, str]:
    mode = rng.choice(["other_company", "out_of_range", "unreported"])
    if mode == "other_company":
        return mode, f"Ask about {rng.choice(OTHER_COMPANIES)}, fiscal year {ch['doc_period']}."
    if mode == "out_of_range":
        ys = years[ch["company"]]
        # v4: 10-K содержит 3-5 прошлых лет (в v3 «FY2017» нашёлся в 10-K за 2019) -> до корпуса минимум 6 лет;
        # после корпуса — только фактические итоги: прогноз на следующий год в пресс-релизах ЕСТЬ
        if rng.random() < 0.5:
            year = min(ys) - rng.randint(6, 10)
            return mode, f"Ask about {ch['company']}, fiscal year {year} (keep the same kind of metric as the passage)."
        return mode, (f"Ask about {ch['company']}'s REPORTED ACTUAL results for fiscal year {max(ys) + 1} "
                      f"(not guidance or outlook), same kind of metric as the passage.")
    return mode, (f"Ask about {ch['company']}, fiscal year {ch['doc_period']}, but about a detail on the same topic that "
                  f"SEC filings normally do NOT disclose (e.g. a single-country market share, a specific customer's "
                  f"contract terms, a figure broken down more finely than reported). It must NOT be answerable from the passage.")


def main() -> None:
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "v2"
    rng = random.Random(SEED)
    client = s07_index.get_client()
    chunks = load_chunks(client)
    by_doc: dict[str, list[dict]] = {}
    years: dict[str, set[int]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_name"], []).append(c)
        years.setdefault(c["company"], set()).add(c["doc_period"])

    counts = {k: int(n * share) for k, share in MIX.items()}
    for k in sorted(MIX, key=lambda k: -(n * MIX[k] % 1))[: n - sum(counts.values())]:
        counts[k] += 1  # метод наибольших остатков: в сумме ровно n
    plan = [k for k, c in counts.items() for _ in range(c)]
    print(f"Чанков: {len(chunks)} в {len(by_doc)} документах; генерирую {len(plan)}: "
          + ", ".join(f"{k}={c}" for k, c in counts.items()) + "\n")

    OUT.mkdir(parents=True, exist_ok=True)
    pair_docs = [d for d, cs in by_doc.items() if pick_pair(cs, random.Random(0), set())]
    print(f"Документов с парами основных отчётов для multi_page: {len(pair_docs)}")
    rows, cost, used, used_pairs = [], 0.0, set(), set()
    for i, kind in enumerate(plan):
        extra = {}
        if kind == "multi_page":
            pair = None
            for _ in range(10):
                pair = pick_pair(by_doc[rng.choice(pair_docs)], rng, used_pairs) if pair_docs else None
                if pair:
                    break
            if not pair:
                print(f"[{i + 1:>3}/{len(plan)}] multi_page   нет свободной пары отчётов — пропуск")
                continue
            a, b, metric = pair
            used_pairs.add((a["chunk_id"], b["chunk_id"], metric))
            extra = {"target_metric": metric}
            messages = [{"role": "system", "content": MULTI_SYSTEM},
                        {"role": "user", "content": f"Suggested metric: {metric}\n\nPassage A:\n{a['text'][:4000]}"
                                                    f"\n\nPassage B:\n{b['text'][:4000]}"}]
            srcs = [a, b]
        else:
            ch = None
            for _ in range(20):  # документ исчерпан (маленький 8-K) -> другой документ
                ch = pick_chunk(by_doc[pick_doc(by_doc, rng)], kind, rng, used)
                if ch:
                    break
            if not ch:
                print(f"[{i + 1:>3}/{len(plan)}] {kind:12} нет свободных чанков — пропуск")
                continue
            srcs = [ch]
            if kind == "unanswerable":
                mode, target = unanswerable_target(ch, years, rng)
                extra = {"unanswerable_mode": mode, "needs_verification": mode == "unreported"}
                messages = [{"role": "system", "content": UNANSWERABLE_SYSTEM},
                            {"role": "user", "content": f"TARGET: {target}\n\nPassage:\n{ch['text'][:3000]}"}]
            else:
                messages = [{"role": "system", "content": GEN_SYSTEM},
                            {"role": "user", "content": f"TYPE: {kind}\n\nPassage:\n{ch['text'][:6000]}"}]

        if kind != "multi_page":
            used.update(s["chunk_id"] for s in srcs)
        out, usage = llm.call_json(messages, SCHEMA, name="synth_question", model=llm.SONNET, max_tokens=4000)
        if not usage.get("cached"):
            cost += (usage.get("prompt_tokens", 0) * 2 + usage.get("completion_tokens", 0) * 10) / 1e6
        if kind == "unanswerable":
            quote_ok = True
        else:
            quote_ok = bool(out["evidence_quote"]) and norm(out["evidence_quote"]) in norm(srcs[0]["text"])
            if kind == "multi_page":
                quote_ok = quote_ok and bool(out["evidence_quote_2"]) and norm(out["evidence_quote_2"]) in norm(srcs[1]["text"])
        rows.append({"id": f"{tag}_{i:03d}", "type": kind, **out, "quote_ok": quote_ok, **extra,
                     "source_chunks": [s["chunk_id"] for s in srcs], "source_texts": [s["text"] for s in srcs],
                     "doc_name": srcs[0]["doc_name"], "doc_type": srcs[0]["doc_type"],
                     "pages": sorted({p for s in srcs for p in s["pages"]}),
                     "company": srcs[0]["company"], "doc_period": srcs[0]["doc_period"],
                     "section": " | ".join(" › ".join(s["section"][-2:]) for s in srcs)})
        flag = "skip" if out["skip"] else ("ok" if quote_ok else "QUOTE?")
        print(f"[{i + 1:>3}/{len(plan)}] {kind:12} {srcs[0]['doc_type']:8} {flag:6} {out['question'][:80]}")

    path = OUT / f"candidates_{tag}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    kept = [r for r in rows if not r["skip"]]
    print(f"\nСгенерировано {len(rows)}, пропущено генератором {len(rows) - len(kept)}, "
          f"цитата не найдена: {sum(not r['quote_ok'] for r in kept)}; стоимость ${cost:.3f} -> {path}")
    by_type = {}
    for r in kept:
        by_type.setdefault(r["doc_type"], 0)
        by_type[r["doc_type"]] += 1
    print("По типам документов:", by_type)
    for kind in MIX:
        r = next((r for r in kept if r["type"] == kind), None)
        if r:
            print(f"\n[{kind}] {r['question']}\n   эталон: {r['answer'][:200]}\n   источник: {r['doc_name']} стр.{[p + 1 for p in r['pages']]}")


if __name__ == "__main__":
    main()