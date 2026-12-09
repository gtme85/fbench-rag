"""Этап 5д: тест-сет v5 — ТРУДНЫЕ вопросы. v4 насыщен (133/133) и остаётся регрессионным набором.

Что проверяет v5 (по слабостям, найденным на v4 и FinanceBench):
  derived_single — метрика по ОДНОЙ таблице основного отчёта (current/quick ratio, debt-to-equity, маржи,
                   effective tax rate, interest coverage); часто «улучшилось или ухудшилось за год»
  derived_pair   — метрика по ДВУМ отчётам, но НЕ из примеров декомпозитора (EBITDA/ROA/FCF margin там есть):
                   ROE, asset turnover, DSO, dividend payout, cash conversion -> не подогнана ли декомпозиция
  period         — пресс-релизы и 10-Q, где в документе есть И квартал, И более длинный период:
                   вопрос про один из них; ловушка — взять цифру другого периода
  document       — вопрос про 8-K целиком («что раскрыла компания в 8-K от …»), как провал FinanceBench
  unanswerable   — меньшая доля (на v4 было 24/24), чтобы не терять проверку отказов
Дедупликация: одна (компания, финансовый год, метрика) — один вопрос (в v4 EBITDA Amcor заняла 8 из 28).

  python s17_synth_v5.py --n 100 --tag v5
Выход: out/synth/candidates_<tag>.jsonl (формат как у s12 -> дальше s13 apply и s14 без изменений)
"""
import json
import random
import re
import sys
from pathlib import Path

from qdrant_client import models

import llm
import s07_index
import s12_synth_questions as v4
from s12_synth_questions import RULES, SCHEMA, UNANSWERABLE_SYSTEM, norm, statement_kind, unanswerable_target

OUT = Path("out/synth")
SEED = 23
MIX = {"derived_single": 0.27, "derived_pair": 0.27, "period": 0.26, "document": 0.08, "unanswerable": 0.12}

SINGLE_METRICS = {
    "BS": ["current ratio", "quick ratio", "debt-to-equity", "working capital"],
    "IS": ["gross margin", "operating margin", "effective tax rate", "interest coverage"],
    "CF": ["capital expenditures as % of operating cash flow", "shareholder returns (dividends + buybacks) as % of operating cash flow"],
}
PAIR_METRICS_V5 = {
    ("BS", "IS"): ["return on equity", "asset turnover", "days sales outstanding"],
    ("IS", "CF"): ["dividend payout ratio", "cash conversion (operating cash flow / net income)"],
}
DEFINITIONS = """Standard definitions (state the one you use in the question, briefly):
current ratio = total current assets / total current liabilities; quick ratio = (cash and equivalents + short-term \
investments + trade receivables) / total current liabilities; debt-to-equity = total debt (short-term + long-term) / \
total equity; working capital = current assets - current liabilities; gross margin = gross profit / revenue; \
operating margin = operating income / revenue; effective tax rate = income tax expense / pre-tax income; \
interest coverage = operating income / interest expense; return on equity = net income / year-end total equity; \
asset turnover = revenue / year-end total assets; days sales outstanding = trade receivables / revenue x 365; \
dividend payout ratio = dividends paid / net income; cash conversion = operating cash flow / net income."""

DERIVED_SYSTEM = """You write evaluation questions for a question-answering system over company SEC filings. \
Users are financial analysts. The answer must be COMPUTED from figures in the passage(s) — it is not stated anywhere.
Use the suggested metric. If the passage(s) show two fiscal years, prefer a question about the change \
("did X improve or decline from FY A to FY B?") and compute the metric for BOTH years with the same formula.
Period consistency is mandatory: flows cover the same period; a balance-sheet figure is combined with a FULL fiscal \
year flow, never a quarter. Use only consolidated figures. The answer shows the inputs, the formula and the result(s). \
If the metric cannot be computed consistently, set skip=true.
""" + DEFINITIONS + "\n" + RULES

PERIOD_SYSTEM = """You write evaluation questions for a question-answering system over company SEC filings. \
Users are financial analysts. The passage reports the same line items for a SHORT period (a quarter, 12 weeks, \
three months) AND a LONGER period (year-to-date, six/nine months, 24/36 weeks, full year).
Write a question about ONE specific figure for ONE of these periods, named precisely (e.g. "in the fourth quarter \
of 2022", "for the 24 weeks ended June 17, 2023"). Choose a figure whose values differ between the two periods, so \
that answering with the other period's value is clearly wrong. The answer gives the figure with units and period.
""" + RULES + "\nUse evidence_quote for the quote and leave evidence_quote_2 empty."

DOCUMENT_SYSTEM = """You write evaluation questions for a question-answering system over company SEC filings. \
Users are financial analysts. You get the main text of ONE 8-K current report (and the start of its exhibits).
Write ONE question about the filing AS A WHOLE: what the company disclosed or agreed to in it (the event, transaction \
or agreement, with its key terms). Name the company and the filing date as an analyst would ("Amcor's 8-K filed on \
July 1, 2022"). The answer summarizes the subject in 1-3 sentences with the key specifics (parties, amounts, dates).
""" + RULES + "\nUse evidence_quote for the quote and leave evidence_quote_2 empty."

QUARTER_RX = re.compile(r"three months|quarter|\b1[2-6] weeks|twelve weeks|sixteen weeks", re.I)
LONGER_RX = re.compile(r"six months|nine months|twelve months|year ended|years ended|\b(24|36|52|53) weeks|"
                       r"full[- ]year|year[- ]to[- ]date", re.I)
DATE_RX = re.compile(r"dated-(\d{4}-\d{2}-\d{2})")


def load_all(client) -> list[dict]:
    out, offset = [], None
    while True:
        pts, offset = client.scroll(s07_index.COLLECTION, limit=2000, offset=offset, with_payload=True, with_vectors=False)
        out += [p.payload for p in pts]
        if offset is None:
            return out


def period_pool(chunks: list[dict]) -> list[dict]:
    """Таблицы пресс-релизов и 10-Q, где в шапке/пути есть и короткий, и длинный период."""
    pool = []
    for c in chunks:
        if c["doc_type"] not in ("Earnings", "10q") or not c["has_table"] or c["is_exhibit"] or len(c["text"]) < 500:
            continue
        head = " ".join(c["section"]) + " " + c["text"][:1500]
        if QUARTER_RX.search(head) and LONGER_RX.search(head):
            pool.append(c)
    return pool


def document_sources(chunks: list[dict]) -> dict[str, list[dict]]:
    """8-K -> основной текст + начало приложений (по порядку чанков), не длиннее ~7000 символов."""
    docs: dict[str, list[dict]] = {}
    for c in sorted(chunks, key=lambda c: c["chunk_id"]):
        if c["doc_type"] == "8k":
            docs.setdefault(c["doc_name"], []).append(c)
    out = {}
    for d, cs in docs.items():
        body = [c for c in cs if not c["is_exhibit"]]
        exhibits = [c for c in cs if c["is_exhibit"]][:3]
        picked, size = [], 0
        for c in body + exhibits:
            if size + len(c["text"]) > 7000:
                break
            picked.append(c)
            size += len(c["text"])
        if picked:
            out[d] = picked
    return out


def main() -> None:
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 100
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "v5"
    rng = random.Random(SEED)
    client = s07_index.get_client()
    everything = load_all(client)
    chunks = [c for c in everything if not c["is_exhibit"] and len(c["text"]) >= 500 and min(c["pages"]) >= 1]
    by_doc: dict[str, list[dict]] = {}
    years: dict[str, set[int]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_name"], []).append(c)
        years.setdefault(c["company"], set()).add(c["doc_period"])

    statements = [c for c in chunks if statement_kind(c)
                  and "consolidated" in " ".join(c["section"][-2:]).lower()]
    v4.PAIR_METRICS = PAIR_METRICS_V5  # pick_pair из s12 берёт метрики отсюда
    pair_docs = [d for d, cs in by_doc.items() if v4.pick_pair(cs, random.Random(0), set())]
    periods = period_pool(chunks)
    documents = document_sources(everything)

    counts = {k: int(n * share) for k, share in MIX.items()}
    for k in sorted(MIX, key=lambda k: -(n * MIX[k] % 1))[: n - sum(counts.values())]:
        counts[k] += 1
    counts["document"] = min(counts["document"], len(documents))  # 8-K в корпусе мало: по одному вопросу на файл
    plan = [k for k, c in counts.items() for _ in range(c)]
    rng.shuffle(plan)
    print(f"Генерирую {len(plan)}: " + ", ".join(f"{k}={c}" for k, c in counts.items()))
    print(f"Источники: таблиц основных отчётов {len(statements)}, документов с парами {len(pair_docs)}, "
          f"таблиц «квартал + длинный период» {len(periods)}, 8-K {len(documents)}\n")

    rows, cost, used, used_keys, used_docs = [], 0.0, set(), set(), set()
    for i, kind in enumerate(plan):
        extra, srcs, messages = {}, None, None
        if kind == "derived_single":
            for _ in range(30):
                c = rng.choice(statements)
                metric = rng.choice(SINGLE_METRICS[statement_kind(c)])
                key = (c["company"], c["doc_period"], metric)
                if key not in used_keys and c["chunk_id"] not in used:
                    srcs, extra = [c], {"target_metric": metric}
                    used_keys.add(key)
                    break
            if srcs:
                messages = [{"role": "system", "content": DERIVED_SYSTEM},
                            {"role": "user", "content": f"Suggested metric: {extra['target_metric']}\n\nPassage A:\n{srcs[0]['text'][:6000]}"}]
        elif kind == "derived_pair":
            for _ in range(30):
                pair = v4.pick_pair(by_doc[rng.choice(pair_docs)], rng, set()) if pair_docs else None
                if pair:
                    a, b, metric = pair
                    key = (a["company"], a["doc_period"], metric)
                    if key not in used_keys:
                        srcs, extra = [a, b], {"target_metric": metric}
                        used_keys.add(key)
                        break
            if srcs:
                messages = [{"role": "system", "content": DERIVED_SYSTEM + "\nevidence_quote is from passage A, evidence_quote_2 from passage B."},
                            {"role": "user", "content": f"Suggested metric: {extra['target_metric']}\n\nPassage A:\n{srcs[0]['text'][:4000]}"
                                                        f"\n\nPassage B:\n{srcs[1]['text'][:4000]}"}]
        elif kind == "period":
            free = [c for c in periods if c["chunk_id"] not in used]
            if free:
                srcs = [rng.choice(free)]
                messages = [{"role": "system", "content": PERIOD_SYSTEM},
                            {"role": "user", "content": f"Passage:\n{srcs[0]['text'][:6000]}"}]
        elif kind == "document":
            free = [d for d in documents if d not in used_docs]
            if free:
                d = rng.choice(sorted(free))
                used_docs.add(d)
                srcs = documents[d]
                m = DATE_RX.search(d)
                extra = {"filing_date": m.group(1) if m else ""}
                text = "\n\n".join(c["text"] for c in srcs)
                messages = [{"role": "system", "content": DOCUMENT_SYSTEM},
                            {"role": "user", "content": f"Filing date: {extra['filing_date']}\n\n{text}"}]
        else:  # unanswerable — как в v4
            for _ in range(20):
                c = v4.pick_chunk(by_doc[v4.pick_doc(by_doc, rng)], kind, rng, used)
                if c:
                    srcs = [c]
                    break
            if srcs:
                mode, target = unanswerable_target(srcs[0], years, rng)
                extra = {"unanswerable_mode": mode, "needs_verification": mode == "unreported"}
                messages = [{"role": "system", "content": UNANSWERABLE_SYSTEM},
                            {"role": "user", "content": f"TARGET: {target}\n\nPassage:\n{srcs[0]['text'][:3000]}"}]
        if not srcs:
            print(f"[{i + 1:>3}/{len(plan)}] {kind:14} нет свободного источника — пропуск")
            continue

        used.update(s["chunk_id"] for s in srcs)
        out, usage = llm.call_json(messages, SCHEMA, name="synth_question_v5", model=llm.SONNET, max_tokens=4000)
        if not usage.get("cached"):
            cost += (usage.get("prompt_tokens", 0) * 2 + usage.get("completion_tokens", 0) * 10) / 1e6
        if kind == "unanswerable":
            quote_ok = True
        elif kind == "document":
            quote_ok = bool(out["evidence_quote"]) and norm(out["evidence_quote"]) in norm(" ".join(s["text"] for s in srcs))
        else:
            quote_ok = bool(out["evidence_quote"]) and norm(out["evidence_quote"]) in norm(srcs[0]["text"])
            if kind == "derived_pair":
                quote_ok = quote_ok and bool(out["evidence_quote_2"]) and norm(out["evidence_quote_2"]) in norm(srcs[1]["text"])
        rows.append({"id": f"{tag}_{i:03d}", "type": kind, **out, "quote_ok": quote_ok, **extra,
                     "source_chunks": [s["chunk_id"] for s in srcs], "source_texts": [s["text"] for s in srcs],
                     "doc_name": srcs[0]["doc_name"], "doc_type": srcs[0]["doc_type"],
                     "pages": sorted({p for s in srcs for p in s["pages"]}),
                     "company": srcs[0]["company"], "doc_period": srcs[0]["doc_period"],
                     "section": " | ".join(" › ".join(s["section"][-2:]) for s in srcs)})
        flag = "skip" if out["skip"] else ("ok" if quote_ok else "QUOTE?")
        print(f"[{i + 1:>3}/{len(plan)}] {kind:14} {srcs[0]['doc_type']:8} {flag:6} {out['question'][:80]}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"candidates_{tag}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    kept = [r for r in rows if not r["skip"]]
    print(f"\nСгенерировано {len(rows)}, пропущено генератором {len(rows) - len(kept)}, "
          f"цитата не найдена: {sum(not r['quote_ok'] for r in kept)}; стоимость ${cost:.2f} -> {path}")
    for kind in MIX:
        ks = [r for r in kept if r["type"] == kind]
        print(f"  {kind:14} {len(ks)}")
        if ks:
            r = ks[0]
            print(f"     пример: {r['question'][:150]}\n     эталон: {r['answer'][:150]}\n"
                  f"     источник: {r['doc_name']} стр.{[p + 1 for p in r['pages']]}")


if __name__ == "__main__":
    main()