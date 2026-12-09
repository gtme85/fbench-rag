"""Этап 5б: автоматический фильтр синтетических вопросов + проверка unanswerable через наш же поиск.

Критик (LLM) применяет ТЕ ЖЕ критерии, что ручная проверка: keep / rephrase / drop.
Прежде чем ему доверять — калибровка на ручной разметке v1 (out/synth/review_manual.jsonl).

  python s13_filter.py calibrate [--model sonnet]   # критик на v1 vs мои метки: матрица и расхождения
  python s13_filter.py apply --tag v2 [--model sonnet]
      -> критик + для unanswerable поиск по индексу: если реранкер нашёл passage с оценкой 3,
         «неотвечаемый» вопрос на самом деле отвечаем -> drop
      -> out/synth/testset_<tag>.jsonl (keep + переписанные rephrase)
"""
import json
import sys
from collections import Counter
from pathlib import Path

from qdrant_client import models

import llm
import s07_index

SYNTH = Path("out/synth")

CRITIC_SYSTEM = """You review evaluation questions generated from company SEC filings for a question-answering system \
used by financial analysts. You see the question, its reference answer and the source passage(s).

Label:
- "drop" if ANY of: false premise (the question presupposes something the passage contradicts); not something an \
analyst would ask (trivia such as comparing dates of exhibit documents, formatting details); the reference answer is not \
supported by the passage or its arithmetic is wrong; ambiguous with no single answer; a computed metric that is not \
financially meaningful — a non-standard ratio, or mismatched periods (a balance-sheet figure divided by a QUARTERLY or \
year-to-date flow, flows from different periods combined). Check every input number of a calculation against the passages.
  Also "drop" when: the period is ambiguous (e.g. "in its 2023 earnings" or "raised its guidance" when several quarters or \
releases could be meant and the answers differ); the reference uses a different metric than the question names (e.g. the \
question asks for shares OUTSTANDING but the value is shares ISSUED; asks for organic VOLUME but the value is organic \
REVENUE growth). For table questions read the column headers carefully: multi-level headers are flattened, so confirm the \
value sits in the column for the metric and period the question asks about.
- "rephrase" if the question is fine but names WHERE the answer sits (note numbers, table/schedule names such as \
"five-year summary", "reconciliation", "maturity table", section titles, "according to the passage") — or is missing the \
company or fiscal period. Provide rewritten_question: same meaning, company + period kept, location hint removed.
- "keep" otherwise. Mentioning the company, fiscal year and document type (e.g. "in its 2021 10-K") is fine.
For type "unanswerable" the passage is only a style reference: judge just realism and self-containedness.
Leave rewritten_question empty unless the label is "rephrase"."""

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "problems": {"type": "array", "items": {"type": "string", "enum": [
            "false_premise", "not_analyst_question", "answer_not_supported", "wrong_arithmetic", "meaningless_metric",
            "ambiguous", "location_hint", "missing_company_or_period"]}},
        "reason": {"type": "string"},
        "label": {"type": "string", "enum": ["keep", "rephrase", "drop"]},
        "rewritten_question": {"type": "string"},
    },
    "required": ["problems", "reason", "label", "rewritten_question"],
    "additionalProperties": False,
}


def model_arg() -> str:
    return llm.SONNET if "--model" in sys.argv and sys.argv[sys.argv.index("--model") + 1] == "sonnet" else llm.HAIKU


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def source_texts(client, row: dict) -> list[str]:
    if row.get("source_texts"):
        return row["source_texts"]
    ids = row.get("source_chunks") or [row["source_chunk"]]  # v1 хранил один id и без текста
    out = []
    for cid in ids:
        pts, _ = client.scroll(s07_index.COLLECTION, limit=1, with_payload=["text"], scroll_filter=models.Filter(
            must=[models.FieldCondition(key="chunk_id", match=models.MatchValue(value=cid))]))
        out.append(pts[0].payload["text"] if pts else "")
    return out


def critique(row: dict, texts: list[str], model: str) -> dict:
    # A, B, C, ...: у вопросов типа document (v5) источников больше двух — части одного 8-K
    passages = "\n\n".join(f"Passage {chr(65 + i)}:\n{t[:5000]}" for i, t in enumerate(texts))
    out, _ = llm.call_json(
        [{"role": "system", "content": CRITIC_SYSTEM},
         {"role": "user", "content": f"Type: {row['type']}\nQuestion: {row['question']}\n"
                                     f"Reference answer: {row['answer']}\n\n{passages}"}],
        CRITIC_SCHEMA, name="critic", model=model, max_tokens=3000)
    return out


def calibrate() -> None:
    model = model_arg()
    client = s07_index.get_client()
    # калибровочные наборы: v1 (candidates.jsonl + review_manual.jsonl) и v2 (candidates_v2 + review_v2)
    sets = [("candidates.jsonl", "review_manual.jsonl"), ("candidates_v2.jsonl", "review_v2.jsonl"),
            ("candidates_v3.jsonl", "review_v3.jsonl")]
    manual, rows = {}, []
    for cand, rev in sets:
        if (SYNTH / rev).exists():
            m = {r["id"]: r for r in load(SYNTH / rev)}
            manual.update(m)
            rows += [r for r in load(SYNTH / cand) if r["id"] in m]
    matrix, disagreements = Counter(), []
    for r in rows:
        c = critique(r, source_texts(client, r), model)
        m = manual[r["id"]]["label"]
        matrix[(m, c["label"])] += 1
        if m != c["label"]:
            disagreements.append((r, m, c))
    labels = ["keep", "rephrase", "drop"]
    print(f"Критик: {model}; вопросов: {len(rows)}\n")
    print("вручную \\ критик " + "".join(f"{x:>10}" for x in labels))
    for m in labels:
        print(f"{m:16} " + "".join(f"{matrix[(m, c)]:>10}" for c in labels))
    agree = sum(matrix[(x, x)] for x in labels)
    print(f"\nСовпадение: {agree}/{len(rows)} = {agree / len(rows):.0%}")
    print(f"Опасные ошибки (мой drop -> критик keep): {matrix[('drop', 'keep')]}")
    per_type: dict[str, list[bool]] = {}
    dis_ids = {r["id"] for r, _, _ in disagreements}
    for r in rows:
        per_type.setdefault(r["type"], []).append(r["id"] not in dis_ids)
    print("По типам: " + ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(per_type.items())))
    for r, m, c in disagreements:
        print(f"\n{r['id']} [{r['type']}] вручную={m} критик={c['label']} {c['problems']}")
        print(f"   Q: {r['question'][:140]}")
        print(f"   критик: {c['reason'][:220]}")
        if c["rewritten_question"]:
            print(f"   → {c['rewritten_question'][:140]}")


def verify_unanswerable(client, row: dict) -> tuple[bool, str]:
    """Прогоняем вопрос через наш поиск; если реранкер дал хоть одному passage оценку 3 — ответ в корпусе есть."""
    from s09_query_filters import analyze, to_filter
    from s10_rerank import candidates, rerank
    companies = sorted({c for c in (s07_index.get_meta(d)["company"] for d in s07_index.indexed_docs(client))})
    a, _ = analyze(row["question"], companies)
    hits = candidates(client, s07_index.embed([a["search_query"]])[0], to_filter(a))
    ranked, _ = rerank(row["question"], hits)
    top = ranked[0]
    found = top.llm_score == 3
    return found, f"{top.payload['doc_name']} p.{[p + 1 for p in top.payload['pages']]} score={top.llm_score}"


def apply() -> None:
    model = model_arg()
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "v2"
    client = s07_index.get_client()
    rows = [r for r in load(SYNTH / f"candidates_{tag}.jsonl") if not r["skip"] and r["quote_ok"]]
    kept, log = [], Counter()
    for r in rows:
        c = critique(r, source_texts(client, r), model)
        status = c["label"]
        if r["type"] == "unanswerable" and status != "drop":
            found, where = verify_unanswerable(client, r)
            if found:
                status, c["reason"] = "drop", f"answer exists in corpus: {where}"
        log[(r["type"], status)] += 1
        print(f"{r['id']} {r['type']:12} {status:8} {r['question'][:80]}")
        if status != "keep":
            print(f"      {c['problems']} {c['reason'][:160]}")
        if status == "drop":
            continue
        if status == "rephrase" and c["rewritten_question"]:
            r = {**r, "question_original": r["question"], "question": c["rewritten_question"]}
            print(f"      → {r['question'][:140]}")
        kept.append({k: v for k, v in r.items() if k != "source_texts"})

    out = SYNTH / f"testset_{tag}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nВ тест-сет: {len(kept)} из {len(rows)} -> {out}")
    for t in sorted({t for t, _ in log}):
        print(f"  {t:12} " + "  ".join(f"{s}={log[(t, s)]}" for s in ("keep", "rephrase", "drop")))


if __name__ == "__main__":
    {"calibrate": calibrate, "apply": apply}[sys.argv[1]]()