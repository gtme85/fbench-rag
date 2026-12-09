"""Этап 2в: чанкинг нормализованных блоков + проверка покрытия эталонных evidence.

Правила:
  * чанк не пересекает границу раздела (путь section[:3]);
  * текст набирается до TARGET символов, абзац длиннее MAX режется по предложениям;
  * таблица целиком в одном чанке (с 1-2 строками текста перед ней — там обычно подпись);
    таблица длиннее MAX_TABLE режется по строкам с повтором шапки;
  * в начало чанка — «паспорт»: компания, тип, период, путь раздела (как название статьи в проекте 1);
  * страницы чанка сохраняются (с 0, как в FinanceBench) — для ссылок «стр. N» и для Hit@k.

  python s06_chunk.py           # все документы из out/normalized
Выход: out/chunks/<sha256>.jsonl
"""
import json
import re
import statistics
from pathlib import Path

NORM = Path("out/normalized")
CHUNKS = Path("out/chunks")
META = Path("data/meta")

TARGET, MAX, MAX_TABLE = 1500, 2500, 4000  # символы; ~4 символа на токен


def doc_meta() -> dict[str, dict]:
    rows = [json.loads(x) for x in (META / "financebench_document_information.jsonl").read_text().splitlines() if x.strip()]
    return {r["doc_name"]: r for r in rows}


def passport(meta: dict, section: list[str]) -> str:
    kind = {"10k": "10-K", "10q": "10-Q", "8k": "8-K"}.get(meta["doc_type"], meta["doc_type"])
    path = " › ".join(s[:80] for s in section[:3])
    return f"{meta['company']} {kind} {meta['doc_period']}" + (f" | {path}" if path else "")


def split_long_text(text: str) -> list[str]:
    if len(text) <= MAX:
        return [text]
    parts, buf = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        if buf and len(buf) + len(sent) > TARGET:
            parts.append(buf.strip())
            buf = ""
        buf += sent + " "
    return parts + ([buf.strip()] if buf.strip() else [])


def split_table(table: str) -> list[str]:
    if len(table) <= MAX_TABLE:
        return [table]
    lines = table.splitlines()
    header = lines[:2] if len(lines) > 1 and lines[1].startswith("|---") else lines[:1]
    parts, buf = [], list(header)
    for line in lines[len(header):]:
        if len("\n".join(buf)) + len(line) > MAX_TABLE and len(buf) > len(header):
            parts.append("\n".join(buf))
            buf = list(header)  # шапка с годами повторяется в каждой части
        buf.append(line)
    return parts + ["\n".join(buf)]


def chunk_doc(norm: dict, meta: dict) -> list[dict]:
    chunks: list[dict] = []
    cur: dict | None = None

    def emit():
        nonlocal cur
        if cur and cur["body"].strip():
            pages = sorted(set(cur["pages"]))
            chunks.append({
                "chunk_id": f"{norm['sha256'][:12]}:{len(chunks):04d}",
                "doc_name": norm["doc_name"],
                "doc_sha256": norm["sha256"],
                "company": meta["company"], "doc_type": meta["doc_type"], "doc_period": meta["doc_period"],
                "section": cur["section"],
                "is_exhibit": bool(cur["section"]) and cur["section"][0] == "EXHIBITS",
                "has_table": cur["has_table"],
                "pages": pages,  # с 0; пользователю показывать +1
                "text": passport(meta, cur["section"]) + "\n\n" + cur["body"].strip(),
            })
        cur = None

    def start(section, page):
        nonlocal cur
        cur = {"section": section, "pages": [page], "body": "", "has_table": False}

    for b in norm["blocks"]:
        if b["type"] == "heading":
            continue  # заголовки уже живут в section / паспорте
        sec = b["section"][:3]
        if cur is None or cur["section"] != sec:
            emit()
            start(sec, b["page"])

        if b["type"] == "table":
            pieces = split_table(b["text"])
            # если в текущем чанке уже много текста — таблица начинает новый; короткую подпись берём с собой
            if len(cur["body"]) > 400:
                emit()
                start(sec, b["page"])
            for i, piece in enumerate(pieces):
                if i > 0:
                    emit()
                    start(sec, b["page"])
                cur["body"] += piece + "\n\n"
                cur["pages"].append(b["page"])
                cur["has_table"] = True
            emit()
            continue

        for piece in split_long_text(b["text"]):
            if cur is None:
                start(sec, b["page"])
            if cur["body"] and len(cur["body"]) + len(piece) > TARGET:
                emit()
                start(sec, b["page"])
            cur["body"] += piece + "\n\n"
            cur["pages"].append(b["page"])
    emit()
    return chunks


# ---------- проверка: попал ли эталонный evidence целиком в чанк ----------
def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", s.lower())


def coverage(evidence: str, chunk_text: str) -> float:
    ev = tokens(evidence)
    have = set(tokens(chunk_text))
    return sum(t in have for t in ev) / max(len(ev), 1)


def check_gold(all_chunks: dict[str, list[dict]]) -> None:
    qs = [json.loads(x) for x in (META / "financebench_open_source.jsonl").read_text().splitlines() if x.strip()]
    print("\nПокрытие эталона (лучший чанк на evidence-странице; 1.00 = все токены evidence в одном чанке):")
    scores = []
    for q in qs:
        chunks = all_chunks.get(q["doc_name"])
        if chunks is None:
            continue
        for ev in q["evidence"]:
            page = ev["evidence_page_num"]
            on_page = [c for c in chunks if page in c["pages"]]
            best = max((coverage(ev["evidence_text"], c["text"]) for c in on_page), default=0.0)
            # union: всё ли из evidence вообще есть в чанках этой страницы (ловит ПОТЕРИ при парсинге/чистке)
            union = coverage(ev["evidence_text"], " ".join(c["text"] for c in on_page))
            scores.append((best, union))
            flag = "!!" if union < 0.9 else ("~ " if best < 0.9 else "  ")
            print(f" {flag} best {best:4.2f} union {union:4.2f}  {q['doc_name']:34} стр.{page + 1:>4} "
                  f"ev {len(ev['evidence_text']):5}ch  чанков: {len(on_page)} | {q['question'][:50]}")
    if scores:
        print(f"Evidence: {len(scores)}; в одном чанке (best>=0.9): {sum(b >= 0.9 for b, _ in scores)}; "
              f"есть на странице (union>=0.9): {sum(u >= 0.9 for _, u in scores)}")
        print("  '~ ' = evidence длиннее чанка и разрезан (лечится расширением контекста соседями); '!!' = текст ПОТЕРЯН")


def main() -> None:
    metas = doc_meta()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    all_chunks: dict[str, list[dict]] = {}
    for path in sorted(NORM.glob("*.json")):
        norm = json.loads(path.read_text(encoding="utf-8"))
        chunks = chunk_doc(norm, metas[norm["doc_name"]])
        all_chunks[norm["doc_name"]] = chunks
        with open(CHUNKS / f"{norm['sha256']}.jsonl", "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    flat = [c for cs in all_chunks.values() for c in cs]
    sizes = [len(c["text"]) for c in flat]
    body = [c for c in flat if not c["is_exhibit"]]
    print(f"{'doc':38} {'chunks':>6} {'exhibit':>7} {'tables':>6} {'median':>6} {'max':>6}")
    for name, cs in all_chunks.items():
        s = [len(c["text"]) for c in cs]
        print(f"{name:38} {len(cs):6} {sum(c['is_exhibit'] for c in cs):7} {sum(c['has_table'] for c in cs):6} "
              f"{int(statistics.median(s)):6} {max(s):6}")
    total_tok = sum(sizes) / 4
    print(f"\nВсего чанков: {len(flat)} (осн. текст {len(body)}, приложения {len(flat) - len(body)}); "
          f"~{total_tok / 1e6:.2f}M токенов -> эмбеддинги text-embedding-3-small ≈ ${total_tok / 1e6 * 0.02:.3f}")
    check_gold(all_chunks)


if __name__ == "__main__":
    main()