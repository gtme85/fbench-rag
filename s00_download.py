"""Этап 0: скачать метаданные FinanceBench и PDF выбранных компаний, сделать опись.

Запуск:  python s00_download.py                 # PepsiCo + Amcor (по умолчанию)
         python s00_download.py "3M" "Boeing"   # другие компании
Повторный запуск ничего не перекачивает (проверяет, что файл уже есть).
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pymupdf
import requests

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
DATA = Path("data")
META, PDFS = DATA / "meta", DATA / "raw"
COMPANIES = sys.argv[1:] or ["PepsiCo", "Amcor"]


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect_pdf(p: Path) -> dict:
    doc = pymupdf.open(p)
    chars = [len(page.get_text().strip()) for page in doc]
    return {
        "pages": len(chars),
        "avg_chars_per_page": round(sum(chars) / max(len(chars), 1)),
        # страница почти без текста = картинка/скан/пустая — кандидат на OCR
        "low_text_pages": sum(c < 50 for c in chars),
    }


def main() -> None:
    META.mkdir(parents=True, exist_ok=True)
    PDFS.mkdir(parents=True, exist_ok=True)
    for name in ("financebench_open_source.jsonl", "financebench_document_information.jsonl"):
        fetch(f"{RAW}/data/{name}", META / name)

    questions = load_jsonl(META / "financebench_open_source.jsonl")
    docs = load_jsonl(META / "financebench_document_information.jsonl")
    q_per_doc = Counter(q["doc_name"] for q in questions)

    selected = [d for d in docs if d["company"] in COMPANIES]
    if not selected:
        sys.exit(f"Нет документов для {COMPANIES}. Примеры имён: {sorted({d['company'] for d in docs})[:10]}")

    rows = []
    for d in sorted(selected, key=lambda x: (x["company"], x["doc_period"], x["doc_name"])):
        path = PDFS / f"{d['doc_name']}.pdf"
        fetch(f"{RAW}/pdfs/{d['doc_name']}.pdf", path)
        rows.append({
            "doc_name": d["doc_name"],
            "company": d["company"],
            "doc_type": d["doc_type"],
            "period": d["doc_period"],
            "size_mb": round(path.stat().st_size / 1e6, 2),
            **inspect_pdf(path),
            "questions": q_per_doc.get(d["doc_name"], 0),
            "sha256": sha256(path)[:12],
        })

    with open(DATA / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    cols = ["doc_name", "doc_type", "pages", "avg_chars_per_page", "low_text_pages", "questions", "sha256"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    print(f"\nДокументов: {len(rows)}, страниц всего: {sum(r['pages'] for r in rows)}, "
          f"вопросов к ним: {sum(r['questions'] for r in rows)}")


if __name__ == "__main__":
    main()