"""Этап 7/8: приём ЛЮБОГО PDF «как от клиента» — без договорённостей об именах файлов.

До сих пор метаданные (компания, тип документа, период) брались из FinanceBench или из имени файла
COMPANY_YYYY[Qn]_TYPE. Клиент же просто кидает «tsla-20251231.pdf» или «Q3 2026 Update.pdf».
Поэтому: первые страницы -> Haiku (structured output) -> компания, тип, финансовый год/квартал, конец фин. года.
Из них строится каноническое имя документа (как у остальных), файл кладётся в data/raw/<имя>.pdf,
метаданные — в out/doc_registry.json (его читают get_meta и анализатор вопросов), дальше обычная
инкрементальная индексация s07 (новый / новая версия / тот же файл повторно — ничего не делаем).

  python s20_ingest.py ~/Downloads/*.pdf --dry-run   # только показать, что распознано
  python s20_ingest.py ~/Downloads/*.pdf             # распознать + проиндексировать
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

import pymupdf

import llm
import s03_parse
import s07_index

REGISTRY = Path("out/doc_registry.json")
FIRST_PAGES = 3

META_SYSTEM = """You identify a company financial document from the text of its first pages.
Return:
- company: the short common company name an analyst would use ("Tesla", "PepsiCo", "Amcor"), no "Inc."/"plc";
- doc_type: "10k" (annual report on Form 10-K), "10q" (quarterly report on Form 10-Q), "8k" (current report on Form 8-K), \
"earnings" (earnings release or shareholder update / quarterly results presentation), or "other";
- fiscal_year: the FISCAL year the document reports on (for a 10-K "for the fiscal year ended December 31, 2025" -> 2025; \
for a 10-Q or a quarterly update, the fiscal year that quarter belongs to; for an 8-K, the year of the report date);
- fiscal_quarter: 1-4 for 10-Q and quarterly updates, null otherwise (a 10-K or annual results -> null);
- fiscal_year_end: month and day the company's fiscal year ends, e.g. "December 31" or "June 30" ("" if not stated);
- report_date: for an 8-K the "Date of Report" as YYYY-MM-DD, otherwise "".
Use only the text given."""

META_SCHEMA = {
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "doc_type": {"type": "string", "enum": ["10k", "10q", "8k", "earnings", "other"]},
        "fiscal_year": {"type": "integer"},
        "fiscal_quarter": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "fiscal_year_end": {"type": "string"},
        "report_date": {"type": "string"},
    },
    "required": ["company", "doc_type", "fiscal_year", "fiscal_quarter", "fiscal_year_end", "report_date"],
    "additionalProperties": False,
}
TYPE_TOKEN = {"10k": "10K", "10q": "10Q", "8k": "8K", "earnings": "EARNINGS", "other": "OTHER"}
PAYLOAD_TYPE = {"10k": "10k", "10q": "10q", "8k": "8k", "earnings": "Earnings", "other": "other"}  # как в FinanceBench


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}


def save_registry(reg: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_meta(pdf: Path) -> dict:
    with pymupdf.open(pdf) as doc:
        text = "\n\n".join(doc[i].get_text() for i in range(min(FIRST_PAGES, len(doc))))
    out, _ = llm.call_json([{"role": "system", "content": META_SYSTEM},
                            {"role": "user", "content": text[:12000]}], META_SCHEMA, name="doc_meta")
    return out


def clean_company(name: str) -> str:
    """«Tesla, Inc.» -> «Tesla»: одна компания = одно имя, иначе фильтр по компании разделит её документы."""
    return re.sub(r"[,\s]+(inc|incorporated|corp|corporation|plc|ltd|limited|co|company|n\.?v|s\.?a|ag)\.?$", "",
                  name.strip(), flags=re.I).strip() or name


def canonical_name(m: dict) -> str:
    company = re.sub(r"[^A-Z0-9&]", "", clean_company(m["company"]).upper()) or "UNKNOWN"
    quarter = f"Q{m['fiscal_quarter']}" if m["doc_type"] in ("10q", "earnings") and m["fiscal_quarter"] else ""
    name = f"{company}_{m['fiscal_year']}{quarter}_{TYPE_TOKEN[m['doc_type']]}"
    if m["doc_type"] == "8k" and m["report_date"]:
        name += f"_dated-{m['report_date']}"
    return name


def ingest(src: Path, dry_run: bool = False, client=None) -> dict:
    """-> {"doc_name", "status": new|replaced|unchanged, "meta", "points"}"""
    m = detect_meta(src)
    m["company"] = clean_company(m["company"])
    name = canonical_name(m)
    dst = s07_index.RAW / f"{name}.pdf"
    status = "new"
    if dst.exists():
        status = "unchanged" if s03_parse.sha256(dst) == s03_parse.sha256(src) else "replaced"
    info = {"doc_name": name, "status": status, "meta": m, "points": 0}
    if dry_run or status == "unchanged":
        return info

    reg = load_registry()
    reg[name] = {"company": m["company"], "doc_type": PAYLOAD_TYPE[m["doc_type"]], "doc_period": m["fiscal_year"],
                 "fiscal_quarter": m["fiscal_quarter"], "fiscal_year_end": m["fiscal_year_end"],
                 "source_file": src.name, "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_registry(reg)
    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    client = client or s07_index.get_client()
    s07_index.ensure_collection(client)
    info["points"] = s07_index.index_doc(client, dst)  # новая версия: сначала вставка, потом удаление старой
    return info


def main() -> None:
    files = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    for f in files:
        t0 = time.perf_counter()
        info = ingest(f, dry_run=dry)
        m = info["meta"]
        print(f"{f.name[:40]:40} -> {info['doc_name']:38} {info['status']:9} "
              f"{m['company']}, {m['doc_type']}, FY{m['fiscal_year']}" + (f" Q{m['fiscal_quarter']}" if m["fiscal_quarter"] else "")
              + f", FYE {m['fiscal_year_end'] or '?'}" + (f"; точек {info['points']} за {time.perf_counter() - t0:.0f}с" if info["points"] else ""))


if __name__ == "__main__":
    main()