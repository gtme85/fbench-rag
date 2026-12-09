"""Этап 1в: парсинг с маршрутизацией по типу страницы + кеш по SHA-256 файла.

Маршрут (решение по итогам s01/s02):
  table (основной текст)            -> docling ACCURATE, без OCR
  scan                              -> docling ACCURATE + OCR
  text                              -> pymupdf4llm (одним вызовом на документ — так в ~4 раза быстрее)
  exhibit_text, exhibit_table       -> pymupdf get_text (приложения: дёшево и достаточно)
  empty                             -> пропуск

Кеш: out/parsed/<sha256>.json. Тот же файл (тот же хеш) + та же PIPELINE_VERSION -> не парсим повторно.
Здесь сохраняется СЫРОЙ вывод парсеров; чистка мусора — отдельный этап, чтобы её можно было
менять без многочасового перепарсинга.

  python s03_parse.py --plan                     # только план и оценка времени, без парсинга
  python s03_parse.py PEPSICO_2023Q1_EARNINGS    # конкретные документы
  python s03_parse.py                            # все PDF из data/raw
"""
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pymupdf

from s02_routing import classify, exhibit_start

RAW = Path("data/raw")
CACHE = Path("out/parsed")
PIPELINE_VERSION = 1  # поменял маршрут/настройки парсеров -> увеличь, кеш пересоберётся
SEC_PER_DOCLING_PAGE = 15  # из замеров s02 (ACCURATE, 2 ядра)

ROUTE = {
    "table": "docling",
    "scan": "docling_ocr",
    "text": "pymupdf4llm",
    "exhibit_text": "pymupdf",
    "exhibit_table": "pymupdf",
    "empty": None,
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan(doc: pymupdf.Document) -> tuple[int, list[tuple[int, str, str | None]]]:
    ex = exhibit_start(doc)
    return ex, [(i, kind := classify(p, i >= ex), ROUTE[kind]) for i, p in enumerate(doc)]


# ---------- парсеры ----------
_converters: dict[bool, object] = {}


def docling_page(doc: pymupdf.Document, page: int, ocr: bool) -> str:
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    if ocr not in _converters:  # два конвертера (с OCR и без), создаются один раз
        opts = PdfPipelineOptions(do_ocr=ocr, do_table_structure=True)
        opts.table_structure_options.mode = TableFormerMode.ACCURATE
        _converters[ocr] = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    one = pymupdf.open()
    one.insert_pdf(doc, from_page=page, to_page=page)
    stream = DocumentStream(name=f"p{page}.pdf", stream=io.BytesIO(one.tobytes()))
    result = _converters[ocr].convert(stream)
    # compact_tables: без выравнивающих пробелов — таблицы в разы короче
    return result.document.export_to_markdown(compact_tables=True)


def pymupdf4llm_pages(doc: pymupdf.Document, pages: list[int]) -> dict[int, str]:
    import pymupdf4llm
    if not pages:
        return {}
    chunks = pymupdf4llm.to_markdown(doc, pages=pages, page_chunks=True)
    return {c["metadata"]["page_number"] - 1: c["text"] for c in chunks}  # page_number там с 1


# ---------- документ ----------
def parse_doc(path: Path) -> dict:
    digest = sha256(path)
    out_path = CACHE / f"{digest}.json"
    if out_path.exists() and json.loads(out_path.read_text())["pipeline_version"] == PIPELINE_VERSION:
        print(f"[cache] {path.stem}")
        return {"cached": True}

    doc = pymupdf.open(path)
    ex, routes = plan(doc)
    pages: dict[int, dict] = {}
    t_doc = time.perf_counter()

    # 1) pymupdf4llm — одним пакетом
    text_pages = [i for i, _, r in routes if r == "pymupdf4llm"]
    t0 = time.perf_counter()
    for i, md in pymupdf4llm_pages(doc, text_pages).items():
        pages[i] = {"parser": "pymupdf4llm", "text": md}
    print(f"  pymupdf4llm: {len(text_pages)} стр. за {time.perf_counter() - t0:.0f}с")

    # 2) остальные — постранично
    heavy = [(i, k, r) for i, k, r in routes if r in ("docling", "docling_ocr")]
    for n, (i, kind, route) in enumerate(heavy, 1):
        t0 = time.perf_counter()
        try:
            text, parser = docling_page(doc, i, ocr=route == "docling_ocr"), route
        except Exception as e:  # одна битая страница не должна ронять документ
            print(f"  ! docling упал на стр.{i}: {e!r} -> fallback pymupdf4llm")
            text, parser = pymupdf4llm_pages(doc, [i]).get(i, ""), "pymupdf4llm_fallback"
        pages[i] = {"parser": parser, "text": text}
        print(f"  [{n}/{len(heavy)}] стр.{i} {kind} {route} {time.perf_counter() - t0:.1f}с {len(text)}ch")
    for i, kind, route in routes:
        if route == "pymupdf":
            pages[i] = {"parser": "pymupdf", "text": doc[i].get_text()}

    record = {
        "doc_name": path.stem,
        "sha256": digest,
        "n_pages": len(doc),
        "exhibit_start": ex,
        "pipeline_version": PIPELINE_VERSION,
        "parsed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {p: version(p) for p in ("pymupdf", "pymupdf4llm", "docling")},
        "seconds": round(time.perf_counter() - t_doc, 1),
        # page — с 0, как в FinanceBench; пользователю показывать page + 1
        "pages": [{"page": i, "kind": k, **pages[i]} for i, k, r in routes if r is not None],
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")  # атомарная запись: прерванный прогон не оставит битый кеш
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[done] {path.stem}: {len(record['pages'])} стр. за {record['seconds']:.0f}с -> {out_path.name[:12]}…")
    return record


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    files = [RAW / f"{a}.pdf" for a in args] or sorted(RAW.glob("*.pdf"))

    total_heavy = 0
    for f in files:
        _, routes = plan(pymupdf.open(f))
        total_heavy += sum(r in ("docling", "docling_ocr") for _, _, r in routes)
    print(f"Документов: {len(files)}, страниц для docling: {total_heavy} "
          f"≈ {total_heavy * SEC_PER_DOCLING_PAGE / 60:.0f} мин (без учёта кеша)\n")
    if "--plan" in sys.argv:
        return

    for f in files:
        print(f"== {f.stem}")
        parse_doc(f)


if __name__ == "__main__":
    main()