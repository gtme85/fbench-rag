"""Этап 1б: можно ли ускорить docling и на какие страницы его вообще стоит тратить.

  python s02_routing.py stats   # дешёвая классификация ВСЕХ страниц + оценка часов docling
  python s02_routing.py speed   # docling в 3 конфигурациях на тех же 7 страницах из s01
"""
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf

RAW = Path("data/raw")
PARSE = Path("out/parse")

NUM_TOKEN = re.compile(r"\(?\$?[\d,.]+\)?%?")
EXHIBIT_HDR = re.compile(r"^\s*(Exhibit|EXHIBIT)\s+\d+(\.\d+)?\s*$|INDEX TO EXHIBITS|EXHIBIT INDEX", re.M)


def numeric_ratio(text: str) -> float:
    toks = text.split()
    return sum(bool(NUM_TOKEN.fullmatch(t)) for t in toks) / max(len(toks), 1)


def exhibit_start(doc: pymupdf.Document) -> int:
    """Первая страница с шапкой 'Exhibit N' / индексом приложений. Всё после — приложения."""
    for i in range(1, len(doc)):
        if EXHIBIT_HDR.search(doc[i].get_text()[:400]):
            return i
    return len(doc)


def classify(page: pymupdf.Page, is_exhibit: bool) -> str:
    text = page.get_text()
    if len(text.strip()) < 50:
        return "scan" if page.get_images() else "empty"
    kind = "table" if numeric_ratio(text) > 0.12 else "text"
    return f"exhibit_{kind}" if is_exhibit else kind


def stats(sec_per_page: float = 20.0) -> None:
    total = Counter()
    print(f"{'doc':38} {'pages':>5} {'exh_from':>8}  counts")
    for pdf in sorted(RAW.glob("*.pdf")):
        doc = pymupdf.open(pdf)
        ex = exhibit_start(doc)
        c = Counter(classify(p, i >= ex) for i, p in enumerate(doc))
        total += c
        print(f"{pdf.stem:38} {len(doc):5} {ex:8}  {dict(sorted(c.items()))}")
    n = sum(total.values())
    print(f"\nИТОГО {n} стр.: {dict(sorted(total.items()))}")
    # маршрут: docling только на таблицах основного текста и сканах, остальное — pymupdf4llm
    heavy = total["table"] + total["scan"]
    print(f"docling на всём:            {n:5} стр. × {sec_per_page:.0f}с ≈ {n * sec_per_page / 3600:5.1f} ч")
    print(f"docling только table+scan:  {heavy:5} стр. × {sec_per_page:.0f}с ≈ {heavy * sec_per_page / 3600:5.1f} ч")


def speed() -> None:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    configs = {
        "A_ocr_accurate": (True, TableFormerMode.ACCURATE),   # как в s01
        "B_noocr_accurate": (False, TableFormerMode.ACCURATE),
        "C_noocr_fast": (False, TableFormerMode.FAST),
    }
    pages = sorted(p for p in PARSE.iterdir() if (p / "page.pdf").exists())
    print(f"{'page':40} " + " ".join(f"{k:>17}" for k in configs))
    convs = {}
    for name, (ocr, mode) in configs.items():
        opts = PdfPipelineOptions(do_ocr=ocr, do_table_structure=True)
        opts.table_structure_options.mode = mode
        convs[name] = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        convs[name].convert(str(pages[0] / "page.pdf"))  # прогрев: загрузка моделей не входит в замер
    for page_dir in pages:
        cells = []
        for name, conv in convs.items():
            t0 = time.perf_counter()
            md = conv.convert(str(page_dir / "page.pdf")).document.export_to_markdown()
            cells.append(f"{time.perf_counter() - t0:6.1f}s {len(md):6d}ch")
            (page_dir / f"docling_{name}.md").write_text(md, encoding="utf-8")
        print(f"{page_dir.name:40} " + " ".join(f"{c:>17}" for c in cells))


if __name__ == "__main__":
    {"stats": stats, "speed": speed}[sys.argv[1] if len(sys.argv) > 1 else "stats"]()