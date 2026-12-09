"""Этап 1: сравнить парсеры на нескольких показательных страницах.

Каждая тестовая страница вырезается в отдельный одностраничный PDF и прогоняется через:
  1) pymupdf      — page.get_text(): сырой текстовый слой, без структуры
  2) pymupdf4llm  — Markdown поверх PyMuPDF (заголовки, таблицы по эвристикам)
  3) docling      — ML-модели вёрстки + TableFormer + OCR

Результат: out/parse/<page_id>/<parser>.md и сводка времени в консоли.
Запуск:  python s01_parse_compare.py            # все парсеры
         python s01_parse_compare.py docling    # только один
"""
import sys
import time
from pathlib import Path

import pymupdf

RAW = Path("data/raw")
OUT = Path("out/parse")

# (документ, страница с 0 как в FinanceBench, что проверяем)
PAGES = [
    ("PEPSICO_2022_10K", 3, "обычный текст + заголовки (Item 1, география)"),
    ("PEPSICO_2022_10K", 61, "фин. таблица: отчёт о прибылях"),
    ("PEPSICO_2022_10K", 63, "фин. таблица: cash flow"),
    ("AMCOR_2023Q4_EARNINGS", 9, "таблица пресс-релиза (Real change in sales)"),
    ("AMCOR_2023Q4_EARNINGS", 11, "таблица non-GAAP сверки (EBITDA)"),
    ("PEPSICO_2023_8K_dated-2023-05-05", 3, "таблица голосования акционеров"),
    ("AMCOR_2020_10K", 178, "СКАН без текстового слоя"),
]


def cut_page(doc_name: str, page: int) -> Path:
    """Вырезаем одну страницу в отдельный PDF, чтобы Docling не обрабатывал 500 страниц."""
    dst = OUT / f"{doc_name}_p{page}" / "page.pdf"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        src = pymupdf.open(RAW / f"{doc_name}.pdf")
        one = pymupdf.open()
        one.insert_pdf(src, from_page=page, to_page=page)
        one.save(dst)
    return dst


def run_pymupdf(pdf: Path) -> str:
    return pymupdf.open(pdf)[0].get_text()


def run_pymupdf4llm(pdf: Path) -> str:
    import pymupdf4llm
    return pymupdf4llm.to_markdown(str(pdf))


_docling = None


def run_docling(pdf: Path) -> str:
    global _docling
    if _docling is None:  # конвертер создаётся один раз: загрузка моделей — это секунды
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
        opts.table_structure_options.mode = TableFormerMode.ACCURATE
        _docling = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    return _docling.convert(str(pdf)).document.export_to_markdown()


PARSERS = {"pymupdf": run_pymupdf, "pymupdf4llm": run_pymupdf4llm, "docling": run_docling}


def main() -> None:
    chosen = sys.argv[1:] or list(PARSERS)
    print(f"{'page':40} " + " ".join(f"{p:>16}" for p in chosen))
    for doc_name, page, what in PAGES:
        pdf = cut_page(doc_name, page)
        cells = []
        for name in chosen:
            t0 = time.perf_counter()
            try:
                text = PARSERS[name](pdf)
                cell = f"{time.perf_counter() - t0:5.1f}s {len(text):6d}ch"
            except Exception as e:  # один упавший парсер не должен валить сравнение
                text, cell = f"ERROR: {e!r}", "ERROR"
            (pdf.parent / f"{name}.md").write_text(text, encoding="utf-8")
            cells.append(f"{cell:>16}")
        print(f"{doc_name + '_p' + str(page):40} " + " ".join(cells) + f"   # {what}")
    print(f"\nФайлы: {OUT}/<page>/<parser>.md — открой и сравни глазами с page.pdf")


if __name__ == "__main__":
    main()