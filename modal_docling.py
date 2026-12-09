"""Docling на облачном GPU (Modal). Используется из s03_parse.py --gpu.

Устройство:
  * образ собирается один раз (docling + torch с CUDA) и кешируется Modal;
  * веса моделей скачиваются ВО ВРЕМЯ СБОРКИ образа (_prefetch), а не при каждом запуске;
  * класс DoclingGPU: при старте контейнера (@modal.enter) создаёт два конвертера (с OCR и без)
    и держит их в памяти; метод parse получает одну страницу как PDF-байты.

Проверка отдельно от s03:  modal run modal_docling.py
"""
import modal

DOCLING_VERSION = "2.155.0"  # та же версия, что локально — чтобы результаты совпадали


def _build_converters(device: str) -> dict:
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    convs = {}
    for ocr in (False, True):
        opts = PdfPipelineOptions(
            do_ocr=ocr,
            do_table_structure=True,
            accelerator_options=AcceleratorOptions(device=device),
        )
        opts.table_structure_options.mode = TableFormerMode.ACCURATE
        conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        conv.initialize_pipeline(InputFormat.PDF)  # загрузка моделей (при первом вызове — скачивание)
        convs[ocr] = conv
    return convs


def _prefetch() -> None:
    _build_converters("cpu")  # выполняется при сборке образа: веса попадают внутрь образа


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")  # системные библиотеки для OpenCV (OCR)
    .pip_install(f"docling=={DOCLING_VERSION}")
    .run_function(_prefetch)
)
app = modal.App("rag2-docling", image=image)


@app.cls(gpu="T4", timeout=600, max_containers=2, scaledown_window=60)
class DoclingGPU:
    @modal.enter()
    def load(self) -> None:
        self.convs = _build_converters("cuda")

    @modal.method()
    def parse(self, pdf_bytes: bytes, ocr: bool) -> tuple[str, float]:
        import io
        import time

        from docling.datamodel.base_models import DocumentStream

        t0 = time.perf_counter()
        stream = DocumentStream(name="page.pdf", stream=io.BytesIO(pdf_bytes))
        doc = self.convs[ocr].convert(stream).document
        return doc.export_to_markdown(compact_tables=True), time.perf_counter() - t0


@app.local_entrypoint()
def smoke_test() -> None:
    """modal run modal_docling.py — собрать образ и распарсить одну тестовую страницу."""
    import pymupdf

    src = pymupdf.open("data/raw/PEPSICO_2022_10K.pdf")
    one = pymupdf.open()
    one.insert_pdf(src, from_page=61, to_page=61)
    worker = DoclingGPU()
    for i in range(3):  # первый вызов включает холодный старт контейнера
        md, sec = worker.parse.remote(one.tobytes(), False)
        print(f"вызов {i + 1}: docling на GPU {sec:.1f}с, {len(md)}ch")
    print(md[:800])