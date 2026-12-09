"""Этап 8: веб-приложение «как у клиента» — загрузил PDF, спросил, получил ответ со ссылками на страницы.

  pip install fastapi uvicorn python-multipart
  uvicorn app:app --port 8000          # потом http://localhost:8000

API (им же пользуется страница static/index.html):
  POST /api/upload            файлы -> очередь: распознать метаданные (s20) -> парсинг -> индексация (s07)
  GET  /api/documents         документы в индексе + задачи загрузки и их статус
  POST /api/ask               {"question"} -> ответ, источники (ссылки на PDF-страницы), задержка, стоимость
  POST /api/check/{id}        проверка ответа без эталона (s18): contradicted / отказ / faithfulness
  POST /api/feedback          {"id", "rating": "up"|"down", "comment"} -> out/app/feedback.jsonl
  GET  /pdf/{doc_name}        сам PDF (ссылка #page=N открывает нужную страницу)

Загрузки обрабатываются по одной в фоновом потоке: docling тяжёлый (2 ядра), а SQLite-кеши
не любят параллельную запись. Пока документ индексируется, вопросы работают по уже готовым.
"""
import json
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import s07_index
import s20_ingest
from s09_query_filters import analyze
from s11_answer import TOP_N, cost, generate
from s15_decompose import retrieve
from s18_reference_free import faithfulness

APP_DIR, UPLOADS = Path("out/app"), Path("out/app/uploads")
UPLOADS.mkdir(parents=True, exist_ok=True)
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Filings Q&A")
worker = ThreadPoolExecutor(max_workers=1)   # загрузки по одной
jobs: dict[str, dict] = {}                   # id -> статус загрузки (в памяти: перезапуск сервера их забывает)
answers: dict[str, dict] = {}                # id ответа -> вопрос, ответ, источники (для /check и /feedback)
lock = threading.Lock()


def log(name: str, row: dict) -> None:
    with lock, open(APP_DIR / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ingest(job_id: str, path: Path) -> None:
    job = jobs[job_id]
    job.update(status="processing", started=time.time())
    try:
        info = s20_ingest.ingest(path)
        job.update(status=info["status"] if info["status"] == "unchanged" else "indexed",
                   doc_name=info["doc_name"], points=info["points"], meta=info["meta"])
    except Exception as e:  # покажем ошибку в интерфейсе, а не уроним сервер
        job.update(status="error", error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
    job["seconds"] = round(time.time() - job["started"])


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename}: нужен PDF")
        safe = re.sub(r"[^\w.\- ]", "_", Path(f.filename).name)
        path = UPLOADS / safe
        path.write_bytes(await f.read())
        job_id = uuid.uuid4().hex[:8]
        jobs[job_id] = {"id": job_id, "file": safe, "status": "queued", "created": time.time()}
        worker.submit(_ingest, job_id, path)
        out.append(jobs[job_id])
    return out


@app.get("/api/documents")
def documents():
    client = s07_index.get_client()
    docs = []
    for name in sorted(s07_index.indexed_docs(client)):
        try:
            m = s07_index.get_meta(name)
        except ValueError:
            m = {}
        docs.append({"doc_name": name, "company": m.get("company"), "doc_type": m.get("doc_type"),
                     "doc_period": m.get("doc_period")})
    return {"documents": docs, "jobs": sorted(jobs.values(), key=lambda j: -j["created"])}


class Ask(BaseModel):
    question: str


@app.post("/api/ask")
def ask(req: Ask):
    t0 = time.perf_counter()
    client = s07_index.get_client()
    companies = sorted({s07_index.get_meta(d)["company"] for d in s07_index.indexed_docs(client)})
    a, u_an = analyze(req.question, companies)
    top, u_dec, u_rr, subs = retrieve(client, req.question, a, TOP_N)
    answer, u_gen = generate(req.question, top)
    spent = sum(cost(u) for u in (u_an, u_dec, u_rr, u_gen) if u and not u.get("cached"))
    answer_id = uuid.uuid4().hex[:10]
    sources = [{"n": i, "doc_name": h.payload["doc_name"], "pages": [p + 1 for p in h.payload["pages"]],
                "section": " › ".join(h.payload.get("section", [])[-2:]), "score": getattr(h, "llm_score", None),
                "text": h.payload["text"][:1500]} for i, h in enumerate(top, 1)]
    row = {"id": answer_id, "question": req.question, "answer": answer, "sources": sources,
           "analysis": {k: a[k] for k in ("company", "fiscal_years", "period_type", "doc_types")}, "sub_questions": subs,
           "seconds": round(time.perf_counter() - t0, 1), "cost_usd": round(spent, 4), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    answers[answer_id] = {**row, "_top": top}
    log("answers.jsonl", row)
    return row


@app.post("/api/check/{answer_id}")
def check(answer_id: str):
    a = answers.get(answer_id)
    if not a:
        raise HTTPException(404, "ответ не найден (сервер перезапускался?)")
    f = faithfulness(a["_top"], a["answer"], a["question"])
    result = {"id": answer_id, "score": round(f["score"], 2), "contradicted": f["contradicted"],
              "unsupported": f["unsupported"], "false_refusal": f["false_refusal"], "refusal": f["refusal"],
              "answered": f.get("answered"),
              "flagged": [c for c in f["claims"] if c["verdict"] != "supported" and c["kind"] != "background"]}
    log("checks.jsonl", result)
    return result


class Feedback(BaseModel):
    id: str
    rating: str
    comment: str = ""


@app.post("/api/feedback")
def feedback(fb: Feedback):
    a = answers.get(fb.id, {})
    log("feedback.jsonl", {**fb.model_dump(), "question": a.get("question"), "answer": a.get("answer"),
                           "sources": a.get("sources"), "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
    return {"ok": True}


@app.get("/pdf/{doc_name}")
def pdf(doc_name: str):
    if not re.fullmatch(r"[\w.\-&]+", doc_name):
        raise HTTPException(400, "bad name")
    path = s07_index.RAW / f"{doc_name}.pdf"
    if not path.exists():
        raise HTTPException(404, "нет такого документа")
    return FileResponse(path, media_type="application/pdf")


@app.get("/health")
def health():
    return {"ok": True, "documents": len(s07_index.registry()) + len(s07_index.FB_META)}


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
