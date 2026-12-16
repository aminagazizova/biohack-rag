import json
import logging
from functools import lru_cache
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from .config import BENCHMARK, REPORT, ROOT
from .corpus import active_corpus
from .retrieval import Retriever
from .schemas import SearchRequest
from .service import answer_question

logger = logging.getLogger(__name__)
app = FastAPI(title="BioHack Research", version="1.0")
model_lock = Lock()


@lru_cache(maxsize=1)
def state():
    chunks, label = active_corpus()
    return Retriever(chunks), label


@app.get("/api/corpus")
def corpus_info():
    retriever, label = state()
    return {"label": label, "chunks": len(retriever.chunks),
            "documents": len({c["source"] for c in retriever.chunks}),
            "categories": sorted({c["category"] for c in retriever.chunks if c.get("category")})}


@app.post("/api/ask")
def ask(request: SearchRequest):
    try:
        with model_lock:
            return answer_question(state()[0], request)
    except Exception as exc:
        logger.exception("Ошибка выполнения запроса")
        raise HTTPException(503, "Не удалось выполнить запрос. Проверьте доступность моделей и журнал сервера.") from exc


@app.get("/api/evaluation")
def evaluation():
    path = REPORT if REPORT.is_file() else BENCHMARK
    if not path.is_file():
        return {"available": False}
    return {"available": True, **json.loads(path.read_text(encoding="utf-8"))}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
