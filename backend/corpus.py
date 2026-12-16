import hashlib
import json
from pathlib import Path

from .config import CARDS, CORPUS
from .evidence import TYPE_LEVEL, TYPE_RU


def load_chunks(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        raw = raw.get("chunks", raw.get("final_chunks"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Пустой или некорректный корпус: {path}")
    chunks = []
    for item in raw:
        meta = item.get("document_metadata") or item.get("metadata") or {}
        c = {**meta, **item}
        if c.get("uid"):
            c["chunk_id"] = c["uid"]
        elif isinstance(c.get("chunk_id"), int):
            c["chunk_id"] = f"{Path(c['source']).name}::chunk={c['chunk_id']}"
        c["chunk_id"] = str(c["chunk_id"])
        c["text"] = str(c["text"]).strip()
        if not c["text"]:
            raise ValueError(f"Пустой фрагмент: {c['chunk_id']}")
        c["study_label"] = c.get("study_label") or TYPE_RU.get(c.get("study_type"), c.get("study_type", "Не определён"))
        c["evidence_level"] = c.get("evidence_level", TYPE_LEVEL.get(c.get("study_type"), None))
        c["evidence_certainty"] = c.get("evidence_certainty", "GRADE не оценён")
        c["url"] = c.get("url") or c.get("source_url", "")
        chunks.append(c)
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("ID фрагментов должны быть уникальными")
    return chunks


def active_corpus() -> tuple[list[dict], str]:
    if CORPUS.is_file():
        return load_chunks(CORPUS), "Расширенный корпус"
    return load_chunks(CARDS), "Учебные научные карточки"


def fingerprint(chunks: list[dict]) -> str:
    content = json.dumps(chunks, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
