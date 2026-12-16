import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CARDS = DATA / "cards.json"
CORPUS = Path(os.getenv("BIOHACK_CORPUS", DATA / "chunks.json"))
REPORT = DATA / "evaluation.json"
BENCHMARK = DATA / "benchmark.json"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
TRANSFORM_MODEL = os.getenv("BIOHACK_TRANSFORM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ANSWER_MODEL = os.getenv("BIOHACK_ANSWER_MODEL") or "auto"

ANSWER_MODE = os.getenv("BIOHACK_ANSWER_MODE", "generate")


def inference_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
