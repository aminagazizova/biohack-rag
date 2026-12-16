import re
from collections import defaultdict
from functools import cached_property, lru_cache

from .config import EMBED_MODEL, RERANK_MODEL, inference_device

METHODS = ("dense", "bm25", "bm25_lemma", "hybrid", "hybrid_lemma")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower().replace("ё", "е"))


@lru_cache(maxsize=1)
def morphology():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=50000)
def lemma(token: str) -> str:
    if re.fullmatch(r"[а-я]+", token):
        return morphology().parse(token)[0].normal_form
    return token


def terms(text: str, lemmas: bool = False) -> list[str]:
    tokens = tokenize(text)
    return [lemma(t) for t in tokens] if lemmas else tokens


def rrf(rankings: list[list[int]], k: int = 5, constant: int = 60) -> list[int]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(dict.fromkeys(ranking), 1):
            scores[idx] += 1 / (constant + rank)
    return sorted(scores, key=lambda idx: (-scores[idx], idx))[:k]


class Retriever:
    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("Пустой корпус")
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL, device=inference_device())

    @cached_property
    def vectors(self):
        return self.encoder.encode(["passage: " + t for t in self.texts],
                                   normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    @cached_property
    def cross_encoder(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANK_MODEL, max_length=256, device=inference_device())

    @cached_property
    def faiss_index(self):
        import faiss
        index = faiss.IndexFlatIP(self.vectors.shape[1])
        index.add(self.vectors)
        return index

    @cached_property
    def qdrant(self):
        from qdrant_client import QdrantClient, models
        client = QdrantClient(":memory:")
        client.create_collection("chunks", vectors_config=models.VectorParams(
            size=self.vectors.shape[1], distance=models.Distance.COSINE))
        client.upsert("chunks", points=[
            models.PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(self.vectors)])
        return client

    @lru_cache(maxsize=2)
    def lexical_index(self, lemmas: bool):
        from rank_bm25 import BM25Okapi
        corpus = [terms(t, lemmas) or [""] for t in self.texts]
        return BM25Okapi(corpus), [set(t) for t in corpus]

    def eligible(self, category: str | None, max_level: int | None) -> list[int]:
        return [i for i, c in enumerate(self.chunks)
                if (not category or c.get("category") == category)
                and (max_level is None or
                     c.get("evidence_level") is not None and c["evidence_level"] <= max_level)]

    def dense(self, query: str, k: int, candidates=None, backend="numpy", hyde=False) -> list[int]:
        import numpy as np
        candidates = list(range(len(self.chunks))) if candidates is None else list(candidates)
        if not candidates or k <= 0:
            return []
        v = self.encoder.encode(("passage: " if hyde else "query: ") + query,
                                normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        allowed = set(candidates)
        if backend == "faiss":
            _, ids = self.faiss_index.search(v[None, :], len(self.chunks))
            return [int(i) for i in ids[0] if i in allowed][:k]
        if backend == "qdrant":
            from qdrant_client import models
            result = self.qdrant.query_points("chunks", query=v.tolist(), limit=min(k, len(allowed)),
                query_filter=models.Filter(must=[models.HasIdCondition(has_id=candidates)]))
            return [int(p.id) for p in result.points]
        scores = self.vectors[candidates] @ v
        return [candidates[i] for i in np.argsort(-scores, kind="stable")[:k]]

    def bm25(self, query: str, k: int, lemmas: bool, candidates=None) -> list[int]:
        index, vocabulary = self.lexical_index(lemmas)
        tokens = terms(query, lemmas)
        scores = index.get_scores(tokens)
        allowed = range(len(self.chunks)) if candidates is None else candidates
        matches = [i for i in allowed if vocabulary[i].intersection(tokens)]
        return sorted(matches, key=lambda i: (-scores[i], i))[:k]

    def search(self, query: str, k=5, method="hybrid_lemma", candidates=None, backend="numpy") -> list[int]:
        if method not in METHODS:
            raise ValueError("Неизвестный метод поиска")
        if method == "dense":
            return self.dense(query, k, candidates, backend)
        if method.startswith("bm25"):
            return self.bm25(query, k, method.endswith("lemma"), candidates)
        return rrf([self.dense(query, 12, candidates, backend),
                    self.bm25(query, 12, method.endswith("lemma"), candidates)], k)

    def rerank(self, query: str, candidates: list[int], k=5) -> list[int]:
        if not candidates:
            return []
        scores = self.cross_encoder.predict([(query, self.texts[i]) for i in candidates])
        return [i for i, _ in sorted(zip(candidates, scores), key=lambda x: -float(x[1]))][:k]
