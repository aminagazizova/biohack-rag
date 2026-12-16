import re
from functools import lru_cache

import numpy as np
import pymorphy3
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

morph = pymorphy3.MorphAnalyzer()

@lru_cache(maxsize=50000)
def lemma(token):
    return morph.parse(token)[0].normal_form if re.fullmatch(r"[а-я]+", token) else token

def tokenize(text, lemmas=False):
    tokens = re.findall(r"\w+", text.lower().replace("ё", "е"))
    return [lemma(t) for t in tokens] if lemmas else tokens

def rrf(rankings, k=5, constant=60):
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(dict.fromkeys(ranking), 1):
            scores[idx] = scores.get(idx, 0) + 1 / (constant + rank)
    return sorted(scores, key=lambda idx: (-scores[idx], idx))[:k]

class Retriever:
    def __init__(self, chunks):
        if not chunks:
            raise ValueError("Empty corpus")
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]
        self.encoder = SentenceTransformer("intfloat/multilingual-e5-small")
        self.vectors = self.encoder.encode(["passage: " + t for t in self.texts], normalize_embeddings=True)
        self.lexical = {flag: BM25Okapi([tokenize(t, flag) for t in self.texts]) for flag in (False, True)}
        self.cross_encoder = None

    def dense(self, query, k):
        vector = self.encoder.encode("query: " + query, normalize_embeddings=True)
        return np.argsort(-(self.vectors @ vector), kind="stable")[:k].tolist()

    def bm25(self, query, k, lemmas=False):
        scores = self.lexical[lemmas].get_scores(tokenize(query, lemmas))
        return np.argsort(-scores, kind="stable")[:k].tolist()

    def search(self, query, k=5, method="hybrid_lemma"):
        if method == "dense":
            return self.dense(query, k)
        if method in ("bm25", "bm25_lemma"):
            return self.bm25(query, k, method.endswith("lemma"))
        if method not in ("hybrid", "hybrid_lemma"):
            raise ValueError("Unknown retrieval method")
        return rrf([self.dense(query, 12), self.bm25(query, 12, method.endswith("lemma"))], k)

    def rerank(self, query, candidates, k=5):
        if not candidates:
            return []
        if self.cross_encoder is None:
            self.cross_encoder = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", max_length=256)
        scores = self.cross_encoder.predict([(query, self.texts[i]) for i in candidates])
        return [candidates[i] for i in np.argsort(-np.asarray(scores), kind="stable")[:k]]
