import os
import unittest

from backend.config import CARDS
from backend.corpus import load_chunks
from backend.retrieval import Retriever


@unittest.skipUnless(os.getenv("BIOHACK_RUN_ML_TESTS") == "1", "ML integration tests are opt-in")
class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever(load_chunks(CARDS))

    def test_exact_vector_backends(self):
        query = "Что показало исследование VITAL?"
        expected = set(self.retriever.dense(query, 5))
        for backend in ("faiss", "qdrant"):
            self.assertEqual(expected, set(self.retriever.dense(query, 5, backend=backend)))

    def test_rerank_preserves_candidates(self):
        query = "Как кофеин влияет на сон?"
        candidates = self.retriever.search(query, 8)
        ranked = self.retriever.rerank(query, candidates, len(candidates))
        self.assertEqual(set(ranked), set(candidates))

    def test_filters(self):
        eligible = self.retriever.eligible("sleep", 2)
        for backend in ("numpy", "faiss", "qdrant"):
            ranked = self.retriever.dense("Кофеин", 5, eligible, backend)
            self.assertTrue(ranked)
            self.assertTrue(set(ranked) <= set(eligible))


if __name__ == "__main__":
    unittest.main()
