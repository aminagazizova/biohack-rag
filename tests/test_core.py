import json
import unittest
from unittest.mock import patch

from backend.config import CARDS, DATA
from backend.corpus import load_chunks
from backend.evaluation import metrics
from backend.evidence import classify_evidence
from backend.retrieval import Retriever, rrf, tokenize
from backend.schemas import SearchRequest
from backend.service import NO_ANSWER, answer_question, valid_citations
from backend.transformations import parse_plan, execute_plan


class CoreTests(unittest.TestCase):
    def test_corpus_and_gold(self):
        chunks = load_chunks(CARDS)
        self.assertEqual(len(chunks), 18)
        ids = {c["chunk_id"] for c in chunks}
        for item in json.loads((DATA / "questions.json").read_text()):
            self.assertTrue(set(item["gold"]) <= ids)

    def test_type_priority(self):
        self.assertEqual(classify_evidence(["Meta-Analysis"], ["Humans"], "")[:2], ("meta_analysis", 1))
        self.assertEqual(classify_evidence(["Randomized Controlled Trial"], ["Animals"], "")[:2], ("preclinical", 5))
        self.assertEqual(classify_evidence(text="рандомизированное исследование", manual_type="review")[:2], ("review", 4))

    def test_rrf_and_tokenize(self):
        self.assertEqual(rrf([[1, 2, 1], [2, 3]], 3), [2, 1, 3])
        self.assertEqual(tokenize("Ёлка VITAL PMID 30415629"), ["елка", "vital", "pmid", "30415629"])

    def test_metrics_and_compound(self):
        self.assertEqual(metrics(["x", "a"], ["a", "b"], True),
                         {"hit_at_1": 0, "hit_at_3": 1, "mrr_at_5": .5, "coverage_at_5": .5})

    def test_transformations(self):
        question = "VITAL PMID 30415629"
        self.assertTrue(parse_plan(question, "rewriting", '{"query":"VITAL"}').fallback)
        self.assertTrue(parse_plan(question, "expansion", '{"terms":["2024"]}').fallback)
        self.assertTrue(parse_plan(question, "multi_query", '{"bad":1}').fallback)
        plan = parse_plan(question, "hyde", '{"passage":"Научное исследование"}')
        self.assertEqual(plan.searches, [("base", question), ("dense_hyde", "Научное исследование")])
        self.assertTrue(plan.valid_json)

    def test_plan_fusion(self):
        retriever = Retriever(load_chunks(CARDS))
        plan = parse_plan("VITAL", "multi_query", '{"queries":["VITAL","vitamin D"]}')
        with patch.object(retriever, "search", side_effect=[[1, 2], [2, 3]]) as search:
            self.assertEqual(execute_plan(retriever, plan, "hybrid", 3), [2, 1, 3])
            self.assertEqual(search.call_count, 2)

    def test_citations(self):
        self.assertEqual(valid_citations("Факт [2] и [1].", 2), [1, 2])
        self.assertEqual(valid_citations("Факт [3].", 2), [])

    def test_scope_and_empty(self):
        retriever = Retriever(load_chunks(CARDS))
        with patch("backend.service.make_plan") as plan:
            response = answer_question(retriever, SearchRequest(question="Какую дозу магния принимать?"))
            self.assertEqual(response["status"], "scope")
            plan.assert_not_called()
        response = answer_question(retriever, SearchRequest(question="Сон", category="wrong"))
        self.assertEqual(response["answer"], NO_ANSWER)

    def test_answer_without_valid_citations(self):
        retriever = Retriever(load_chunks(CARDS))
        with patch("backend.service.execute_plan", return_value=[0]), patch("backend.service.get_model") as model:
            model.return_value.generate.return_value = "Факт [9]."
            response = answer_question(retriever, SearchRequest(question="Кофеин и сон", rerank=False))
        self.assertEqual(response["status"], "unverified")
        self.assertEqual(len(response["sources"]), 1)
        self.assertEqual(response["cited"], [])

    def test_search_only(self):
        retriever = Retriever(load_chunks(CARDS))
        with patch("backend.service.ANSWER_MODE", "search"), patch("backend.service.execute_plan", return_value=[0]), patch("backend.service.get_model") as model:
            response = answer_question(retriever, SearchRequest(question="Кофеин и сон", rerank=False))
        self.assertEqual(response["status"], "retrieved")
        self.assertEqual(len(response["sources"]), 1)
        self.assertEqual(response["cited"], [])
        model.assert_not_called()

    def test_answer_with_valid_sources(self):
        retriever = Retriever(load_chunks(CARDS))
        with patch("backend.service.execute_plan", return_value=[0]), patch("backend.service.get_model") as model:
            model.return_value.generate.return_value = "В обзоре изучалось влияние кофеина на сон [1]."
            response = answer_question(retriever, SearchRequest(question="Кофеин и сон", rerank=False))
        self.assertEqual(response["status"], "answered")
        self.assertEqual(response["cited"], [1])


if __name__ == "__main__":
    unittest.main()
