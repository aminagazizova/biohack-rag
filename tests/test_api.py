import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.ingestion import parse_pubmed_xml
from backend.main import app


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_static_and_corpus(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/app.js").status_code, 200)
        corpus = self.client.get("/api/corpus").json()
        self.assertGreater(corpus["chunks"], 0)

    def test_validation(self):
        response = self.client.post("/api/ask", json={"question": "Сон", "method": "bad"})
        self.assertEqual(response.status_code, 422)

    def test_scope(self):
        response = self.client.post("/api/ask", json={"question": "Какую дозу магния принимать?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "scope")

    def test_answer_errors(self):
        with patch("backend.main.answer_question", side_effect=ValueError("test")):
            with self.assertLogs("backend.main", level="ERROR"):
                response = self.client.post("/api/ask", json={"question": "Кофеин и сон"})
        self.assertEqual(response.status_code, 503)

    def test_pubmed_xml(self):
        xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
        <Article><ArticleTitle>Study</ArticleTitle>
        <Abstract><AbstractText Label="RESULTS">Results.</AbstractText></Abstract>
        <Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue>
        <Title>Journal</Title></Journal>
        <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType>
        </PublicationTypeList></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
        article = parse_pubmed_xml(xml)[0]
        self.assertEqual(article["pmid"], "123")
        self.assertEqual(article["year"], 2020)
        self.assertEqual(article["abstract"], "RESULTS: Results.")


if __name__ == "__main__":
    unittest.main()
