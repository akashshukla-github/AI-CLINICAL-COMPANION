import os
import unittest
from unittest.mock import Mock, patch

from app import MAX_QUESTION_LENGTH, create_app


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.chain = Mock()
        self.chain.invoke.return_value = {"answer": "Example educational answer."}
        self.factory = Mock(return_value=self.chain)
        self.client = create_app(self.factory).test_client()

    def test_home_does_not_initialize_external_services(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Clinical Companion", response.data)
        self.factory.assert_not_called()

    def test_valid_question(self):
        response = self.client.post("/get", data={"msg": "  Test question?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"answer": "Example educational answer.", "sources": []})
        self.assertEqual(response.mimetype, "application/json")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.chain.invoke.assert_called_once_with({"input": "Test question?"})

    def test_sources_are_returned(self):
        sources = [{"document": "reference.pdf", "page": 2}]
        self.chain.invoke.return_value = {"answer": "Example", "sources": sources}
        response = self.client.post("/get", data={"msg": "Question"})
        self.assertEqual(response.get_json()["sources"], sources)

    def test_chain_is_reused(self):
        self.client.post("/get", data={"msg": "First question"})
        self.client.post("/get", data={"msg": "Second question"})
        self.factory.assert_called_once()
        self.assertEqual(self.chain.invoke.call_count, 2)

    def test_missing_or_blank_question(self):
        for data in ({}, {"msg": "   "}):
            with self.subTest(data=data):
                self.assertEqual(self.client.post("/get", data=data).status_code, 400)
        self.factory.assert_not_called()

    def test_overlong_question(self):
        response = self.client.post("/get", data={"msg": "x" * (MAX_QUESTION_LENGTH + 1)})
        self.assertEqual(response.status_code, 400)
        self.factory.assert_not_called()

    def test_oversized_request(self):
        response = self.client.post("/get", data={"msg": "x" * 70000})
        self.assertEqual(response.status_code, 413)
        self.factory.assert_not_called()

    def test_only_post_is_allowed(self):
        self.assertEqual(self.client.get("/get").status_code, 405)
        self.factory.assert_not_called()

    def test_upstream_failure_is_generic_and_does_not_expose_secret(self):
        self.chain.invoke.side_effect = RuntimeError("private query and secret")
        response = self.client.post("/get", data={"msg": "Question"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"secret", response.data)
        self.assertNotIn(b"private query", response.data)

    def test_empty_model_answer_is_rejected(self):
        self.chain.invoke.return_value = {"answer": ""}
        self.assertEqual(self.client.post("/get", data={"msg": "Question"}).status_code, 503)

    def test_initialization_failure_can_retry(self):
        self.factory.side_effect = [RuntimeError("offline"), self.chain]
        self.assertEqual(self.client.post("/get", data={"msg": "Question"}).status_code, 503)
        self.assertEqual(self.client.post("/get", data={"msg": "Question"}).status_code, 200)
        self.assertEqual(self.factory.call_count, 2)

    def test_llm_output_is_serialized_as_json(self):
        self.chain.invoke.return_value = {"answer": "<script>alert(1)</script>"}
        response = self.client.post("/get", data={"msg": "Question"})
        self.assertEqual(response.get_json()["answer"], "<script>alert(1)</script>")
        self.assertEqual(response.mimetype, "application/json")


class ConfigTests(unittest.TestCase):
    def test_missing_config_fails_before_external_imports(self):
        from src.config import ConfigurationError
        from src.qa import build_rag_chain

        with patch.dict(os.environ, {}, clear=True), patch("src.config.load_dotenv"):
            with self.assertRaisesRegex(ConfigurationError, "PINECONE_API_KEY, HF_TOKEN"):
                build_rag_chain()


if __name__ == "__main__":
    unittest.main()
