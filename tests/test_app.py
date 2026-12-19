"""Offline tests for the project's HTTP interface (no live AI credentials)."""

import unittest
from unittest.mock import Mock
from app import create_app, MAX_QUESTION_LENGTH


class MajorProjectTests(unittest.TestCase):
    def setUp(self):
        self.chain = Mock()
        self.chain.invoke.return_value = {"answer": "Synthetic test output."}
        self.factory = Mock(return_value=self.chain)
        self.client = create_app(self.factory).test_client()

    def test_home_does_not_initialize_services(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Clinical Companion", response.data)
        self.factory.assert_not_called()

    def test_valid_question_and_response(self):
        response = self.client.post("/get", data={"msg": "  Example question  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_data(as_text=True), "Synthetic test output.")
        self.assertEqual(response.mimetype, "text/plain")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.chain.invoke.assert_called_once_with({"input": "Example question"})

    def test_reuses_initialized_chain(self):
        for question in ("First", "Second"):
            self.client.post("/get", data={"msg": question})
        self.factory.assert_called_once()

    def test_blank_or_long_questions(self):
        for msg in ("", "  ", "x" * (MAX_QUESTION_LENGTH + 1)):
            with self.subTest(msg=msg):
                self.assertEqual(self.client.post("/get", data={"msg": msg}).status_code, 400)
        self.factory.assert_not_called()

    def test_oversize_and_get_rejected(self):
        self.assertEqual(self.client.get("/get").status_code, 405)
        self.assertEqual(self.client.post("/get", data={"msg": "x" * 70000}).status_code, 413)
        self.factory.assert_not_called()

    def test_service_errors_are_generic(self):
        self.chain.invoke.side_effect = RuntimeError("sensitive internal detail")
        response = self.client.post("/get", data={"msg": "Example"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"sensitive internal detail", response.data)

    def test_empty_answer_returns_error(self):
        self.chain.invoke.return_value = {"answer": " "}
        self.assertEqual(self.client.post("/get", data={"msg": "Example"}).status_code, 503)

    def test_untrusted_markup_is_not_html_response(self):
        self.chain.invoke.return_value = {"answer": "<script>unsafe</script>"}
        response = self.client.post("/get", data={"msg": "Example"})
        self.assertEqual(response.mimetype, "text/plain")

    def test_initialization_can_retry(self):
        self.factory.side_effect = [RuntimeError("offline"), self.chain]
        self.assertEqual(self.client.post("/get", data={"msg": "Example"}).status_code, 503)
        self.assertEqual(self.client.post("/get", data={"msg": "Example"}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
