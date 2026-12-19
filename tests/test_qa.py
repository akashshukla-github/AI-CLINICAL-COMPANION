import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.qa import NO_EVIDENCE_ANSWER, RetrievalQA, collect_sources


def document(text, **metadata):
    return SimpleNamespace(page_content=text, metadata=metadata)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Mock()
        self.generator = Mock(return_value=None)
        self.generator.invoke.return_value = "Educational answer."
        self.qa = RetrievalQA(self.retriever, self.generator)

    def test_empty_retrieval_does_not_call_model(self):
        self.retriever.invoke.return_value = []
        result = self.qa.invoke({"input": "Question"})
        self.assertEqual(result, {"answer": NO_EVIDENCE_ANSWER, "sources": []})
        self.generator.invoke.assert_not_called()

    def test_whitespace_context_does_not_call_model(self):
        self.retriever.invoke.return_value = [document("  ")]
        self.assertEqual(self.qa.invoke({"input": "Question"})["answer"], NO_EVIDENCE_ANSWER)
        self.generator.invoke.assert_not_called()

    def test_documents_are_passed_to_generator_and_sources_returned(self):
        docs = [document("Reference excerpt", source="/private/books/reference.pdf", page=0)]
        self.retriever.invoke.return_value = docs
        result = self.qa.invoke({"input": "Question"})
        self.retriever.invoke.assert_called_once_with("Question")
        self.generator.invoke.assert_called_once_with({"input": "Question", "context": docs})
        self.assertEqual(result, {
            "answer": "Educational answer.",
            "sources": [{"document": "reference.pdf", "page": 1}],
        })

    def test_blank_document_is_excluded(self):
        good = document("Text", source="book.pdf", page=3)
        self.retriever.invoke.return_value = [document(" "), good]
        self.qa.invoke({"input": "Question"})
        self.generator.invoke.assert_called_once_with({"input": "Question", "context": [good]})

    def test_retrieval_failure_does_not_call_model(self):
        self.retriever.invoke.side_effect = RuntimeError("Offline")
        with self.assertRaises(RuntimeError):
            self.qa.invoke({"input": "Question"})
        self.generator.invoke.assert_not_called()

    def test_sources_dedupe_and_legacy_metadata(self):
        docs = [
            document("Text", source="/private/book.pdf", page=0),
            document("Other", source="/private/book.pdf", page=0),
            document("Legacy", source=r"C:\private\legacy.pdf"),
            document("Unknown"),
            document("Other page", source="/private/book.pdf", page=2),
        ]
        self.assertEqual(collect_sources(docs), [
            {"document": "book.pdf", "page": 1},
            {"document": "legacy.pdf", "page": None},
            {"document": "book.pdf", "page": 3},
        ])

    def test_whole_number_float_page_metadata_is_supported(self):
        docs = [document("Text", source="book.pdf", page=2.0)]
        self.assertEqual(collect_sources(docs), [{"document": "book.pdf", "page": 3}])

    def test_invalid_page_metadata_is_not_invented(self):
        docs = [document("Text", source="book.pdf", page=-2)]
        self.assertEqual(collect_sources(docs), [{"document": "book.pdf", "page": None}])


if __name__ == "__main__":
    unittest.main()
