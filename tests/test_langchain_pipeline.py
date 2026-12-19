"""Offline integration tests using real LangChain documents and runnable chains."""

import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.helper import filter_to_minimal_docs, text_split
from src.qa import build_rag_chain


class PipelineTests(unittest.TestCase):
    def test_chunking_preserves_page_and_source(self):
        original = Document(
            page_content="Example reference text. " * 90,
            metadata={"source": "example.pdf", "page": 5, "irrelevant": "drop"},
        )
        chunks = text_split(filter_to_minimal_docs([original]))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 500 for chunk in chunks))
        self.assertTrue(all(chunk.metadata == {"source": "example.pdf", "page": 5} for chunk in chunks))

    def test_real_prompt_and_chain_with_fake_external_services(self):
        seen = []
        docs = [Document(page_content="Offline example reference.", metadata={"source": "example.pdf", "page": 0})]
        store = Mock()
        store.as_retriever.return_value.invoke.return_value = docs

        def fake_model(prompt):
            seen.extend(prompt.to_messages())
            return AIMessage(content="Offline example answer.")

        with (
            patch("src.qa.require_env", return_value={"PINECONE_API_KEY": "mock", "HF_TOKEN": "mock"}),
            patch("src.helper.download_embeddings", return_value=Mock()),
            patch("langchain_pinecone.PineconeVectorStore.from_existing_index", return_value=store),
            patch("langchain_huggingface.HuggingFaceEndpoint"),
            patch("langchain_huggingface.ChatHuggingFace", return_value=RunnableLambda(fake_model)),
        ):
            result = build_rag_chain().invoke({"input": "Offline test question"})
        self.assertEqual(result, {
            "answer": "Offline example answer.",
            "sources": [{"document": "example.pdf", "page": 1}],
        })
        store.as_retriever.assert_called_once_with(search_type="similarity", search_kwargs={"k": 3})
        self.assertEqual(seen[0].type, "system")
        self.assertIn("Do not fabricate", seen[0].content)
        self.assertNotIn("Offline example reference.", seen[0].content)
        self.assertIn("Offline example reference.", seen[1].content)
        self.assertIn("Offline test question", seen[1].content)


if __name__ == "__main__":
    unittest.main()
