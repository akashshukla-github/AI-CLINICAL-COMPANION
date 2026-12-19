import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from src.store_index import index_chunks, prepare_chunks


class IndexingTests(unittest.TestCase):
    def test_stable_ids_metadata_and_deduplication(self):
        doc = Document(page_content="Example reference.", metadata={"source": "/private/book.pdf", "page": 4})
        chunks, ids = prepare_chunks([doc, doc])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata, {"source": "book.pdf", "page": 4})
        new_doc = Document(page_content=doc.page_content, metadata={"source": "/different/book.pdf", "page": 4})
        self.assertEqual(prepare_chunks([new_doc])[1], ids)
        self.assertNotEqual(prepare_chunks([Document(page_content="Changed text.", metadata=doc.metadata)])[1], ids)

    def test_empty_corpus_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No non-empty"):
            prepare_chunks([Document(page_content="   ")])

    def test_default_namespace_is_not_written(self):
        pc = Mock()
        with self.assertRaisesRegex(ValueError, "dedicated ingestion namespace"):
            index_chunks(pc, [Document(page_content="text")], ["id"], name="example", namespace=None)
        self.assertEqual(pc.mock_calls, [])

    def test_incompatible_index_is_not_written(self):
        pc = Mock()
        pc.has_index.return_value = True
        pc.describe_index.return_value.dimension = 1536
        pc.describe_index.return_value.metric = "cosine"
        with patch("src.store_index.PineconeVectorStore.from_documents") as upsert:
            with self.assertRaisesRegex(ValueError, "384-dimensional"):
                index_chunks(pc, [Document(page_content="text")], ["id"], name="example", namespace="v2")
        upsert.assert_not_called()

    def test_upsert_uses_explicit_namespace_and_ids(self):
        pc = Mock()
        pc.has_index.return_value = False
        pc.describe_index.return_value.dimension = 384
        pc.describe_index.return_value.metric = "cosine"
        chunks = [Document(page_content="text")]
        embedding = Mock()
        with patch("src.store_index.PineconeVectorStore.from_documents") as upsert:
            index_chunks(pc, chunks, ["id"], name="example", namespace="v2",
                         embedding_factory=Mock(return_value=embedding))
        pc.create_index.assert_called_once()
        self.assertEqual(pc.create_index.call_args.kwargs["dimension"], 384)
        upsert.assert_called_once_with(
            documents=chunks, ids=["id"], index_name="example",
            namespace="v2", embedding=embedding, async_req=False,
        )


if __name__ == "__main__":
    unittest.main()
