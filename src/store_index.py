"""Index an authorized local PDF corpus in a named Pinecone namespace."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.config import index_name, index_namespace, require_env
from src.helper import (
    EMBEDDING_DIMENSION,
    download_embeddings,
    filter_to_minimal_docs,
    load_pdf_files,
    text_split,
)


def prepare_chunks(documents):
    """Chunk pages, retain provenance, and derive stable IDs for identical data."""
    unique = {}
    for chunk in text_split(filter_to_minimal_docs(documents)):
        if not chunk.page_content.strip():
            continue
        source = chunk.metadata.get("source")
        if isinstance(source, str):
            chunk.metadata["source"] = PurePosixPath(source.replace("\\", "/")).name
        identity = json.dumps(
            [chunk.metadata.get("source"), chunk.metadata.get("page"), chunk.page_content],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        unique[chunk_id] = chunk
    if not unique:
        raise ValueError("No non-empty PDF text was found.")
    return list(unique.values()), list(unique)


def index_chunks(pc, chunks, ids, *, name, namespace, embedding_factory=download_embeddings):
    """Upsert into an explicit namespace; never delete existing vectors."""
    if not namespace or not namespace.strip():
        raise ValueError("Set PINECONE_NAMESPACE to a dedicated ingestion namespace.")
    if not chunks or len(chunks) != len(ids):
        raise ValueError("Expected non-empty chunks and one ID per chunk.")
    if not pc.has_index(name):
        pc.create_index(
            name=name,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            timeout=60,
        )

    description = pc.describe_index(name)
    if description.dimension != EMBEDDING_DIMENSION or description.metric != "cosine":
        raise ValueError("The Pinecone index must use 384-dimensional cosine vectors.")

    return PineconeVectorStore.from_documents(
        documents=chunks,
        ids=ids,
        index_name=name,
        namespace=namespace,
        embedding=embedding_factory(),
        async_req=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Directory holding PDFs you have rights to use.")
    args = parser.parse_args()
    if not args.data_dir.is_dir() or not any(args.data_dir.glob("*.pdf")):
        parser.error("The data directory must contain at least one PDF.")
    credentials = require_env("PINECONE_API_KEY", "PINECONE_NAMESPACE")
    chunks, ids = prepare_chunks(load_pdf_files(str(args.data_dir)))
    pc = Pinecone(api_key=credentials["PINECONE_API_KEY"])
    index_chunks(pc, chunks, ids, name=index_name(), namespace=index_namespace())
    print(f"Upserted {len(chunks)} unique text chunks.")


if __name__ == "__main__":
    main()
