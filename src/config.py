"""Shared configuration for retrieval and indexing."""

import os

from dotenv import load_dotenv

DEFAULT_INDEX_NAME = "medical-chatbot"
DEFAULT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"


class ConfigurationError(RuntimeError):
    """Raised when a required setting is missing."""


def require_env(*names: str) -> dict[str, str]:
    """Read required credentials without exposing their values."""
    load_dotenv()
    values = {name: os.getenv(name, "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ConfigurationError("Missing environment variables: " + ", ".join(missing))
    return values


def index_name() -> str:
    return os.getenv("PINECONE_INDEX_NAME", "").strip() or DEFAULT_INDEX_NAME


def model_id() -> str:
    return os.getenv("HF_MODEL_ID", "").strip() or DEFAULT_MODEL_ID


def index_namespace() -> str | None:
    """An unset namespace retains compatibility with the original index."""
    return os.getenv("PINECONE_NAMESPACE", "").strip() or None
