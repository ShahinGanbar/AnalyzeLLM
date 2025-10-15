from __future__ import annotations

from pathlib import Path
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter

# Use modern community package imports explicitly; provide clear guidance if missing
try:
    from langchain_community.document_loaders import (
        PyPDFLoader,
        TextLoader,
        UnstructuredWordDocumentLoader,
    )
    from langchain_community.vectorstores import Chroma
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "langchain_community is required. Install with: pip install -U langchain-community"
    ) from e

import os
from app.gemini_embeddings import GeminiEmbeddings
from app.local_embeddings import LocalEmbeddings
import chromadb
from chromadb.config import Settings


def load_file(filepath: str) -> List:
    """Load a single file into LangChain Documents using appropriate loader.

    Supports PDF, DOCX, and TXT.
    """
    path = Path(filepath)
    ext = path.suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
        return loader.load()
    elif ext == ".docx":
        if 'UnstructuredWordDocumentLoader' in globals() and UnstructuredWordDocumentLoader:
            loader = UnstructuredWordDocumentLoader(str(path))
            return loader.load()
        # Fallback: raise clear error if unstructured loader is missing
        raise RuntimeError(
            "UnstructuredWordDocumentLoader not available. Ensure langchain_community and unstructured are installed."
        )
    elif ext == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
        return loader.load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def split_docs(docs: List, chunk_size: int = 1000, overlap: int = 150) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


COLLECTION_NAME = "rag_collection"


def persist_to_chroma(docs: List, persist_dir: str = "data/chroma_db") -> None:
    provider = os.getenv("EMBEDDINGS_PROVIDER", "gemini").lower()
    embeddings = GeminiEmbeddings() if provider == "gemini" else LocalEmbeddings()
    # Force local persistent client (duckdb+parquet) to avoid server/tenant issues
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    _ = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        client=client,
        collection_name=COLLECTION_NAME,
    )


