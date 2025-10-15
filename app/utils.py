from __future__ import annotations

import os
from typing import Any

try:
    from langchain_community.vectorstores import Chroma
except Exception:  # pragma: no cover
    from langchain.vectorstores import Chroma  # type: ignore

from langchain.chains import RetrievalQA
from app.gemini_embeddings import GeminiEmbeddings
from app.local_embeddings import LocalEmbeddings
from app.gemini_llm import GeminiLLM
import chromadb
from chromadb.config import Settings
from app.ingestion import COLLECTION_NAME

from app.gemini_llm import GeminiLLM


def load_vectordb(persist_dir: str = "data/chroma_db") -> Chroma:
    provider = os.getenv("EMBEDDINGS_PROVIDER", "gemini").lower()
    embeddings = GeminiEmbeddings() if provider == "gemini" else LocalEmbeddings()
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    vectordb = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    return vectordb


def make_qa_chain(vectordb: Chroma) -> Any:
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    # Use model selection from env (set by UI) or wrapper defaults
    llm = GeminiLLM()
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    return chain


