import os
import sys
import tempfile
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on sys.path so `app.*` imports work when executed via Streamlit
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables from .env at project root
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

from app.ingestion import load_file, split_docs, persist_to_chroma
from app.utils import load_vectordb, make_qa_chain


APP_TITLE = "Gemini RAG on Your Documents"
PERSIST_DIR = "data/chroma_db"


def ensure_persist_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_uploaded_files(uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> List[str]:
    saved_paths: List[str] = []
    temp_root = Path(tempfile.mkdtemp(prefix="uploads_"))
    for uf in uploaded_files:
        ext = Path(uf.name).suffix.lower()
        filename = Path(uf.name).name
        dest = temp_root / filename
        with open(dest, "wb") as f:
            f.write(uf.getbuffer())
        saved_paths.append(str(dest))
    return saved_paths


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🔎", layout="wide")
    st.title(APP_TITLE)
    st.caption("Upload PDF/DOCX/TXT files, index with Gemini embeddings, and ask questions.")

    ensure_persist_dir(PERSIST_DIR)

    if "qa_chain" not in st.session_state:
        st.session_state["qa_chain"] = None
    if "vectordb" not in st.session_state:
        st.session_state["vectordb"] = None

    with st.sidebar:
        st.header("Configuration")
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key:
            st.warning("GOOGLE_API_KEY is not set. Set it in your environment or .env file.")

        provider = st.selectbox(
            "Embeddings Provider",
            options=["gemini", "local"],
            help="Use local embeddings to avoid Gemini quota.",
            index=0,
        )
        # Store preference for ingestion/utils
        os.environ["EMBEDDINGS_PROVIDER"] = provider

        model_choice = st.selectbox(
            "Gemini Model",
            options=[
                "gemini-2.0-flash",
                "gemini-1.5-flash-001",
                "gemini-1.5-flash",
                "gemini-1.0-pro",
                "gemini-1.5-pro",
                "gemini-1.5-pro-001",
            ],
            index=0,
            help="Pick a model your account supports.",
        )
        os.environ["GEMINI_MODEL"] = model_choice

        st.markdown("""
        - Files are embedded with `models/embedding-001`
        - LLM: `gemini-1.5-pro`
        - Vector DB: Chroma (persisted locally)
        """)

    uploaded_files = st.file_uploader(
        "Upload documents (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        process_clicked = st.button("Process Documents", type="primary", use_container_width=True)

    with col2:
        question = st.text_input("Ask a question about your documents:", placeholder="e.g., Summarize the main points")
        ask_clicked = st.button("Get Answer", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.error("Please upload at least one file.")
        else:
            with st.spinner("Saving and reading files..."):
                saved_paths = save_uploaded_files(uploaded_files)

            all_docs = []
            progress = st.progress(0)
            for i, path in enumerate(saved_paths, start=1):
                with st.spinner(f"Loading {Path(path).name}..."):
                    try:
                        docs = load_file(path)
                        all_docs.extend(docs)
                    except Exception as e:
                        st.error(f"Failed to load {Path(path).name}: {e}")
                progress.progress(int(i * 100 / max(1, len(saved_paths))))

            if not all_docs:
                st.warning("No content loaded from the provided files.")
            else:
                with st.spinner("Splitting documents into chunks..."):
                    chunked_docs = split_docs(all_docs)

                with st.spinner("Embedding and persisting to Chroma... This may take a moment."):
                    try:
                        persist_to_chroma(chunked_docs, persist_dir=PERSIST_DIR)
                        st.success("Indexed documents into Chroma DB.")
                    except Exception as e:
                        st.error(f"Failed to persist to Chroma: {e}")
                        return

                with st.spinner("Loading vector DB and creating QA chain..."):
                    vectordb = load_vectordb(PERSIST_DIR)
                    qa_chain = make_qa_chain(vectordb)
                    st.session_state["vectordb"] = vectordb
                    st.session_state["qa_chain"] = qa_chain
                st.success("Ready to answer questions.")

    if ask_clicked:
        if not question.strip():
            st.error("Please enter a question.")
        else:
            qa_chain = st.session_state.get("qa_chain")
            if qa_chain is None:
                # Try to load an existing DB and init chain lazily
                try:
                    vectordb = load_vectordb(PERSIST_DIR)
                    qa_chain = make_qa_chain(vectordb)
                    st.session_state["vectordb"] = vectordb
                    st.session_state["qa_chain"] = qa_chain
                except Exception:
                    st.error("No index available. Please process documents first.")
                    return

            with st.spinner("Thinking with Gemini..."):
                try:
                    result = qa_chain({"query": question})
                except Exception as e:
                    st.error(f"LLM error: {e}")
                    return

            answer = result.get("result") or result.get("answer") or ""
            st.markdown("### Answer")
            st.write(answer)

            sources = result.get("source_documents") or []
            if sources:
                st.markdown("### Sources")
                for i, doc in enumerate(sources, start=1):
                    metadata = doc.metadata if hasattr(doc, "metadata") else {}
                    source = metadata.get("source") or metadata.get("file_path") or "Unknown"
                    page = metadata.get("page")
                    label = f"{source}"
                    if page is not None:
                        label += f" (page {page})"
                    with st.expander(f"Source {i}: {label}"):
                        st.write(doc.page_content[:2000] + ("..." if len(doc.page_content) > 2000 else ""))


if __name__ == "__main__":
    main()


