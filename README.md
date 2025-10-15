<<<<<<< HEAD
# AnalyzeLLM
=======
# StudyRAG – Streamlit + LangChain + Gemini (RAG)

A minimal RAG app that lets you upload PDF/DOCX/TXT files, indexes them into a local Chroma vector store, and ask questions via Gemini. Built with Streamlit and containerized with Docker. Can be deployed to AWS (ECR + App Runner/ECS).

## Features
- Upload multiple documents (PDF, DOCX, TXT)
- Split with `RecursiveCharacterTextSplitter`
- Embeddings options:
  - Gemini embeddings (`models/embedding-001`) via `google-generativeai`
  - Local embeddings via `sentence-transformers` (fallback; avoids API quotas)
- LLM options:
  - Gemini models (default: `gemini-2.0-flash`; selectable in the UI)
- Persistent local vector DB (`data/chroma_db/`) using Chroma

## Project Structure
```
app/
  ingestion.py        # Load, split, and persist embeddings to Chroma
  utils.py            # Load vector DB and build RetrievalQA chain
  streamlit_app.py    # Streamlit UI
  gemini_llm.py       # LangChain-compatible Gemini LLM wrapper
  gemini_embeddings.py# Gemini embeddings via google-generativeai
  local_embeddings.py # Local sentence-transformers embeddings
.data/
  chroma_db/          # Local Chroma persistence (gitignored)
```

## Prerequisites
- Python 3.11+
- A Gemini API key
- Optional: Docker

## Setup (Local)
1. Create `.env` in repo root:
```
GOOGLE_API_KEY=your_gemini_api_key_here
# Optional overrides
# GEMINI_MODEL=gemini-2.0-flash
# EMBEDDINGS_PROVIDER=gemini   # or "local"
```
2. Install dependencies:
```
python -m venv venv
# Windows PowerShell
./venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```
streamlit run app/streamlit_app.py
```
- Open `http://localhost:8501`
- In the sidebar:
  - Ensure `GOOGLE_API_KEY` loaded (warning if missing)
  - Choose Embeddings Provider: `gemini` or `local`
  - Choose Gemini Model (e.g., `gemini-2.0-flash`)
- Upload files → Process Documents → Ask questions

If you hit Gemini quota on embeddings, switch Embeddings Provider to `local` and reprocess.

## Docker
Build and run:
```
docker build -t gemini-rag-app .
# Windows PowerShell passes env
docker run -p 8501:8501 -e GOOGLE_API_KEY=$Env:GOOGLE_API_KEY gemini-rag-app
```
Visit `http://localhost:8501`.

## AWS Deployment (High-level)
1. Build and push image to ECR
2. Deploy via App Runner or ECS Fargate
3. Configure environment variables:
   - `GOOGLE_API_KEY`
   - Optional: `GEMINI_MODEL`, `EMBEDDINGS_PROVIDER`
4. Expose port 8501

Tip: Mount a persistent volume for `data/chroma_db/` if you want embeddings to survive service restarts.

## Troubleshooting
- Missing `langchain_community`: `pip install -r requirements.txt` (kept in reqs)
- No API key found: ensure `.env` exists or set `$Env:GOOGLE_API_KEY`
- Quota errors (429): switch to `local` embeddings in sidebar
- Model 404: pick a model your account supports in the sidebar or set `GEMINI_MODEL`
- Chroma tenant error: we use local `PersistentClient` to avoid server mode

## Security
- `.env` and `data/chroma_db/` are gitignored
- Do not commit API keys or database files
>>>>>>> 0c93d36 (first)
