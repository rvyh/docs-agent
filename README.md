# Resume Document Q&A Agent (Agentic RAG)

An intelligent document question-answering agent built with **LangGraph**, **Docling**, **PostgreSQL (`pgvector`)**, **Google Gemini**, and **FastAPI**. It parses PDF resumes into structured Markdown, stores semantic embeddings in PostgreSQL, and uses a self-correcting agentic workflow to retrieve, grade, rewrite queries, and generate strictly grounded, cited answers through a streaming web UI.

---

## Architecture

The project is split into an offline ingestion pipeline and an online cyclic agentic RAG workflow:

### 1. Document Ingestion Pipeline (`ingest.py`)
1. **PDF Parsing:** Uses IBM's **Docling** to extract text, headers, and tables locally from PDF files into structured Markdown.
2. **Semantic Chunking:** Splits Markdown content along header boundaries (`H1`, `H2`, `H3`) while preserving header context (`strip_headers=False`) and normalizing chunk sizes with `RecursiveCharacterTextSplitter`.
3. **Vector Storage:** Generates 768-dimensional embeddings via Google's `gemini-embedding-001` model and stores chunks, metadata, and vectors in **PostgreSQL (`pgvector`)** indexed with HNSW.

### 2. Agentic RAG Workflow (`graph.py` & `server.py`)
```text
[User Question]
       │
       ▼
  ┌──────────┐
  │ Retrieve │ ◄───────────────────────┐
  └────┬─────┘                         │
       │ (Top 5 cosine similarity)     │
       ▼                               │
┌─────────────────┐                    │
│ Grade Documents │                    │
└────┬───────┬────┘                    │
     │       │ (0 relevant & < 2 tries)│
     │       └──────► ┌───────────────┐│
     │                │ Rewrite Query ├┘
     │                └───────────────┘
     │ (Relevant docs found OR max retries)
     ▼
┌──────────┐
│ Generate │ ──► Cited Answer streamed via FastAPI SSE
└──────────┘
```

* **Retrieve:** Queries `pgvector` for the top 5 closest chunks using cosine distance (`<=>`).
* **Grade Documents:** Uses structured LLM output (`gemini-3.5-flash-lite`) to filter out irrelevant chunks before generation.
* **Rewrite Query:** If no retrieved chunks pass grading, rewrites the query using synonyms/broader terminology and retries retrieval (up to 2 attempts).
* **Generate:** Produces a response strictly grounded in the validated chunks with inline source and section citations.
* **Web UI (`server.py` + `index.html`):** Streams real-time node execution status updates via Server-Sent Events (SSE).

---

## Project Structure

```text
docs-agent/
├── data/               # Place PDF resumes here
├── ingest.py           # Parses PDFs with Docling and stores embeddings in pgvector
├── graph.py            # LangGraph state machine (retrieve, grade, rewrite, generate)
├── server.py           # FastAPI backend with SSE streaming endpoint
├── index.html          # Single-file chat UI with live agent status updates
├── requirements.txt    # Python dependencies
├── .env.example        # Template for environment variables
└── .env                # Local environment variables (gitignored)
```

---

## Prerequisites

* **Python 3.11+** (Conda or `venv`)
* **PostgreSQL 15+** with the **`pgvector`** extension installed
* **Google Gemini API Key** from Google AI Studio

---

## Setup & Installation

### 1. Create Environment & Install Dependencies
```bash
conda create -n docs-agent python=3.11 -y
conda activate docs-agent

pip install -r requirements.txt
```

### 2. Initialize PostgreSQL Database
Connect to your PostgreSQL instance and run:
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE document_chunks (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    metadata JSONB,
    embedding VECTOR(768)
);

CREATE INDEX ON document_chunks USING hnsw (embedding vector_cosine_ops);
```

### 3. Configure Environment Variables
Copy the example environment file and fill in your credentials:
```bash
cp .env.example .env
```

`.env` content:
```env
GOOGLE_API_KEY="your_gemini_api_key_here"

DB_HOST=localhost
DB_PORT=5432
DB_NAME='your_database_name'
DB_USER='your_database_user'
DB_PASSWORD='your_database_password'
```
*(Tip: Wrapping `DB_PASSWORD` in single quotes `'...'` ensures special characters like `@`, `"`, or `?` are read literally without needing URL-encoding.)*

---

## Running the Project

### Step 1: Ingest a PDF Resume
Place your PDF inside the `data/` directory (e.g., `data/ejemplo.pdf`), update the filename in `ingest.py` if needed, and run:
```bash
python ingest.py
```
*(The first run will download Docling's local layout and table-detection models.)*

### Step 2: Start the Web UI & API Server
```bash
uvicorn server:api --reload --port 8000
```
* **Chat Web UI:** Open `http://localhost:8000` in your browser.
* **Interactive API Docs:** Open `http://localhost:8000/docs`.

*(Optional)* To test the agent directly in the terminal without the web server:
```bash
python graph.py
```
