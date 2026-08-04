# ⚖️ AI Legal Document Analyzer

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-484sclfah4kwylhzsqpvcx.streamlit.app

Helps lawyers summarize documents, extract clauses (risks / obligations),
run semantic search across a document set, and get explainable answers
(with cited source passages) to natural-language questions.

## Key Features

- **Clause extraction** — pulls out Obligations, Risk Clauses (indemnification,
  liability caps, auto-renewal, non-compete, etc.), and Key Dates/Deadlines
  from any uploaded contract
- **Semantic search across documents** — all uploaded contracts are indexed
  together, searchable as one knowledge base
- **Explainable answers** — every Q&A response includes a short reasoning
  section plus the exact source passages (with filename and page number) it
  drew from

## Tech stack

| Component        | Choice                                                        |
|-------------------|-------------------------------------------------------------------|
| LLM               | Llama 3 via [Ollama](https://ollama.com) (runs locally)             |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                              |
| Vector DB         | [Pinecone](https://www.pinecone.io/)                                  |
| Framework         | LangChain                                                             |
| PDF/DOCX loaders  | PyPDFLoader, UnstructuredWordDocumentLoader                          |
| UI                | Streamlit                                                              |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a free Pinecone API key
Sign up at [pinecone.io](https://www.pinecone.io/) and create an API key.

### 3. Install and start Ollama
```bash
ollama serve            # in a separate terminal, keep it running
ollama pull llama3       # one-time download
```

### 4. Run the app
```bash
streamlit run legal_document_analyzer_app.py
```

### 5. Ingest documents and use the app
- Paste your Pinecone API key into the sidebar (pre-fills from the
  `PINECONE_API_KEY` environment variable if set).
- Upload one or more contracts (`.pdf`, `.docx`, `.txt`).
- Click **Ingest documents**.
- Use the **Ask & Search** tab for conversational Q&A with source citations,
  or the **Clause & Risk Extraction** tab to pull out obligations, risk
  clauses, and key dates from a specific document.

## Environment variables

| Variable           | Default    | Purpose                                          |
|----------------------|--------------|-------------------------------------------------------|
| `PINECONE_API_KEY`  | *(unset)*  | Pre-fills the Pinecone API key field in the sidebar     |

## Notes / Known Issues

- **Ollama must be running** (`ollama serve`) before you click **Ingest
  documents**, since that step also initializes the LLM connection.
- **Windows + NVIDIA GPU users**: if Ollama crashes with a CUDA-related
  error (e.g. `exit status 0xc0000409`), force CPU-only mode:
  ```
  setx OLLAMA_LLM_LIBRARY cpu
  ```
  then restart Ollama and try again.
- Re-ingesting adds to the existing Pinecone index; use the Pinecone
  dashboard to delete/reset the index if you want to start fresh.
- Very long documents are processed in chunks during clause extraction, so
  results appear as multiple "Section X of Y" panels rather than one block.
- Sample test documents (an NDA, a SaaS agreement, and an employment
  contract, each in `.txt`/`.docx`/`.pdf`) are available if you need
  something to test with.
