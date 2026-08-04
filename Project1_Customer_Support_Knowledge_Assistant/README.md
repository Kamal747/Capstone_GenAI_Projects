# 💬 Intelligent Customer Support Knowledge Assistant

🌐 Live Demo

🔗 https://capstonegenaiprojects-gggyjefeonqwf2ae7lqnyz.streamlit.app

A RAG-based chatbot that answers customer queries using an internal
knowledge base — FAQs, manuals, and support tickets — with context-aware
answers and multi-turn conversation memory.

## Key Features

- Upload FAQs, manuals, and tickets (PDF, DOCX, CSV, TXT, MD)
- Context-aware answers using Retrieval-Augmented Generation (RAG)
- Multi-turn conversation memory (follow-up questions work naturally)
- Source attribution — every answer shows which uploaded document it came from

## Tech stack

| Component        | Choice                                                        |
|-------------------|-------------------------------------------------------------------|
| LLM               | Llama 3 via [Ollama](https://ollama.com) (runs locally)             |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                              |
| Vector DB         | [Pinecone](https://www.pinecone.io/)                                  |
| Framework         | LangChain                                                             |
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
streamlit run app.py
```

### 5. Ingest documents and chat
- Paste your Pinecone API key into the sidebar (it will pre-fill if the
  `PINECONE_API_KEY` environment variable is set).
- Upload one or more FAQ/manual/ticket files (`.txt`, `.md`, `.pdf`, `.csv`, `.docx`).
- Click **Ingest documents**.
- Start asking questions — follow-up questions use conversation memory
  automatically.

## Environment variables

| Variable           | Default    | Purpose                                  |
|----------------------|--------------|----------------------------------------------|
| `PINECONE_API_KEY`  | *(unset)*  | Pre-fills the Pinecone API key field in the sidebar |

## Notes / Known Issues

- **Ollama must be running** (`ollama serve`) before you click **Ingest
  documents**, since that step also initializes the LLM connection. If
  Ollama isn't reachable, you'll see a connection error at query time.
- **Windows + NVIDIA GPU users**: if Ollama crashes with a CUDA-related
  error (e.g. `exit status 0xc0000409`), force CPU-only mode:
  ```
  setx OLLAMA_LLM_LIBRARY cpu
  ```
  then restart Ollama and try again.
- Re-ingesting adds to the existing Pinecone index; use the Pinecone
  dashboard to delete/reset the index if you want to start fresh.
- Supported file types: `.txt`, `.md`, `.pdf`, `.csv`, `.docx`.
