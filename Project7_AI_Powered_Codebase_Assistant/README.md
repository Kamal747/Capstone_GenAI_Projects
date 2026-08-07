# 🧑‍💻 Project 7: AI-Powered Codebase Assistant

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-wluk8bnqy8tpfquhbzai24.streamlit.app

Helps developers understand large repositories through code-aware RAG:
semantic Q&A grounded in the actual codebase, precise function-level
search, and debug suggestions grounded in the relevant code rather than
generic advice.

## Key Features

1. **Code-aware ingestion** — files are split using **language-aware
   chunking** (LangChain's per-language splitters for Python, JS/TS, Java,
   Go, C/C++, C#, PHP, Ruby, HTML, Markdown) instead of naive fixed-size
   text splitting, so chunks tend to align with function/class boundaries.
2. **Function-level search** — a dedicated search tab returns ranked code
   snippets with **file name and approximate starting line number** — pure
   retrieval, no LLM paraphrasing, so you jump straight to the real code.
3. **Code summarization** — a Codebase Overview tab generates a concise
   one-line LLM summary per ingested file, plus a language breakdown chart.
4. **Debug Assistant** — paste an error/traceback; the assistant retrieves
   related code from the ingested repo via RAG and grounds its suggested
   causes/fixes in what it actually finds in your code.
5. **Local vector store (FAISS)** — codebases are often proprietary, so
   embeddings stay local instead of being pushed to a cloud vector DB.

## Architecture

```
Upload source files (.py, .js, .ts, .java, .go, .cpp, .cs, .php, .rb, .html, .md, ...)
        │
        ▼
Language-aware chunking (per-file-extension splitter)
        │
        ▼
Embedding (sentence-transformers) → FAISS (local, in-session)
        │
        ├──► 💬 Ask the Codebase — RAG chat grounded in retrieved code
        │
        ├──► 🔍 Function Search — raw ranked snippets, file + line, no LLM
        │
        ├──► 🐛 Debug Assistant — paste error → retrieve related code →
        │      LLM suggests grounded causes/fixes
        │
        └──► 📊 Codebase Overview — language breakdown + per-file LLM summaries
```

## Tech stack

| Component        | Choice                                                       |
|-------------------|-----------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)   |
| Vector store      | FAISS (local, in-session)                                        |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                            |
| Chunking          | LangChain language-aware splitters (`RecursiveCharacterTextSplitter.from_language`) |
| UI                | Streamlit                                                          |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a free Groq API key
Sign up at [console.groq.com/keys](https://console.groq.com/keys).

### 3. Run the app
```bash
streamlit run project7.py
```

### 4. Ingest a codebase
Paste your Groq API key into the sidebar, upload source files (most
browsers let you select every file in a folder at once via the file
picker), and click **Ingest Codebase**.

### 5. Use the four tabs
- **💬 Ask the Codebase** — ask natural questions like "How does
  authentication work?" or "What does function X do?"
- **🔍 Function Search** — search for a function/class/concept by name and
  get exact code snippets with file + line number, no LLM involved.
- **🐛 Debug Assistant** — paste an error or traceback; get a diagnosis
  grounded in the actual retrieved code, plus the snippets used shown for
  transparency.
- **📊 Codebase Overview** — see a language breakdown chart and generate a
  one-line summary per ingested file.

## Environment variables

| Variable         | Default                   | Purpose                                  |
|-------------------|-----------------------------|--------------------------------------------|
| `GROQ_API_KEY`    | *(unset)*                  | Pre-fills the sidebar API key field         |
| `GROQ_MODEL`      | `llama-3.1-8b-instant`     | Which Groq-hosted model powers chat/debug/summaries |

## Notes / Known Issues

- **"Results to show" in Function Search**: for small codebases (a handful
  of files), 3-5 results is usually enough to avoid low-relevance padding;
  increase it if a concept spans many files and you want to see all of them
  at once.
- Line numbers shown are **approximate** — they're computed by locating the
  chunk's text in the original file, which is accurate for most cases but
  can drift slightly if a code block repeats verbatim elsewhere in the file.
- The FAISS index lives in Streamlit's session state (in-memory) and is
  cleared on app restart or **Clear codebase** — there's no persistent
  cross-session index by design, since source code can be sensitive/private.
- Codebase Overview summaries are generated **on demand** (via the
  "Generate file summaries" button) rather than automatically at ingestion
  time, to avoid unnecessary LLM calls (and token usage) for files you
  might not actually want summarized.
- Very large files are chunked like any other file, but extremely large
  repositories (100s of files) may take a while to ingest and could hit
  Groq's free-tier rate limits if you generate summaries for all of them
  at once.
