# 🩺 Project 5: Healthcare Clinical Decision Support (Non-diagnostic)

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-dwfemhcks3ty2rbaqejtur.streamlit.app

Helps clinicians retrieve relevant research papers and clinical guidelines,
and get **evidence-backed, citation-grounded** answers. This is explicitly
a **non-diagnostic** tool — it does not diagnose patients, recommend
individualized treatment, or replace clinical judgment.

## Why FAISS instead of a cloud vector DB

Healthcare content often can't leave institutional infrastructure for
compliance reasons. FAISS runs entirely **locally** — no external vector DB
account, no data transmitted to a third-party service — which is a more
realistic fit for a clinical-adjacent tool than a cloud vector store.

## Key Features

1. **Paper ingestion from PubMed** — searches PubMed via NCBI's free
   E-utilities API, fetches titles/abstracts/authors/journal/year, and
   indexes them with full metadata including a direct PubMed link.
2. **Manual guideline ingestion** — clinical guideline PDFs/DOCX/TXT can be
   uploaded directly (PubMed doesn't host most society/organization
   guidelines).
3. **Evidence-backed, citation-grounded answers** — every claim in an
   answer must cite `(PMID: XXXXXXX)` or `(Source: <document>)`; the system
   prompt forbids answering from general knowledge not grounded in
   retrieved evidence.
4. **Non-diagnostic safety guardrails** — the assistant refuses to diagnose
   a described patient or recommend individualized treatment, redirecting
   instead to what the literature says in general, with a standing
   disclaimer on every response.
5. **Evidence Library tab** — browse everything ingested this session, with
   clickable PubMed links.

## Architecture

```
🔬 PubMed search (NCBI E-utilities)  ──┐
                                        ├──► Chunking + Embedding → FAISS (local, persisted)
📋 Guideline upload (PDF/DOCX/TXT)  ──┘              │
                                                       ▼
                                          💬 Ask the Evidence
                                          Retrieval → LLM (citation-enforced,
                                          non-diagnostic system prompt) → Answer
                                                       │
                                                       ▼
                                          📚 Evidence Library (browse sources)
```

## Tech stack

| Component        | Choice                                                            |
|-------------------|------------------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)          |
| Vector store      | FAISS (local, persisted to `faiss_index/`)                             |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                                  |
| Paper source      | [PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/) (free, no key required) |
| Framework         | LangChain                                                                |
| UI                | Streamlit                                                                 |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a free Groq API key
Sign up at [console.groq.com/keys](https://console.groq.com/keys). (PubMed
access itself needs no key — it's a free public API.)

### 3. Run the app
```bash
streamlit run PROJECT5.py
```

### 4. Ingest evidence
- **PubMed**: paste your Groq key in the sidebar, type a single focused
  search topic (e.g. `metformin type 2 diabetes management`), set max
  papers, and click **Search & Ingest PubMed**. Repeat once per topic —
  don't combine multiple topics into one query.
- **Guidelines**: upload PDF/DOCX/TXT clinical guideline documents and
  click **Ingest Guidelines**.

### 5. Ask questions
Use the **💬 Ask the Evidence** tab. Answers are grounded in whatever
you've ingested, with inline PMID/source citations and a disclaimer footer.

## Environment variables

| Variable         | Default                   | Purpose                                  |
|-------------------|-----------------------------|--------------------------------------------|
| `GROQ_API_KEY`    | *(unset)*                  | Pre-fills the sidebar API key field         |
| `GROQ_MODEL`      | `llama-3.1-8b-instant`     | Which Groq-hosted model powers answers      |

## Notes / Known Issues

- **This is a research aid, not a diagnostic or clinical decision-making
  tool.** It does not replace professional medical judgment. The
  disclaimer is intentionally shown on every single answer.
- PubMed search queries should be **one focused topic at a time** — e.g.
  `aspirin stroke prevention elderly`, not several topics joined together
  with commas, which PubMed will treat as one literal (and usually
  zero-result) query.
- Some PubMed articles have no abstract (case reports, editorials, older
  entries) — these are still ingested with a title-only placeholder rather
  than being silently dropped.
- The FAISS index persists to a local `faiss_index/` folder and
  **accumulates** across ingestions — running multiple PubMed searches or
  guideline uploads adds to the same knowledge base rather than replacing
  it. Delete the folder to start fresh.
- If PubMed ingestion returns "0 results," try a shorter or more common
  phrasing — PubMed's search can be strict with long multi-term phrases.
