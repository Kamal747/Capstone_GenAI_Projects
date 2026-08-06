# 📊 Project 4: Financial Research Assistant

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-lumbp4e9famgke6rwpkhf8.streamlit.app

An **agent-powered** research assistant for analyzing financial filings
(10-K, 10-Q), earnings call transcripts, and news articles. Unlike a plain
RAG chatbot with one fixed retrieve-then-answer pipeline, this project uses
a real multi-tool LangChain-ecosystem **agent** that decides which tool to
call — and can chain multiple tool calls — to answer a single question.

## What makes this the "better" version

The base spec asked for: query filings, summarize trends, risk analysis.
This build adds:

1. **Metadata-tagged ingestion** — every filing is tagged with **company**,
   **filing type** (10-K / 10-Q / Earnings Call Transcript / News Article),
   and **period** (e.g. "Q3 FY2025") at ingestion time, enabling precise
   filtered retrieval instead of blind semantic search across everything.
2. **A real multi-tool agent** (via LangGraph's tool-calling ReAct agent) —
   the assistant autonomously picks between `search_filings`,
   `get_risk_factors`, `compare_periods`, and `list_ingested_filings`, and
   can call more than one tool to answer a single question (e.g. "how did
   the risk factors change between Q1 and Q3?" triggers two filtered
   retrievals plus a synthesis step).
3. **Structured Risk Dashboard** — a dedicated tab asks the LLM to return
   risk items as structured JSON (`category`, `severity`, `description`),
   rendered as color-coded severity cards (🔴 High / 🟠 Medium / 🟢 Low)
   instead of a wall of prose.
4. **Trend Summary tab** — retrieves a metric/topic across all ingested
   periods for a company and produces a structured period-by-period
   summary highlighting the overall trajectory (improving/declining/mixed).

## Architecture

```
Upload a filing (PDF/DOCX/TXT) + tag with company/type/period
        │
        ▼
Chunking + Embedding (sentence-transformers) → Chroma Cloud
        │
        ├──► 💬 Research Assistant (agent chat)
        │      Agent picks from: search_filings, get_risk_factors,
        │      compare_periods, list_ingested_filings — chains tool
        │      calls as needed to fully answer the question
        │
        ├──► 🚨 Risk Dashboard
        │      get_risk_factors tool → LLM extracts structured JSON
        │      risk items → rendered as severity-colored cards
        │
        └──► 📈 Trend Summary
               search_filings tool (company-filtered) → LLM produces a
               period-by-period trend narrative
```

## Tech stack

| Component        | Choice                                                            |
|-------------------|------------------------------------------------------------------------|
| LLM               | Llama 3.3 70B Versatile via [Groq API](https://console.groq.com) (tool-calling capable) |
| Agent framework   | [LangGraph](https://langchain-ai.github.io/langgraph/) prebuilt tool-calling ReAct agent |
| RAG               | LangChain + [Chroma Cloud](https://www.trychroma.com/) + sentence-transformers embeddings |
| UI                | Streamlit                                                                |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get free API keys
- **Groq**: [console.groq.com/keys](https://console.groq.com/keys)
- **Chroma Cloud**: [trychroma.com](https://www.trychroma.com/) — create a
  database and note your API Key, Tenant ID, and Database name

### 3. Run the app
```bash
streamlit run PROJECT4.py
```

### 4. Ingest filings
For each filing, fill in the sidebar's **company name**, **filing type**,
and **period**, then upload the file(s) and click **Ingest**. Repeat for
each additional filing/quarter/company you want the assistant to know about
— metadata tagging is what makes filtered search and period comparison work.

### 5. Use the assistant
- **💬 Research Assistant** — ask natural questions; the agent will decide
  which tools to use. Try: *"What did [Company] say about revenue in Q3
  FY2025?"*, *"Compare risk factors between Q1 and Q3 for [Company]"*, or
  *"What filings do you have access to?"*
- **🚨 Risk Dashboard** — generate a structured, severity-ranked risk report
  for a company/period (leave blank to search across everything ingested).
- **📈 Trend Summary** — enter a company and a metric/topic (e.g. "revenue
  growth", "operating margin") to get a period-by-period trend narrative.

## Environment variables

| Variable                 | Default                          | Purpose                                              |
|----------------------------|-------------------------------------|-------------------------------------------------------------|
| `GROQ_API_KEY`            | *(unset)*                          | Pre-fills the Groq API key field                               |
| `GROQ_MODEL`              | `llama-3.3-70b-versatile`         | Which Groq-hosted model powers the agent (must support tool calling) |
| `CHROMA_API_KEY`          | *(unset)*                          | Pre-fills the Chroma Cloud API key field                        |
| `CHROMA_TENANT`           | *(unset)*                          | Pre-fills the Chroma Cloud tenant ID field                       |
| `CHROMA_DATABASE`         | *(unset)*                          | Pre-fills the Chroma Cloud database field                        |
| `CHROMA_COLLECTION_NAME`  | `financial-research-assistant`    | Name of the collection created in Chroma Cloud                    |

## Notes

- **This is a research aid, not investment advice.** All analysis is
  generated from the text you ingest — it does not pull live market data,
  verify figures against official sources, or provide financial
  recommendations.
- The agent grounds every answer in tool results by design (see the system
  prompt in `AGENT_SYSTEM_PROMPT`) — if it can't find relevant content, it's
  instructed to say so rather than fabricate figures.
- Filtered retrieval (`company`, `filing_type`, `period`) depends entirely
  on the metadata you enter at ingestion time — keep naming consistent
  (e.g. always "Q3 FY2025", not sometimes "Q3 2025") for filters to match
  reliably across documents.
- `GROQ_MODEL` defaults to `llama-3.3-70b-versatile` rather than the 8B
  model used in other projects, since tool-calling agent reasoning tends to
  be more reliable on the larger model.
- Re-ingesting adds to the existing Chroma Cloud collection; use the Chroma
  Cloud dashboard to delete/reset it if you want to start fresh.
