# 📰 Project 10: News Intelligence & Misinformation Detector

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-gadkyzzf9rruq5xzoqj9zc.streamlit.app

Analyzes news articles for bias, credibility signals, and cross-source
consistency using RAG over a multi-source article corpus — built as an
analysis **aid**, not a truth-arbitration engine.

## Responsible-AI design (please read)

Automated "misinformation detection" and "bias scoring" are easy to build
irresponsibly — a model confidently labeling a claim "FALSE" or a source
"biased" can itself become a source of misinformation if it's wrong, and
political bias judgments are inherently contestable. This project is
deliberately designed to:

- **Never declare a claim "true" or "false"** — only whether it is
  **Supported**, **Contradicted**, **Mixed**, or **Unverified** *by the
  specific ingested sources*, always citing which source said what.
- **Present bias/framing observations as descriptive signals** (loaded
  language examples, what facts were included/omitted) rather than a
  confident left/right label, with an explicit methodology disclaimer that
  this is a heuristic aid for a human reader's own judgment, not a verdict.
- **Always ground output in retrieved article text**, never general
  knowledge about the topic — a standing disclaimer banner reinforces this
  on every page.

## Key Features

1. **Multi-source ingestion** — articles can be ingested from URLs
   (scraped via `WebBaseLoader`) or pasted text, each tagged with a source
   name and topic, building a corpus that spans multiple outlets on the
   same stories.
2. **Fact-checking via retrieval** — a claim is checked against what the
   ingested sources actually say, returning a hedged, source-cited verdict.
3. **Sentiment and bias analysis** — per-article tone, loaded-language
   examples, and descriptive framing observations, with a methodology note.
4. **Multi-source comparison** — for a topic, see how different ingested
   outlets framed/covered it side by side.

## Architecture

```
📰 Article ingestion (URLs or pasted text, tagged: source + topic)
        │
        ▼
Chunking + Embedding (sentence-transformers) → Chroma Cloud
        │
        ├──► 🔍 Fact-Check a Claim
        │      Retrieve related excerpts → LLM verdict (Supported /
        │      Contradicted / Mixed / Unverified), source-cited
        │
        ├──► 📊 Bias & Sentiment Analysis
        │      Tone + loaded-language examples + framing observations,
        │      with a methodology disclaimer
        │
        └──► 🗺️ Multi-Source Comparison
               Retrieve across sources for a topic → side-by-side
               framing comparison, no "correct" framing declared
```

## Tech stack

| Component        | Choice                                                       |
|-------------------|-----------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)   |
| Vector DB         | [Chroma Cloud](https://www.trychroma.com/) (hosted — not Pinecone) |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                            |
| Framework         | LangChain (`WebBaseLoader`, text splitting, Chroma integration)    |
| UI                | Streamlit                                                          |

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
streamlit run PROJECT10.py
```

### 4. Ingest articles
In the sidebar, choose **From URL(s)** or **Paste text**:
- Fill in a **source/outlet name** and a **topic/story tag** (use the
  *same* topic tag across sources covering the same story, so Multi-Source
  Comparison groups them correctly).
- For URLs: paste one or more per line, then **Ingest from URLs**.
- For pasted text: add a title and the article body, then **Ingest pasted
  article**.

### 5. Use the three tabs
- **🔍 Fact-Check a Claim** — paste a claim to check against your corpus.
- **📊 Bias & Sentiment Analysis** — analyze an ingested article (by
  keyword search) or paste new text directly.
- **🗺️ Multi-Source Comparison** — enter a topic to see how different
  ingested sources covered it.

## Environment variables

| Variable                 | Default            | Purpose                                              |
|----------------------------|-----------------------|--------------------------------------------------------------|
| `GROQ_API_KEY`            | *(unset)*             | Pre-fills the Groq API key field                                |
| `GROQ_MODEL`              | `llama-3.1-8b-instant` | Which Groq-hosted model powers all analysis                    |
| `CHROMA_API_KEY`          | *(unset)*             | Pre-fills the Chroma Cloud API key field                        |
| `CHROMA_TENANT`           | *(unset)*             | Pre-fills the Chroma Cloud tenant ID field                      |
| `CHROMA_DATABASE`         | *(unset)*             | Pre-fills the Chroma Cloud database field                        |
| `CHROMA_NEWS_COLLECTION`  | `news-articles`       | Chroma Cloud collection name used for all ingested articles     |

## Notes / Known Issues

- **This is an analysis aid, not a fact-checking authority or a
  definitive bias score.** Read every result with the standing disclaimer
  in mind, and consult primary sources for anything consequential.
- **Chroma Cloud free tier has a records quota** (commonly 300 records on
  the free plan). Large pages — full Wikipedia articles, long-form
  journalism — can use up 100+ chunks each and exhaust the quota quickly.
  For testing: prefer shorter articles, use a larger chunk size (e.g.
  1500-2000 with ~150 overlap) to reduce chunk count, or delete/reset the
  collection via the Chroma Cloud dashboard between test runs.
- **`WebBaseLoader` can fail on sites that block scraping** (403 errors)
  or that render content via JavaScript. If a URL fails, copy the article
  text and use "Paste text" mode instead.
- For Multi-Source Comparison to work well, ingest at least 2-3 different
  sources under the **same topic tag** — spelling/casing must match
  exactly (it's a plain string tag, not fuzzy-matched).
- Bias analysis quality depends heavily on the LLM and is inherently
  imperfect — treat loaded-language flags as a starting point for your own
  reading, not a final word.
