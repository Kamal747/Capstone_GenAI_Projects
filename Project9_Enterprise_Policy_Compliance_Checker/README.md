# 📏 Project 9: Enterprise Policy Compliance Checker

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-j8fxrfgfq7xgc24mdkvqgf.streamlit.app

Checks a submitted document (contract, procedure, SOP, vendor agreement,
etc.) **section-by-section** against a company's ingested policies and
regulations, producing a weighted compliance score, a highlighted list of
violations with severity, and a downloadable audit report — the kind of
tool a compliance/legal ops team would actually use.

## Why FAISS (local)

Company policies and the documents checked against them are typically
confidential internal material. As with the healthcare, resume-screening,
and codebase-assistant projects in this series, embeddings stay local
rather than going to a third-party cloud vector database.

## Key Features

1. **Policy ingestion with category tagging** — policies are ingested with
   a category (Data Privacy, Security, Financial, HR, Legal, Operational)
   so violations trace back to a specific policy domain, not just "some
   policy."
2. **Section-by-section compliance checking via an explicit LangChain LCEL
   chain** (`prompt | llm | parser`) — the document under review is split
   into sections, each checked against its most relevant retrieved policy
   clauses, returning a structured verdict (status, severity, matched
   policy, explanation, suggested fix) instead of one freeform paragraph
   for the whole document.
3. **Weighted compliance scoring** — Compliant/Partial/Violation verdicts
   are weighted (1.0 / 0.5 / 0.0) into an overall 0-100 compliance score.
4. **Highlighted violations** — a dedicated tab lists every violation and
   partial-compliance finding, sorted by severity (Critical → Major →
   Minor), with the offending text, the policy clause it conflicts with,
   and a suggested fix.
5. **Downloadable audit report** — the full section-by-section findings
   export as a Markdown report.

## Architecture

```
📚 Policy documents (tagged by category)
        │
        ▼
Chunking + Embedding → FAISS (local, persisted to policy_faiss_index/)
        │
        │        📝 Document to check (paste or upload)
        │               │
        │               ▼
        │        Split into sections
        │               │
        └───────────────┼──► For each section:
                         │      1. Retrieve top-k relevant policy chunks
                         │      2. Run LangChain LCEL chain:
                         │         prompt | ChatGroq | StrOutputParser
                         │      3. Parse structured verdict (JSON)
                         │               │
                         ▼               ▼
              📊 Compliance Dashboard   🚩 Violations
              (weighted score, chart,   (severity-sorted,
               full report, download)   flagged text + fix)
```

## Tech stack

| Component        | Choice                                                       |
|-------------------|-----------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)   |
| Chains            | LangChain LCEL (`ChatPromptTemplate \| ChatGroq \| StrOutputParser`) |
| Vector store      | FAISS (local, persisted)                                          |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                            |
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
streamlit run PROJECT9.py
```

### 4. Ingest company policies
In the sidebar: pick a **policy category**, upload one or more policy
documents (PDF/DOCX/TXT), and click **Ingest Policies**. Repeat per
category (Data Privacy, Security, Financial, etc.).

### 5. Check a document
In the **📝 Check a Document** tab: paste text or upload a file, adjust the
section size if needed, and click **Run Compliance Check**.

### 6. Review results
- **📊 Compliance Dashboard** — overall weighted score, status breakdown
  chart, full expandable section-by-section report, Markdown download.
- **🚩 Violations** — every violation/partial finding, sorted by severity,
  with the flagged text and a suggested fix.

## Environment variables

| Variable         | Default                   | Purpose                                  |
|-------------------|-----------------------------|--------------------------------------------|
| `GROQ_API_KEY`    | *(unset)*                  | Pre-fills the sidebar API key field         |
| `GROQ_MODEL`      | `llama-3.1-8b-instant`     | Which Groq-hosted model powers compliance checks |

## Notes / Known Issues

- **This tool assists compliance review — it is not legal advice and
  doesn't replace a qualified compliance/legal review.** Treat findings as
  a first-pass triage to prioritize human review, especially for
  Critical/Major findings.
- "Sections" are created by splitting the document into fixed-size chunks
  (configurable), not by detecting actual contract clause boundaries — for
  cleaner results, structure input documents with clear paragraph breaks
  between distinct clauses.
- If no relevant policy is found for a section, it's marked "Compliant"
  with `matched_policy: "None found"` — absence of an applicable policy is
  not treated as a violation, by design.
- The FAISS index persists to a local `policy_faiss_index/` folder and
  **accumulates** across ingestions. Delete the folder to start fresh with
  a new policy set.
- Compliance check runtime scales with document length — one LLM call per
  section — so very long documents with a small section size may take a
  while and use significant Groq token quota.
