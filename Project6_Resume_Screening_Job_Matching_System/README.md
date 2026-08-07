# 🧑‍💼 Project 6: Resume Screening & Job Matching System

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-ed6ppxwadudqxnmtfve8tt.streamlit.app

An ATS-style tool that matches candidates to a job description using
**semantic understanding** rather than keyword matching, then generates
structured, actionable AI feedback for each candidate — built to reflect
how a real screening tool would be structured, including a
fairness-focused evaluation prompt and an exportable shortlist.

## Key Features

1. **Resume parsing** — every uploaded resume (PDF/DOCX/TXT) is parsed
   into a structured candidate profile (name, contact info, skills, years
   of experience, education, summary) via LLM extraction, not just raw
   text dumping.
2. **Similarity scoring** — resumes are embedded and indexed in **FAISS**
   (local vector search). A job description is embedded and used to
   retrieve and rank the top-matching candidates by semantic similarity,
   shown as an interpretable 0-100 score.
3. **AI feedback for candidates** — for each matched candidate, the LLM
   produces structured feedback: strengths relative to the JD, specific
   gaps, missing skills, and concrete suggestions to improve fit.
4. **Responsible-AI screening** — the evaluation prompt explicitly
   instructs the model to judge candidates ONLY on skills/experience/
   qualifications, and to disregard name, gender, ethnicity, age, or any
   other characteristic unrelated to the job — a deliberate, real
   industry-relevant design choice.
5. **Exportable shortlist** — the ranked candidate list can be downloaded
   as a CSV for use in an actual hiring workflow.

## Architecture

```
Upload resumes (PDF/DOCX/TXT)
        │
        ▼
LLM structured parsing (name, skills, experience, education, summary)
        │
        ▼
Embedding (sentence-transformers) → FAISS (local, in-session)
        │
        │        Paste job description
        │               │
        └───────────────┼──► Similarity search (top-K candidates)
                         │               │
                         │               ▼
                         │      LLM feedback per candidate
                         │      (strengths, gaps, missing skills,
                         │       suggestions, holistic match score)
                         │               │
                         ▼               ▼
                  Ranked candidate list + downloadable CSV shortlist
```

## Tech stack

| Component        | Choice                                                       |
|-------------------|-----------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)   |
| Vector store      | FAISS (local, in-session)                                        |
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
streamlit run project6.py
```

### 4. Screen candidates
- Paste your Groq API key into the sidebar.
- Upload one or more resumes (PDF/DOCX/TXT) and click **Parse & Index
  Resumes**.
- Paste a job description into the main text area.
- Set how many top candidates to show, then click **Find Matching
  Candidates**.
- Review each candidate's match score, strengths, gaps, and suggestions —
  and download the ranked shortlist as CSV if needed.

## Environment variables

| Variable         | Default                   | Purpose                                  |
|-------------------|-----------------------------|--------------------------------------------|
| `GROQ_API_KEY`    | *(unset)*                  | Pre-fills the sidebar API key field         |
| `GROQ_MODEL`      | `llama-3.1-8b-instant`     | Which Groq-hosted model powers parsing/feedback |

## Notes / Known Issues

- **This tool assists screening — it doesn't make final hiring decisions.**
  Match scores and AI feedback are meant to help a recruiter prioritize
  review, not to auto-reject or auto-select candidates.
- If you upload fewer resumes than the "Candidates to show" number, FAISS
  simply returns however many candidates are actually indexed — no error,
  just fewer results than requested.
- The FAISS index lives in Streamlit's session state (in-memory) and is
  cleared when the app restarts or you click **Clear all candidates** —
  there's no persistent database of candidates across sessions by design,
  since resumes are sensitive personal data.
- The "Match Score" shown per candidate comes from the LLM's own holistic
  judgment (skills + experience + education relevance), which is used for
  ranking; the separate "Similarity %" is a rougher heuristic derived
  directly from embedding distance, shown for reference.
- Resume parsing accuracy depends on how cleanly the PDF/DOCX text
  extracts — heavily templated or image-based resumes may parse less
  reliably than plain-text ones.
