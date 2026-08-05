# 🎓 Project 3: Personalized Learning Tutor

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-ineg4kyjnzre7jxyx3lsvg.streamlit.app

An adaptive tutor that answers questions grounded in uploaded curriculum
content, tailors explanations to a student's **per-topic** mastery level,
generates mixed multiple-choice/short-answer quizzes, and **persists all
progress to disk** — plus a teacher dashboard for multi-student visibility.

## Key Features

1. **Persistent student progress** — every student's topic mastery, quiz
   history, and flagged content is saved to `data/students/<name>.json` and
   reloaded automatically next time they type their name in, so progress
   survives an app restart.
2. **Topic-level mastery tracking** — difficulty is tracked **per topic**,
   not globally. A student can be Advanced in "Algebra" while still
   Beginner in "Geometry" — each topic has its own difficulty and score
   history.
3. **Adaptive explanations** — a **🔁 Explain differently** button re-asks
   the tutor's last answer using a different teaching style each time it's
   clicked (analogy → step-by-step → real-world example → visual
   description), cycling through as needed.
4. **Mixed quiz question types** — quizzes combine multiple-choice AND
   short-answer questions. Short answers are graded by the LLM against the
   *expected concept*, not exact wording, so paraphrased correct answers
   still count.
5. **Teacher dashboard** — a dedicated tab lists every student who has used
   the app, their per-topic mastery/average scores, and any content they
   flagged as confusing via the **🚩 Flag confusing content** button.

## Architecture

```
Upload curriculum (PDF/DOCX/TXT)
        │
        ▼
Chunking + Embedding (sentence-transformers) → Chroma Cloud
        │
        ├──► 💬 Tutor Chat
        │      Difficulty-aware RAG answers (per current topic)
        │      + "Explain differently" + "Flag confusing content"
        │
        ├──► 📝 Quiz Me
        │      Mixed MCQ / short-answer quiz generated from curriculum
        │      → short answers graded by LLM against expected concept
        │      → per-topic difficulty auto-adjusted → saved to disk
        │
        └──► 🧑‍🏫 Teacher View
               All students' per-topic mastery + flagged content,
               read directly from data/students/*.json
```

## Tech stack

| Component        | Choice                                                       |
|-------------------|-----------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)   |
| RAG               | LangChain + Chroma Cloud + sentence-transformers embeddings       |
| UI                | Streamlit (sidebar dashboard + tabbed chat/quiz/teacher views)    |
| Persistence       | Local JSON files (`data/students/<name>.json`)                    |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get free API keys
- **Chroma Cloud**: [trychroma.com](https://www.trychroma.com/) — create a database and note your API Key, Tenant ID, and Database name
- **Groq**: [console.groq.com/keys](https://console.groq.com/keys)

### 3. Run the app
```bash
streamlit run PROJECT3.py
```

### 4. Set up the student and curriculum
- Enter the student's name (this is also their save-file key — using the
  same name next time reloads their progress) and a topic in the sidebar.
- Paste your Groq API key, and your Chroma Cloud API key/tenant/database.
- Upload curriculum material and click **Ingest curriculum**.

### 5. Use the tutor
- **💬 Tutor Chat** — ask questions; use **Explain differently** if an
  answer didn't click, and **Flag confusing content** to leave a note for
  a teacher.
- **📝 Quiz Me** — generate a quiz on the current (or any) topic, answer the
  mixed MCQ/short-answer questions, submit, and see your score, review, and
  any difficulty change — automatically saved.
- **🧑‍🏫 Teacher View** — see every student who has used the app, their
  per-topic progress, and anything they flagged as confusing.

## Environment variables

| Variable                | Default                       | Purpose                                              |
|---------------------------|----------------------------------|------------------------------------------------------------|
| `CHROMA_API_KEY`         | *(unset)*                       | Pre-fills the Chroma Cloud API key field                     |
| `CHROMA_TENANT`          | *(unset)*                       | Pre-fills the Chroma Cloud tenant ID field                    |
| `CHROMA_DATABASE`        | *(unset)*                       | Pre-fills the Chroma Cloud database field                     |
| `CHROMA_COLLECTION_NAME` | `learning-tutor-curriculum`     | Name of the collection created in Chroma Cloud                |
| `GROQ_API_KEY`           | *(unset)*                       | Pre-fills the Groq API key field                              |
| `GROQ_MODEL`             | `llama-3.1-8b-instant`          | Which Groq-hosted model powers tutoring/quizzes/grading       |

## Notes

- Student data files live in `data/students/` (auto-created on first run)
  and are excluded from version control via `.gitignore` — treat this as
  local application state, not something to commit.
- Difficulty adjustment thresholds (≥80% up, <50% down) are in the
  `adjust_difficulty()` function — easy to tune.
- Short-answer grading makes one extra LLM call per short-answer question
  during quiz submission, so grading a mixed quiz takes a few seconds
  longer than a pure-MCQ quiz.
- The teacher view has no authentication — in a real deployment you'd want
  to gate it behind a login, since it currently shows every student's data
  to anyone who opens that tab.
- Re-ingesting curriculum adds to the existing Chroma Cloud collection; use
  the Chroma Cloud dashboard to delete/reset it if you want to start fresh.
