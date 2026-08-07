"""
Project 6: Resume Screening & Job Matching System
--------------------------------------------------------------------------
An ATS-style (Applicant Tracking System) tool that matches candidates to a
job description using semantic understanding rather than keyword matching,
then generates structured, actionable AI feedback for each candidate —
built to reflect how a real screening tool would be structured, including
a fairness-focused system prompt and an exportable shortlist.

Key features:
    1. Resume parsing — every uploaded resume (PDF/DOCX/TXT) is parsed into
       a structured candidate profile (name, contact info, skills, years of
       experience, education, summary) via LLM extraction, not just raw
       text dumping.
    2. Similarity scoring — resumes are embedded and indexed in FAISS
       (local vector search). A job description is embedded and used to
       retrieve and rank the top-matching candidates by semantic similarity,
       converted to an interpretable 0-100 match score.
    3. AI feedback for candidates — for each matched candidate, the LLM
       produces structured feedback: key strengths relative to the JD,
       specific gaps/missing skills, and concrete suggestions to improve
       fit — the kind of feedback a candidate could actually act on.
    4. Responsible-AI screening — the system prompt explicitly instructs
       the model to evaluate ONLY skills/experience/qualifications and to
       disregard any signal related to name, gender, ethnicity, age, or
       other protected characteristics that might leak through incidental
       resume details. This is a deliberate industry-relevant design choice,
       not a decorative disclaimer.
    5. Exportable shortlist — the ranked candidate list can be downloaded
       as a CSV for use in an actual hiring workflow.

Tech stack:
    LLM         : Groq (Llama 3.1) — structured parsing + feedback generation
    Embeddings  : sentence-transformers/all-MiniLM-L6-v2
    Vector store: FAISS (local, persisted per session — see notes in README)
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run project6.py
    # Paste your Groq API key into the sidebar.
"""

import json
import os
import re
import tempfile

import pandas as pd
import streamlit as st
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Resume Screening & Job Matching", page_icon="🧑‍💼", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

PARSE_INSTRUCTION = """Extract structured information from this resume text. Respond with ONLY
JSON (no markdown fences), shaped exactly as:
{{"name": "...", "email": "...", "phone": "...", "years_experience": "e.g. 5 years or Unknown",
"skills": ["skill1", "skill2", ...], "education": "highest degree + field, briefly",
"summary": "2-3 sentence professional summary"}}

If a field can't be determined, use "Unknown" (or an empty list for skills). Resume text:
{resume_text}"""

FEEDBACK_INSTRUCTION = """You are an impartial, skills-based resume screener. Evaluate this
candidate against the job description using ONLY qualifications, skills, and experience. Do NOT
consider or comment on the candidate's name, gender, ethnicity, age, or any other characteristic
unrelated to job qualifications — evaluate the substance only.

Respond with ONLY JSON (no markdown fences), shaped exactly as:
{{"match_score": <integer 0-100>, "strengths": ["...", "..."], "gaps": ["...", "..."],
"missing_skills": ["...", "..."], "suggestions": ["...", "..."]}}

- match_score: your own holistic assessment of fit (skills + experience + education relevance),
  not just semantic similarity.
- strengths: 2-4 specific things that align well with the job description.
- gaps: 1-3 specific mismatches or weaknesses relative to the role's requirements.
- missing_skills: skills explicitly required/preferred in the JD that don't appear in the resume.
- suggestions: 2-3 concrete, actionable suggestions the candidate could use to improve their fit
  or resume presentation for this type of role.

Job description:
{jd_text}

Candidate profile:
{candidate_text}"""


# --------------------------------------------------------------------------
# Resume loading + parsing
# --------------------------------------------------------------------------
def load_resume_text(uploaded_file) -> str:
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    if suffix == ".pdf":
        loader = PyPDFLoader(tmp_path)
    elif suffix in (".docx", ".doc"):
        loader = UnstructuredWordDocumentLoader(tmp_path)
    else:
        loader = TextLoader(tmp_path, encoding="utf-8")
    docs = loader.load()
    return "\n".join(d.page_content for d in docs)


def _extract_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}


def parse_resume(llm: ChatGroq, resume_text: str) -> dict:
    raw = llm.invoke(PARSE_INSTRUCTION.format(resume_text=resume_text[:6000])).content
    parsed = _extract_json(raw)
    return {
        "name": parsed.get("name", "Unknown"),
        "email": parsed.get("email", "Unknown"),
        "phone": parsed.get("phone", "Unknown"),
        "years_experience": parsed.get("years_experience", "Unknown"),
        "skills": parsed.get("skills", []),
        "education": parsed.get("education", "Unknown"),
        "summary": parsed.get("summary", ""),
    }


def profile_to_text(profile: dict, filename: str) -> str:
    """Flatten a structured profile back into text for embedding — this focuses the embedding on
    substantive qualifications rather than raw resume formatting noise."""
    return (
        f"Candidate: {profile.get('name', 'Unknown')}\n"
        f"Experience: {profile.get('years_experience', 'Unknown')}\n"
        f"Education: {profile.get('education', 'Unknown')}\n"
        f"Skills: {', '.join(profile.get('skills', []))}\n"
        f"Summary: {profile.get('summary', '')}\n"
        f"(Source file: {filename})"
    )


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def generate_feedback(llm: ChatGroq, jd_text: str, candidate_text: str) -> dict:
    raw = llm.invoke(FEEDBACK_INSTRUCTION.format(jd_text=jd_text[:3000], candidate_text=candidate_text[:2000])).content
    parsed = _extract_json(raw)
    return {
        "match_score": parsed.get("match_score", 0),
        "strengths": parsed.get("strengths", []),
        "gaps": parsed.get("gaps", []),
        "missing_skills": parsed.get("missing_skills", []),
        "suggestions": parsed.get("suggestions", []),
    }


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "vectorstore": None,
    "candidates": [],  # list of {"filename", "profile": dict, "raw_text": str}
    "results": None,   # list of {"filename", "profile", "score", "feedback"} after matching
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")
    st.session_state.groq_api_key = st.text_input(
        "Groq API Key", value=st.session_state.groq_api_key, type="password", placeholder="gsk_..."
    )
    st.caption(f"Model: `{GROQ_MODEL}`  |  Vector store: FAISS (local, in-session)")

    st.divider()
    st.header("📄 Upload Resumes")
    resume_files = st.file_uploader(
        "Candidate resumes (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True
    )

    if st.button("🔍 Parse & Index Resumes", use_container_width=True):
        if not st.session_state.groq_api_key:
            st.error("Please provide a Groq API key.")
        elif not resume_files:
            st.error("Please upload at least one resume.")
        else:
            with st.spinner(f"Parsing {len(resume_files)} resume(s)..."):
                try:
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                    docs = []
                    progress = st.progress(0.0)
                    for i, f in enumerate(resume_files):
                        raw_text = load_resume_text(f)
                        profile = parse_resume(llm, raw_text)
                        candidate_text = profile_to_text(profile, f.name)

                        st.session_state.candidates.append({"filename": f.name, "profile": profile, "raw_text": raw_text})
                        docs.append(Document(page_content=candidate_text, metadata={"filename": f.name, "profile": profile}))
                        progress.progress((i + 1) / len(resume_files))

                    embeddings = get_embeddings()
                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = FAISS.from_documents(docs, embeddings)
                    else:
                        st.session_state.vectorstore.add_documents(docs)

                    st.success(f"Parsed and indexed {len(resume_files)} resume(s).")
                except Exception as e:
                    st.error(f"Parsing failed: {e}")

    if st.session_state.candidates:
        with st.expander(f"👥 Indexed candidates ({len(st.session_state.candidates)})"):
            for c in st.session_state.candidates:
                st.markdown(f"- {c['profile'].get('name', 'Unknown')} ({c['filename']})")

    st.divider()
    if st.button("🗑️ Clear all candidates", use_container_width=True):
        st.session_state.vectorstore = None
        st.session_state.candidates = []
        st.session_state.results = None
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🧑‍💼 Resume Screening & Job Matching System")
st.caption("Semantic candidate matching with structured, skills-based AI feedback — evaluated on qualifications only.")

st.subheader("📋 Job Description")
jd_text = st.text_area(
    "Paste the job description",
    height=180,
    placeholder="e.g. We are hiring a Senior Backend Engineer with 5+ years of experience in Python, "
    "distributed systems, and cloud infrastructure (AWS/GCP)...",
)

col1, col2 = st.columns([1, 3])
with col1:
    top_k = st.number_input("Candidates to show", min_value=1, max_value=20, value=5)

if st.button("🎯 Find Matching Candidates", type="primary"):
    if not st.session_state.groq_api_key:
        st.warning("⚠️ Please provide a Groq API key in the sidebar.")
    elif st.session_state.vectorstore is None:
        st.warning("⚠️ Please upload and index resumes in the sidebar first.")
    elif not jd_text.strip():
        st.warning("⚠️ Please paste a job description.")
    else:
        with st.spinner("Ranking candidates and generating feedback..."):
            try:
                llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                # similarity_search_with_score returns (doc, L2 distance) — lower distance = more similar.
                matches = st.session_state.vectorstore.similarity_search_with_score(jd_text, k=top_k)

                results = []
                progress = st.progress(0.0)
                for i, (doc, distance) in enumerate(matches):
                    profile = doc.metadata["profile"]
                    filename = doc.metadata["filename"]
                    # Convert L2 distance to a rough 0-100 similarity display score (heuristic, for
                    # ranking/display alongside the LLM's own holistic match_score).
                    similarity_pct = max(0, round(100 - distance * 40))
                    feedback = generate_feedback(llm, jd_text, doc.page_content)
                    results.append(
                        {"filename": filename, "profile": profile, "similarity_pct": similarity_pct, "feedback": feedback}
                    )
                    progress.progress((i + 1) / len(matches))

                # Rank by the LLM's holistic match_score (more meaningful than raw embedding distance alone)
                results.sort(key=lambda r: r["feedback"]["match_score"], reverse=True)
                st.session_state.results = results
            except Exception as e:
                st.error(f"Matching failed: {e}")

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
if st.session_state.results:
    st.divider()
    st.subheader(f"🏆 Ranked Candidates ({len(st.session_state.results)})")

    # Downloadable shortlist
    shortlist_rows = [
        {
            "Name": r["profile"].get("name", "Unknown"),
            "File": r["filename"],
            "Match Score": r["feedback"]["match_score"],
            "Similarity %": r["similarity_pct"],
            "Years Experience": r["profile"].get("years_experience", "Unknown"),
            "Missing Skills": "; ".join(r["feedback"]["missing_skills"]),
        }
        for r in st.session_state.results
    ]
    df = pd.DataFrame(shortlist_rows)
    st.download_button(
        "⬇️ Download shortlist as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="candidate_shortlist.csv",
        mime="text/csv",
    )

    for rank, r in enumerate(st.session_state.results, 1):
        profile = r["profile"]
        feedback = r["feedback"]
        with st.container(border=True):
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f"### #{rank} — {profile.get('name', 'Unknown')}")
                st.caption(f"{r['filename']} · {profile.get('years_experience', 'Unknown')} experience · {profile.get('education', 'Unknown')}")
            with col_b:
                st.metric("Match Score", f"{feedback['match_score']}/100")

            if profile.get("skills"):
                st.markdown("**Skills:** " + ", ".join(profile["skills"]))

            with st.expander("🤖 AI Feedback"):
                if feedback["strengths"]:
                    st.markdown("**✅ Strengths**")
                    for s in feedback["strengths"]:
                        st.markdown(f"- {s}")
                if feedback["gaps"]:
                    st.markdown("**⚠️ Gaps**")
                    for g in feedback["gaps"]:
                        st.markdown(f"- {g}")
                if feedback["missing_skills"]:
                    st.markdown("**🔎 Missing Skills**")
                    st.markdown(", ".join(feedback["missing_skills"]))
                if feedback["suggestions"]:
                    st.markdown("**💡 Suggestions for the Candidate**")
                    for s in feedback["suggestions"]:
                        st.markdown(f"- {s}")