"""
Project 3: Personalized Learning Tutor (Enhanced)
--------------------------------------------------------------------------
An adaptive tutor that answers questions grounded in uploaded curriculum
content (RAG), tailors explanations to a student's per-topic mastery level,
generates mixed MCQ/short-answer quizzes, and persists all student progress
to disk so it survives app restarts. Includes a teacher dashboard for
multi-student visibility.

Enhancements over the base version:
    1. Persistent student progress  — saved to data/students/<name>.json
    2. Topic-level mastery tracking — difficulty is tracked PER TOPIC, not
       globally, so a student can be Advanced in one topic and Beginner in
       another
    3. Adaptive explanations        — "Explain differently" cycles through
       analogy / step-by-step / real-world-example / visual-description
       styles when a student didn't understand an answer
    4. Mixed quiz question types    — quizzes mix multiple-choice AND
       short-answer questions, with short answers graded by the LLM against
       the expected concept (not exact string matching)
    5. Teacher dashboard            — a separate tab showing every student's
       per-topic mastery and any content they flagged as confusing

Tech stack:
    LLM         : Groq (Llama 3.1)
    RAG         : LangChain + Chroma Cloud + sentence-transformers embeddings
    UI          : Streamlit dashboard (sidebar profile/progress + tabs)
    Persistence : local JSON files (data/students/<name>.json)

Run:
    pip install -r requirements.txt
    streamlit run PROJECT3.py
"""

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import chromadb
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Personalized Learning Tutor", page_icon="🎓", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "learning-tutor-curriculum")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

DIFFICULTY_LEVELS = ["Beginner", "Intermediate", "Advanced"]
EXPLAIN_STYLES = [
    "a simple real-world analogy",
    "a step-by-step breakdown",
    "a concrete real-life example",
    "a description of how you'd visualize/diagram it",
]

DIFFICULTY_STYLE = {
    "Beginner": "Use simple language, short sentences, everyday analogies, and avoid jargon.",
    "Intermediate": "Use moderately technical language, assume basic familiarity, connect ideas together.",
    "Advanced": "Use precise technical language, assume strong background, focus on nuance and edge cases.",
}

DATA_DIR = Path("data/students")
DATA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Persistence helpers
# --------------------------------------------------------------------------
def _student_file(name: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip().lower()) or "unnamed"
    return DATA_DIR / f"{safe}.json"


def load_student_data(name: str) -> dict:
    path = _student_file(name)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    return {"student_name": name, "topic_mastery": {}, "flags": []}


def save_student_data(name: str, data: dict):
    data["student_name"] = name
    _student_file(name).write_text(json.dumps(data, indent=2))


def get_topic_state(data: dict, topic: str) -> dict:
    topic = topic or "General"
    if topic not in data["topic_mastery"]:
        data["topic_mastery"][topic] = {"difficulty": "Beginner", "attempts": 0, "correct_pct_history": []}
    return data["topic_mastery"][topic]


def list_all_students() -> list[str]:
    return sorted(p.stem for p in DATA_DIR.glob("*.json"))


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_chroma_cloud_client(api_key: str, tenant: str, database: str):
    """Connect to a Chroma Cloud instance (hosted, not local)."""
    return chromadb.CloudClient(api_key=api_key, tenant=tenant, database=database)


def load_document(uploaded_file):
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
    for d in docs:
        d.metadata["source"] = uploaded_file.name
    return docs


def build_tutor_chain(vectorstore, llm, student_name: str, difficulty: str):
    template = f"""You are a personalized learning tutor for a student named {student_name}.
Student's current difficulty level for this topic: {difficulty}
Tone/style guidance: {DIFFICULTY_STYLE[difficulty]}

Answer the student's question using ONLY the curriculum context below. If the context doesn't
cover it, say so honestly. Be encouraging and pedagogical, not just factual.

Context:
{{context}}

Chat history:
{{chat_history}}

Question: {{question}}

Answer:"""
    prompt = PromptTemplate(input_variables=["context", "question", "chat_history"], template=template)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt},
    )


def generate_quiz(llm: ChatGroq, vectorstore, topic: str, difficulty: str, num_questions: int) -> list[dict]:
    """Generate a MIXED quiz: some multiple-choice, some short-answer questions."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    context_docs = retriever.invoke(topic if topic else "overview of the curriculum")
    context = "\n\n".join(d.page_content for d in context_docs)

    instruction = f"""You are a quiz generator for a {difficulty}-level student. Using ONLY the
curriculum context below, write {num_questions} questions about "{topic or 'the curriculum'}" —
mix multiple-choice and short-answer questions roughly evenly.

Respond with ONLY a JSON array (no markdown fences, no extra text). Each item must be one of:

Multiple-choice:
{{"type": "mcq", "question": "...", "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}}, "correct_answer": "A", "explanation": "..."}}

Short-answer:
{{"type": "short_answer", "question": "...", "expected_concept": "a brief description of what a correct answer must cover", "explanation": "..."}}

Difficulty guidance: {DIFFICULTY_STYLE[difficulty]}

Context:
{context}"""

    raw = llm.invoke(instruction).content.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        quiz = json.loads(raw)
        if isinstance(quiz, list) and all("question" in q and "type" in q for q in quiz):
            return quiz
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def grade_short_answer(llm: ChatGroq, question: str, expected_concept: str, student_answer: str) -> dict:
    """Ask the LLM to grade a free-text answer against the expected concept, not exact wording."""
    instruction = f"""Grade this student's short answer. Respond with ONLY JSON, no extra text:
{{"correct": true/false, "feedback": "one short sentence of feedback"}}

Question: {question}
Expected concept (what a correct answer should cover): {expected_concept}
Student's answer: {student_answer}

Mark correct=true if the student's answer captures the core concept, even with different wording.
Minor omissions are OK if the main idea is right; mark correct=false only if the core concept is
missing or wrong."""
    raw = llm.invoke(instruction).content.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        result = json.loads(raw)
        return {"correct": bool(result.get("correct", False)), "feedback": result.get("feedback", "")}
    except (json.JSONDecodeError, TypeError):
        return {"correct": False, "feedback": "(Could not auto-grade this answer.)"}


def adjust_difficulty(current: str, score_pct: float) -> str:
    idx = DIFFICULTY_LEVELS.index(current)
    if score_pct >= 80 and idx < len(DIFFICULTY_LEVELS) - 1:
        return DIFFICULTY_LEVELS[idx + 1]
    if score_pct < 50 and idx > 0:
        return DIFFICULTY_LEVELS[idx - 1]
    return current


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "chroma_api_key": os.environ.get("CHROMA_API_KEY", ""),
    "chroma_tenant": os.environ.get("CHROMA_TENANT", ""),
    "chroma_database": os.environ.get("CHROMA_DATABASE", ""),
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "student_name": "",
    "student_data": None,
    "current_topic": "General",
    "vectorstore": None,
    "chain": None,
    "chat_history": [],
    "ingested_files": [],
    "quiz_questions": [],
    "quiz_topic": "",
    "last_question": "",
    "explain_style_idx": 0,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


def current_difficulty() -> str:
    if st.session_state.student_data is None:
        return "Beginner"
    return get_topic_state(st.session_state.student_data, st.session_state.current_topic)["difficulty"]


# --------------------------------------------------------------------------
# Sidebar: student profile, setup, curriculum ingestion, progress dashboard
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🧑‍🎓 Student Profile")
    name_input = st.text_input("Student name", value=st.session_state.student_name, placeholder="e.g. Ananya")
    if name_input and name_input != st.session_state.student_name:
        st.session_state.student_name = name_input
        st.session_state.student_data = load_student_data(name_input)
    elif name_input and st.session_state.student_data is None:
        st.session_state.student_data = load_student_data(name_input)

    st.session_state.current_topic = st.text_input(
        "Current topic", value=st.session_state.current_topic,
        help="Difficulty and quiz history are tracked separately per topic.",
    )

    if st.session_state.student_data is not None:
        st.caption(f"Difficulty for **{st.session_state.current_topic}**: **{current_difficulty()}**")

    st.divider()
    st.header("⚙️ Setup")
    st.session_state.groq_api_key = st.text_input(
        "Groq API Key", value=st.session_state.groq_api_key, type="password", placeholder="gsk_..."
    )
    st.caption(f"Model: `{GROQ_MODEL}`")

    st.divider()
    st.header("☁️ Chroma Cloud")
    st.session_state.chroma_api_key = st.text_input(
        "Chroma Cloud API Key", value=st.session_state.chroma_api_key, type="password", placeholder="ck-...",
        help="Get free credentials at https://www.trychroma.com/",
    )
    st.session_state.chroma_tenant = st.text_input("Tenant ID", value=st.session_state.chroma_tenant, placeholder="your-tenant-id")
    st.session_state.chroma_database = st.text_input("Database name", value=st.session_state.chroma_database, placeholder="your-database-name")
    st.caption(f"Collection: `{CHROMA_COLLECTION_NAME}`")

    st.divider()
    st.header("📚 Curriculum Content")
    uploaded_files = st.file_uploader("Upload curriculum material", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size", 300, 2000, 800, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 100, step=50)

    if st.button("🔄 Ingest curriculum", use_container_width=True):
        if not (st.session_state.chroma_api_key and st.session_state.chroma_tenant and st.session_state.chroma_database):
            st.error("Please fill in all Chroma Cloud fields (API key, tenant, database).")
        elif not st.session_state.groq_api_key:
            st.error("Please provide a Groq API key.")
        elif not uploaded_files:
            st.error("Please upload at least one curriculum file.")
        elif not st.session_state.student_name:
            st.error("Please enter a student name first.")
        else:
            with st.spinner("Ingesting curriculum content..."):
                try:
                    all_docs = []
                    for f in uploaded_files:
                        all_docs.extend(load_document(f))
                    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    chunks = splitter.split_documents(all_docs)

                    embeddings = get_embeddings()
                    chroma_client = get_chroma_cloud_client(
                        st.session_state.chroma_api_key, st.session_state.chroma_tenant, st.session_state.chroma_database
                    )

                    vectorstore = Chroma.from_documents(
                        documents=chunks, embedding=embeddings,
                        client=chroma_client, collection_name=CHROMA_COLLECTION_NAME,
                    )
                    st.session_state.vectorstore = vectorstore
                    st.session_state.ingested_files = [f.name for f in uploaded_files]

                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.3)
                    st.session_state.chain = build_tutor_chain(
                        vectorstore, llm, st.session_state.student_name, current_difficulty()
                    )
                    st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s) into Chroma Cloud.")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    if st.session_state.ingested_files:
        with st.expander("📖 Ingested curriculum files"):
            for name in st.session_state.ingested_files:
                st.markdown(f"- {name}")

    st.divider()
    st.header("📊 Progress Dashboard")
    if st.session_state.student_data and st.session_state.student_data["topic_mastery"]:
        for topic, tdata in st.session_state.student_data["topic_mastery"].items():
            history = tdata["correct_pct_history"]
            st.markdown(f"**{topic}** — {tdata['difficulty']} ({tdata['attempts']} quizzes)")
            if history:
                st.line_chart(history, height=100)
    else:
        st.caption("No quizzes taken yet — per-topic progress will appear here.")

    if st.button("🗑️ Reset chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🎓 Personalized Learning Tutor")
subtitle = f"Topic: **{st.session_state.current_topic}** — Level: **{current_difficulty()}**"
if st.session_state.student_name:
    subtitle += f" — Student: **{st.session_state.student_name}**"
st.caption(subtitle)

tab_tutor, tab_quiz, tab_teacher = st.tabs(["💬 Tutor Chat", "📝 Quiz Me", "🧑‍🏫 Teacher View"])

# ---- Tab 1: Tutor chat -----------------------------------------------------
with tab_tutor:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    question = st.chat_input("Ask your tutor a question about the curriculum...")

    if question:
        st.session_state.chat_history.append(("user", question))
        st.session_state.last_question = question
        st.session_state.explain_style_idx = 0

        if st.session_state.chain is None:
            answer = "⚠️ Please ingest curriculum content in the sidebar first."
        else:
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.chain.invoke({"question": question})
                    answer = result["answer"]
                except Exception as e:
                    answer = f"⚠️ Something went wrong: {e}"

        st.session_state.chat_history.append(("assistant", answer))
        st.rerun()

    if st.session_state.chat_history and st.session_state.last_question:
        col_a, col_b = st.columns([1, 1])
        with col_a:
            if st.button("🔁 Explain differently"):
                style = EXPLAIN_STYLES[st.session_state.explain_style_idx % len(EXPLAIN_STYLES)]
                st.session_state.explain_style_idx += 1
                followup = f"I didn't fully understand your last answer to: '{st.session_state.last_question}'. Can you explain it again using {style}?"
                st.session_state.chat_history.append(("user", followup))
                if st.session_state.chain is not None:
                    with st.spinner("Re-explaining..."):
                        try:
                            result = st.session_state.chain.invoke({"question": followup})
                            answer = result["answer"]
                        except Exception as e:
                            answer = f"⚠️ Something went wrong: {e}"
                    st.session_state.chat_history.append(("assistant", answer))
                st.rerun()
        with col_b:
            with st.popover("🚩 Flag confusing content"):
                flag_note = st.text_area("What was confusing?", key="flag_note")
                if st.button("Submit flag") and st.session_state.student_data is not None:
                    st.session_state.student_data["flags"].append(
                        {
                            "topic": st.session_state.current_topic,
                            "question": st.session_state.last_question,
                            "note": flag_note,
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                    save_student_data(st.session_state.student_name, st.session_state.student_data)
                    st.success("Thanks — flagged for review.")

# ---- Tab 2: Quiz generation -------------------------------------------------
with tab_quiz:
    st.subheader("📝 Generate a Quiz")
    col1, col2 = st.columns([3, 1])
    with col1:
        topic_input = st.text_input(
            "Topic", value=st.session_state.current_topic or "General",
            help="Uses the same topic as set in the sidebar by default.",
        )
    with col2:
        num_q = st.number_input("Questions", min_value=2, max_value=10, value=5)

    if st.button("🎲 Generate Quiz", type="primary"):
        if st.session_state.vectorstore is None:
            st.warning("⚠️ Please ingest curriculum content in the sidebar first.")
        elif not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif not st.session_state.student_name:
            st.warning("⚠️ Please enter a student name in the sidebar.")
        else:
            topic_difficulty = get_topic_state(st.session_state.student_data, topic_input)["difficulty"]
            with st.spinner("Generating quiz from curriculum content..."):
                llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.4)
                quiz = generate_quiz(llm, st.session_state.vectorstore, topic_input, topic_difficulty, num_q)
            if not quiz:
                st.error("Couldn't generate a valid quiz — try again or adjust the topic.")
            else:
                st.session_state.quiz_questions = quiz
                st.session_state.quiz_topic = topic_input
                st.rerun()

    if st.session_state.quiz_questions:
        st.divider()
        topic_difficulty = get_topic_state(st.session_state.student_data, st.session_state.quiz_topic)["difficulty"]
        st.subheader(f"Quiz — {st.session_state.quiz_topic} ({topic_difficulty})")

        with st.form("quiz_form"):
            user_answers = {}
            for i, q in enumerate(st.session_state.quiz_questions):
                st.markdown(f"**{i + 1}. {q['question']}**")
                if q["type"] == "mcq":
                    labels = [f"{k}. {v}" for k, v in q["options"].items()]
                    choice = st.radio(f"q_{i}", labels, key=f"quiz_q_{i}", label_visibility="collapsed")
                    user_answers[i] = choice.split(".")[0].strip() if choice else None
                else:
                    user_answers[i] = st.text_area(f"q_{i}", key=f"quiz_q_{i}", label_visibility="collapsed", height=80)
                st.markdown("")
            submitted = st.form_submit_button("✅ Submit Quiz", type="primary")

        if submitted:
            llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
            total = len(st.session_state.quiz_questions)
            correct = 0
            review_rows = []

            with st.spinner("Grading..."):
                for i, q in enumerate(st.session_state.quiz_questions):
                    if q["type"] == "mcq":
                        is_correct = user_answers.get(i) == q.get("correct_answer")
                        feedback = q.get("explanation", "")
                        correct_display = q.get("correct_answer")
                    else:
                        grade = grade_short_answer(llm, q["question"], q.get("expected_concept", ""), user_answers.get(i, ""))
                        is_correct = grade["correct"]
                        feedback = grade["feedback"]
                        correct_display = q.get("expected_concept")
                    correct += int(is_correct)
                    review_rows.append((q["question"], user_answers.get(i), correct_display, is_correct, feedback))

            score_pct = (correct / total) * 100 if total else 0
            st.success(f"Score: {correct}/{total} ({score_pct:.0f}%)")

            with st.expander("📖 Review answers", expanded=True):
                for question_text, user_ans, correct_ans, is_correct, feedback in review_rows:
                    icon = "✅" if is_correct else "❌"
                    st.markdown(f"{icon} **{question_text}**")
                    st.caption(f"Your answer: {user_ans or 'None'} | Expected: {correct_ans} — {feedback}")

            topic_state = get_topic_state(st.session_state.student_data, st.session_state.quiz_topic)
            old_difficulty = topic_state["difficulty"]
            new_difficulty = adjust_difficulty(old_difficulty, score_pct)
            topic_state["difficulty"] = new_difficulty
            topic_state["attempts"] += 1
            topic_state["correct_pct_history"].append(score_pct)
            save_student_data(st.session_state.student_name, st.session_state.student_data)

            if new_difficulty != old_difficulty:
                direction = "increased" if DIFFICULTY_LEVELS.index(new_difficulty) > DIFFICULTY_LEVELS.index(old_difficulty) else "decreased"
                st.info(f"📈 Difficulty for **{st.session_state.quiz_topic}** {direction} to **{new_difficulty}**!")

            st.session_state.quiz_questions = []

# ---- Tab 3: Teacher dashboard ----------------------------------------------
with tab_teacher:
    st.subheader("🧑‍🏫 All Students — Progress Overview")
    students = list_all_students()
    if not students:
        st.caption("No student data saved yet.")
    else:
        for student_file in students:
            data = json.loads((DATA_DIR / f"{student_file}.json").read_text())
            with st.expander(f"👤 {data.get('student_name', student_file)}"):
                if data["topic_mastery"]:
                    for topic, tdata in data["topic_mastery"].items():
                        avg_score = sum(tdata["correct_pct_history"]) / len(tdata["correct_pct_history"]) if tdata["correct_pct_history"] else 0
                        st.markdown(f"- **{topic}**: {tdata['difficulty']} level, {tdata['attempts']} quizzes, avg score {avg_score:.0f}%")
                else:
                    st.caption("No quiz activity yet.")

                if data.get("flags"):
                    st.markdown("**🚩 Flagged confusing content:**")
                    for flag in data["flags"]:
                        st.caption(f"[{flag['topic']}] \"{flag['question']}\" — {flag['note']} ({flag['timestamp']})")