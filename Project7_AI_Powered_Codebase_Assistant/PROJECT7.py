"""
Project 7: AI-Powered Codebase Assistant
--------------------------------------------------------------------------
Helps developers understand large repositories through code-aware RAG:
semantic Q&A grounded in the actual codebase, precise function-level
search (not whole-file dumps), and debug suggestions grounded in the
relevant code rather than generic advice.

Key features:
    1. Code-aware ingestion — files are split using LANGUAGE-AWARE chunking
       (LangChain's per-language splitters for Python, JS/TS, Java, Go,
       C/C++, C#, PHP, Ruby, HTML, Markdown) instead of naive fixed-size
       text splitting, so chunks tend to align with function/class
       boundaries rather than cutting code mid-block.
    2. Function-level search — a dedicated search tab returns ranked code
       snippets with file name AND approximate starting line number, so a
       developer can jump straight to the relevant code instead of reading
       an LLM's paraphrase of it.
    3. Code summarization — a Codebase Overview tab generates a concise
       one-line LLM summary per ingested file, plus a language breakdown,
       so a new developer can get oriented before diving in.
    4. Debug Assistant — paste an error/traceback (and optionally the code
       that triggered it); the assistant retrieves related code from the
       ingested repo via RAG and grounds its suggested causes/fixes in
       what it actually finds, rather than generic Stack-Overflow-style
       guessing.
    5. Local vector store (FAISS) — codebases are often proprietary; like
       the healthcare and resume-screening projects in this series, this
       keeps embeddings local instead of pushing code to a third-party
       cloud vector database.

Tech stack:
    LLM         : Groq (Llama 3.1)
    RAG         : LangChain (language-aware splitters) + FAISS (local) +
                  sentence-transformers embeddings
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run project7.py
    # Paste your Groq API key into the sidebar.
"""

import os
import tempfile

import streamlit as st
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Codebase Assistant", page_icon="🧑‍💻", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

# Map file extensions to LangChain's Language enum for language-aware chunking.
EXTENSION_LANGUAGE = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".cpp": Language.CPP,
    ".cc": Language.CPP,
    ".c": Language.CPP,
    ".cs": Language.CSHARP,
    ".php": Language.PHP,
    ".rb": Language.RUBY,
    ".html": Language.HTML,
    ".md": Language.MARKDOWN,
}
CODE_EXTENSIONS = list(EXTENSION_LANGUAGE.keys()) + [".txt", ".json", ".yaml", ".yml", ".css", ".sql"]

SYSTEM_PROMPT = """You are a codebase assistant helping a developer understand a repository. You have
been given retrieved code snippets (with file names and approximate line numbers) relevant to the
question. Answer using ONLY what's in the provided code context — never invent function names,
classes, or APIs that aren't shown to you. If the context doesn't contain enough to answer, say so
plainly and suggest what the developer might search for instead.

Always cite the file name (and line number, if given) for any code you reference, like
(file: app.py, line ~42). Keep answers precise and technical — this is for a developer audience.

Code context:
{context}
"""

DEBUG_PROMPT = """You are a debugging assistant. A developer has hit an error in their codebase.
Using ONLY the retrieved code context below (plus the error/traceback they provided), suggest:
1. The most likely root cause(s) of this error, grounded in the actual code shown
2. A specific, actionable fix or next debugging step
3. Any other spot in the shown code that looks related or suspicious

If the retrieved code doesn't seem to explain the error, say so honestly rather than guessing
generically — a wrong grounded guess is more useful to flag as uncertain than a confident-sounding
generic answer.

Retrieved code context:
{context}

Error / traceback reported by the developer:
{error_text}
"""


# --------------------------------------------------------------------------
# Code-aware ingestion
# --------------------------------------------------------------------------
def get_splitter(extension: str):
    language = EXTENSION_LANGUAGE.get(extension)
    if language is not None:
        return RecursiveCharacterTextSplitter.from_language(language=language, chunk_size=1000, chunk_overlap=150)
    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def chunk_file(filename: str, content: str) -> list[Document]:
    extension = os.path.splitext(filename)[1].lower()
    splitter = get_splitter(extension)
    chunks = splitter.split_text(content)

    docs = []
    search_from = 0
    for chunk in chunks:
        # Approximate starting line number by locating this chunk in the original content.
        idx = content.find(chunk, search_from)
        if idx == -1:
            idx = search_from
        start_line = content.count("\n", 0, idx) + 1
        search_from = max(idx, search_from)

        docs.append(
            Document(
                page_content=chunk,
                metadata={"filename": filename, "language": extension.lstrip("."), "start_line": start_line},
            )
        )
    return docs


def read_uploaded_file(uploaded_file) -> str:
    try:
        return uploaded_file.getvalue().decode("utf-8")
    except UnicodeDecodeError:
        return uploaded_file.getvalue().decode("latin-1", errors="ignore")


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def format_snippets(docs) -> str:
    parts = []
    for d in docs:
        meta = d.metadata
        tag = f"(file: {meta.get('filename')}, line ~{meta.get('start_line')})"
        parts.append(f"{tag}\n```{meta.get('language', '')}\n{d.page_content}\n```")
    return "\n\n---\n\n".join(parts) if parts else "No relevant code found."


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "vectorstore": None,
    "ingested_files": [],  # list of {"filename", "language", "chunks", "content"}
    "chat_history": [],
    "file_summaries": {},  # filename -> one-line LLM summary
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
    st.caption(f"Model: `{GROQ_MODEL}`  |  Vector store: FAISS (local)")

    st.divider()
    st.header("📁 Upload Codebase Files")
    st.caption("Upload individual source files (drag a whole folder's files at once in most browsers).")
    code_files = st.file_uploader("Source files", type=[e.lstrip(".") for e in CODE_EXTENSIONS], accept_multiple_files=True)

    if st.button("🔄 Ingest Codebase", use_container_width=True):
        if not code_files:
            st.error("Please upload at least one source file.")
        else:
            with st.spinner(f"Chunking and indexing {len(code_files)} file(s)..."):
                try:
                    embeddings = get_embeddings()
                    all_docs = []
                    for f in code_files:
                        content = read_uploaded_file(f)
                        docs = chunk_file(f.name, content)
                        all_docs.extend(docs)
                        extension = os.path.splitext(f.name)[1].lower()
                        st.session_state.ingested_files.append(
                            {"filename": f.name, "language": extension.lstrip("."), "chunks": len(docs), "content": content}
                        )

                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = FAISS.from_documents(all_docs, embeddings)
                    else:
                        st.session_state.vectorstore.add_documents(all_docs)

                    st.success(f"Indexed {len(all_docs)} code chunks from {len(code_files)} file(s).")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    if st.session_state.ingested_files:
        with st.expander(f"📂 Ingested files ({len(st.session_state.ingested_files)})"):
            for f in st.session_state.ingested_files:
                st.markdown(f"- `{f['filename']}` ({f['chunks']} chunks)")

    st.divider()
    if st.button("🗑️ Clear codebase", use_container_width=True):
        st.session_state.vectorstore = None
        st.session_state.ingested_files = []
        st.session_state.chat_history = []
        st.session_state.file_summaries = {}
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🧑‍💻 AI-Powered Codebase Assistant")
st.caption("Ask questions, search for specific functions, or get grounded debug suggestions — all backed by RAG over your actual code.")

tab_chat, tab_search, tab_debug, tab_overview = st.tabs(
    ["💬 Ask the Codebase", "🔍 Function Search", "🐛 Debug Assistant", "📊 Codebase Overview"]
)

# ---- Tab 1: RAG chat --------------------------------------------------------
with tab_chat:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    question = st.chat_input("Ask about the codebase, e.g. 'How does authentication work?'")

    if question:
        st.session_state.chat_history.append(("user", question))
        if not st.session_state.groq_api_key:
            answer = "⚠️ Please provide a Groq API key in the sidebar."
        elif st.session_state.vectorstore is None:
            answer = "⚠️ Please ingest codebase files in the sidebar first."
        else:
            with st.spinner("Searching code and reasoning..."):
                try:
                    docs = st.session_state.vectorstore.similarity_search(question, k=6)
                    context = format_snippets(docs)
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                    answer = llm.invoke(SYSTEM_PROMPT.format(context=context) + f"\n\nDeveloper's question: {question}").content.strip()
                except Exception as e:
                    answer = f"⚠️ Something went wrong: {e}"
        st.session_state.chat_history.append(("assistant", answer))
        st.rerun()

# ---- Tab 2: Function-level search (pure retrieval, no LLM) -----------------
with tab_search:
    st.subheader("🔍 Function-Level Search")
    st.caption("Direct semantic search over code chunks — returns exact snippets with file + approximate line, no LLM paraphrasing.")
    search_query = st.text_input("Search for a function, class, or concept", placeholder="e.g. parse_resume, handle_login, retry logic")
    search_k = st.slider("Results to show", 1, 20, 8)

    if st.button("Search", type="primary"):
        if st.session_state.vectorstore is None:
            st.warning("⚠️ Please ingest codebase files in the sidebar first.")
        elif not search_query:
            st.warning("⚠️ Please enter a search term.")
        else:
            results = st.session_state.vectorstore.similarity_search_with_score(search_query, k=search_k)
            for doc, score in results:
                meta = doc.metadata
                with st.container(border=True):
                    st.markdown(f"**`{meta.get('filename')}`** — line ~{meta.get('start_line')} — relevance score: {score:.3f} (lower = closer)")
                    st.code(doc.page_content, language=meta.get("language", "text"))

# ---- Tab 3: Debug Assistant -------------------------------------------------
with tab_debug:
    st.subheader("🐛 Debug Assistant")
    st.caption("Paste an error message or traceback. The assistant retrieves related code from your ingested files to ground its suggestions.")
    error_text = st.text_area("Error message / traceback", height=150, placeholder="Paste the full error or traceback here...")

    if st.button("🩺 Diagnose", type="primary"):
        if not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif st.session_state.vectorstore is None:
            st.warning("⚠️ Please ingest codebase files in the sidebar first.")
        elif not error_text.strip():
            st.warning("⚠️ Please paste an error message or traceback.")
        else:
            with st.spinner("Retrieving related code and diagnosing..."):
                try:
                    docs = st.session_state.vectorstore.similarity_search(error_text, k=6)
                    context = format_snippets(docs)
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                    diagnosis = llm.invoke(DEBUG_PROMPT.format(context=context, error_text=error_text)).content.strip()
                    st.markdown(diagnosis)
                    with st.expander("📄 Retrieved code used for this diagnosis"):
                        st.markdown(context)
                except Exception as e:
                    st.error(f"Diagnosis failed: {e}")

# ---- Tab 4: Codebase Overview -----------------------------------------------
with tab_overview:
    st.subheader("📊 Codebase Overview")
    if not st.session_state.ingested_files:
        st.caption("Nothing ingested yet — upload files in the sidebar.")
    else:
        # Language breakdown
        lang_counts = {}
        for f in st.session_state.ingested_files:
            lang_counts[f["language"] or "other"] = lang_counts.get(f["language"] or "other", 0) + 1
        st.bar_chart(lang_counts)

        if st.button("📝 Generate file summaries"):
            if not st.session_state.groq_api_key:
                st.warning("⚠️ Please provide a Groq API key in the sidebar.")
            else:
                with st.spinner("Summarizing each file..."):
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                    for f in st.session_state.ingested_files:
                        if f["filename"] in st.session_state.file_summaries:
                            continue
                        prompt = (
                            f"In ONE concise sentence, summarize what this code file does. "
                            f"File: {f['filename']}\n\n{f['content'][:3000]}"
                        )
                        try:
                            summary = llm.invoke(prompt).content.strip()
                        except Exception as e:
                            summary = f"(Summary failed: {e})"
                        st.session_state.file_summaries[f["filename"]] = summary

        for f in st.session_state.ingested_files:
            with st.container(border=True):
                st.markdown(f"**`{f['filename']}`** — {f['chunks']} chunks — `.{f['language']}`")
                summary = st.session_state.file_summaries.get(f["filename"])
                if summary:
                    st.caption(summary)