"""
AI Legal Document Analyzer
--------------------------------------------------
Helps lawyers summarize documents, extract clauses (risks / obligations),
run semantic search across a document set, and get explainable answers
(with cited source passages) to natural-language questions.

Tech stack:
    LLM         : Llama (served locally via Ollama, e.g. `ollama run llama3`)
    Embeddings  : sentence-transformers/all-MiniLM-L6-v2
    Vector DB   : Pinecone
    Framework   : LangChain
    PDF loaders : PyPDFLoader, UnstructuredWordDocumentLoader
    UI          : Streamlit

Run:
    pip install streamlit langchain langchain-community langchain-pinecone \
                pinecone-client sentence-transformers pypdf unstructured tiktoken
    export PINECONE_API_KEY="your-pinecone-key"
    ollama serve            # in a separate terminal
    ollama pull llama3      # one-time model download
    streamlit run legal_document_analyzer_app.py
"""

import os
import tempfile

import streamlit as st
from pinecone import Pinecone, ServerlessSpec

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain, LLMChain
from langchain.prompts import PromptTemplate


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Legal Document Analyzer", page_icon="⚖️", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
PINECONE_INDEX_NAME = "legal-doc-analyzer"
LLAMA_MODEL = "llama3"

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a careful legal-document assistant helping a lawyer.
Answer the question using ONLY the context passages below. If the context
does not contain the answer, say so plainly instead of guessing.

After your answer, add a short "Reasoning" section explaining which parts
of the context led to your conclusion, so the answer is explainable.

Context:
{context}

Question: {question}

Answer:""",
)

CLAUSE_PROMPT = PromptTemplate(
    input_variables=["text"],
    template="""You are a legal analyst. Read the contract excerpt below and extract:

1. **Obligations** — concrete duties each party must perform (who owes what, to whom, by when).
2. **Risk Clauses** — indemnification, liability caps/waivers, penalties, termination-for-cause,
   auto-renewal, exclusivity, non-compete, or anything unusually one-sided.
3. **Key Dates / Deadlines** — effective dates, notice periods, renewal windows.

If a category has nothing relevant, write "None found." Be concise and use bullet points,
quoting short (under 15 words) snippets only where it clarifies the clause.

Contract excerpt:
{text}

Extraction:""",
)


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def get_pinecone_client(api_key: str):
    return Pinecone(api_key=api_key)


@st.cache_resource(show_spinner=False)
def get_llm():
    return Ollama(model=LLAMA_MODEL, temperature=0.1)


def ensure_index(pc: Pinecone, index_name: str, dim: int):
    existing = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(index_name)


def load_document(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    if suffix == ".pdf":
        loader = PyPDFLoader(tmp_path)
    elif suffix in (".docx", ".doc"):
        loader = UnstructuredWordDocumentLoader(tmp_path)
    else:  # .txt
        loader = TextLoader(tmp_path, encoding="utf-8")

    docs = loader.load()
    for d in docs:
        d.metadata["source"] = uploaded_file.name
    return docs


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
for key, default in [
    ("chat_history", []),
    ("chain", None),
    ("vectorstore", None),
    ("raw_docs", {}),  # filename -> full concatenated text (for clause extraction)
    ("last_sources", []),  # source docs for the most recent Q&A answer
]:
    if key not in st.session_state:
        st.session_state[key] = default


# --------------------------------------------------------------------------
# Sidebar: setup + ingestion
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")
    pinecone_api_key = st.text_input(
        "Pinecone API Key",
        value=os.environ.get("PINECONE_API_KEY", ""),
        type="password",
    )

    st.divider()
    st.header("📄 Legal Documents")
    uploaded_files = st.file_uploader(
        "Upload contracts / agreements",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk size", 300, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, step=50)

    if st.button("🔄 Ingest documents", use_container_width=True):
        if not pinecone_api_key:
            st.error("Please provide a Pinecone API key.")
        elif not uploaded_files:
            st.error("Please upload at least one document.")
        else:
            os.environ["PINECONE_API_KEY"] = pinecone_api_key

            with st.spinner("Parsing and indexing documents..."):
                all_docs = []
                for f in uploaded_files:
                    docs = load_document(f)
                    all_docs.extend(docs)
                    # keep full text per file for clause extraction
                    st.session_state.raw_docs[f.name] = "\n".join(d.page_content for d in docs)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                chunks = splitter.split_documents(all_docs)

                embeddings = get_embeddings()
                pc = get_pinecone_client(pinecone_api_key)
                ensure_index(pc, PINECONE_INDEX_NAME, EMBED_DIM)

                vectorstore = PineconeVectorStore.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    index_name=PINECONE_INDEX_NAME,
                    pinecone_api_key=pinecone_api_key,
                )
                st.session_state.vectorstore = vectorstore

                memory = ConversationBufferMemory(
                    memory_key="chat_history", return_messages=True, output_key="answer"
                )
                st.session_state.chain = ConversationalRetrievalChain.from_llm(
                    llm=get_llm(),
                    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
                    memory=memory,
                    return_source_documents=True,
                    combine_docs_chain_kwargs={"prompt": QA_PROMPT},
                )

            st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} document(s).")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main layout: two tabs — Semantic Q&A and Clause Extraction
# --------------------------------------------------------------------------
st.title("⚖️ AI Legal Document Analyzer")
st.caption("Semantic search, explainable Q&A, and clause/risk extraction over your uploaded documents.")

tab_qa, tab_clauses = st.tabs(["💬 Ask & Search", "🔍 Clause & Risk Extraction"])

# ---- Tab 1: Conversational semantic search / Q&A -------------------------
with tab_qa:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

# chat_input must live OUTSIDE any tab/container so Streamlit pins it to the
# bottom of the page instead of rendering it inline within the tab's flow.
query = st.chat_input("Ask a question about your legal documents...")

if query:
    st.session_state.chat_history.append(("user", query))

    if st.session_state.chain is None:
        answer = "⚠️ Please upload documents and click **Ingest documents** in the sidebar first."
        sources = []
    else:
        with st.spinner("Analyzing..."):
            result = st.session_state.chain({"question": query})
            answer = result["answer"]
            sources = result.get("source_documents", [])

    st.session_state.chat_history.append(("assistant", answer))
    st.session_state.last_sources = sources
    st.rerun()

# Render the latest answer's sources inside the Q&A tab (after rerun, so the
# chat_message loop above already shows the new user + assistant turns).
with tab_qa:
    if st.session_state.chat_history and st.session_state.get("last_sources"):
        with st.expander("📄 Source passages (explainability)", expanded=False):
            for i, doc in enumerate(st.session_state.last_sources, 1):
                src = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "?")
                st.markdown(f"**{i}. {src}** (page {page})")
                st.caption(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))

# ---- Tab 2: Clause / risk / obligation extraction -------------------------
with tab_clauses:
    if not st.session_state.raw_docs:
        st.info("Upload and ingest documents in the sidebar to enable clause extraction.")
    else:
        selected_doc = st.selectbox("Select a document", list(st.session_state.raw_docs.keys()))

        if st.button("Extract clauses, risks & obligations"):
            with st.spinner("Extracting clauses..."):
                llm = get_llm()
                clause_chain = LLMChain(llm=llm, prompt=CLAUSE_PROMPT)

                full_text = st.session_state.raw_docs[selected_doc]
                # Guard against very long documents by chunking the extraction pass too
                splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
                text_chunks = splitter.split_text(full_text)

                results = []
                progress = st.progress(0.0)
                for i, chunk in enumerate(text_chunks):
                    out = clause_chain.run(text=chunk)
                    results.append(out)
                    progress.progress((i + 1) / len(text_chunks))

            st.subheader(f"Extraction results — {selected_doc}")
            for i, res in enumerate(results, 1):
                with st.expander(f"Section {i} of {len(results)}", expanded=(len(results) == 1)):
                    st.markdown(res)