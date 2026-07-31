"""
Intelligent Customer Support Knowledge Assistant
--------------------------------------------------
RAG-based chatbot over uploaded FAQs / manuals / tickets.

Tech stack:
    LLM         : Llama (served locally via Ollama, e.g. `ollama run llama3`)
    Embeddings  : sentence-transformers/all-MiniLM-L6-v2
    Vector DB   : Pinecone
    Framework   : LangChain
    UI          : Streamlit

Run:
    pip install streamlit langchain langchain-community langchain-pinecone \
                pinecone-client sentence-transformers pypdf tiktoken
    export PINECONE_API_KEY="your-pinecone-key"
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from pinecone import Pinecone, ServerlessSpec

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.llms import Ollama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Customer Support Assistant", page_icon="💬", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384  # dimension of all-MiniLM-L6-v2
PINECONE_INDEX_NAME = "customer-support-kb"
LLAMA_MODEL = "llama3"  # served via Ollama


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def get_pinecone_client(api_key: str):
    return Pinecone(api_key=api_key)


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
    """Save uploaded file to a temp path and load it with the right loader."""
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    if suffix == ".pdf":
        loader = PyPDFLoader(tmp_path)
    elif suffix == ".csv":
        loader = CSVLoader(tmp_path)
    elif suffix in (".docx", ".doc"):
        loader = UnstructuredWordDocumentLoader(tmp_path)
    else:  # .txt, .md, tickets etc.
        loader = TextLoader(tmp_path, encoding="utf-8")

    docs = loader.load()
    for d in docs:
        d.metadata["source"] = uploaded_file.name
    return docs


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, text)
if "chain" not in st.session_state:
    st.session_state.chain = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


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
    st.header("📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload FAQs, manuals, tickets",
        type=["txt", "md", "pdf", "csv", "docx"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk size", 200, 2000, 800, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 100, step=50)

    if st.button("🔄 Ingest documents", use_container_width=True):
        if not pinecone_api_key:
            st.error("Please provide a Pinecone API key.")
        elif not uploaded_files:
            st.error("Please upload at least one file.")
        else:
            # Make the key available to any component that reads it from the
            # environment (PineconeVectorStore.from_documents does this).
            os.environ["PINECONE_API_KEY"] = pinecone_api_key

            with st.spinner("Processing and indexing documents..."):
                # Load + split
                all_docs = []
                for f in uploaded_files:
                    all_docs.extend(load_document(f))

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                chunks = splitter.split_documents(all_docs)

                # Embeddings + Pinecone index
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

                # Build conversational RAG chain with memory
                llm = Ollama(model=LLAMA_MODEL, temperature=0.2)
                memory = ConversationBufferMemory(
                    memory_key="chat_history", return_messages=True, output_key="answer"
                )
                st.session_state.chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
                    memory=memory,
                    return_source_documents=True,
                )

            st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main chat UI
# --------------------------------------------------------------------------
st.title("💬 Intelligent Customer Support Knowledge Assistant")
st.caption("Ask questions grounded in your uploaded FAQs, manuals, and tickets.")

for role, text in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(text)

query = st.chat_input("Ask a question about your knowledge base...")

if query:
    st.session_state.chat_history.append(("user", query))
    with st.chat_message("user"):
        st.markdown(query)

    if st.session_state.chain is None:
        answer = "⚠️ Please upload documents and click **Ingest documents** in the sidebar first."
        sources = []
    else:
        with st.spinner("Thinking..."):
            result = st.session_state.chain({"question": query})
            answer = result["answer"]
            sources = result.get("source_documents", [])

    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            with st.expander("📄 Sources"):
                seen = set()
                for doc in sources:
                    src = doc.metadata.get("source", "unknown")
                    if src not in seen:
                        seen.add(src)
                        st.markdown(f"- **{src}**")

    st.session_state.chat_history.append(("assistant", answer))