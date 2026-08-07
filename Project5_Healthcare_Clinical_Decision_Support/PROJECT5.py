"""
Project 5: Healthcare Clinical Decision Support (Non-diagnostic)
--------------------------------------------------------------------------
Helps clinicians retrieve relevant research papers and clinical guidelines,
and get evidence-backed, citation-grounded answers. This is explicitly a
NON-DIAGNOSTIC tool: it does not diagnose patients, recommend treatment for
a specific individual, or replace clinical judgment. It answers questions
about the published literature/guidelines it has ingested, always citing
its sources.

Why FAISS instead of a cloud vector DB:
    Healthcare content often can't leave institutional infrastructure for
    compliance reasons. FAISS runs entirely locally (no external vector DB
    account, no data transmitted to a third-party vector store), which is a
    more realistic fit for a clinical-adjacent tool than a cloud service —
    the same reasoning many real healthcare RAG deployments use.

Key features:
    1. Paper ingestion from PubMed — searches PubMed via NCBI's free
       E-utilities API, fetches titles/abstracts/authors/journal/year, and
       indexes them with full metadata (including a direct PubMed link).
    2. Manual guideline ingestion — clinical guideline PDFs/DOCX/TXT can
       also be uploaded directly (PubMed doesn't host most guidelines).
    3. Evidence-backed, citation-grounded answers — every answer must cite
       the PMID/source of every claim; the system prompt explicitly forbids
       answering from general knowledge not grounded in retrieved evidence.
    4. Non-diagnostic safety guardrails — the assistant refuses to diagnose
       a described patient or recommend individualized treatment, redirecting
       instead to what the literature says in general, with a standing
       disclaimer on every response.
    5. Evidence Library tab — browse everything ingested, with clickable
       PubMed links.

Tech stack:
    LLM         : Groq (Llama 3.1)
    RAG         : LangChain + FAISS (local, persisted to disk) + sentence-
                  transformers embeddings
    Ingestion   : NCBI PubMed E-utilities (esearch/efetch) + PDF/DOCX/TXT
                  loaders for guidelines
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run PROJECT5.py
    # Paste your Groq API key into the sidebar.
"""

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import streamlit as st

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Clinical Evidence Assistant", page_icon="🩺", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
FAISS_INDEX_DIR = Path("faiss_index")
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

DISCLAIMER = (
    "⚠️ **Non-diagnostic tool.** This assistant summarizes published research and guidelines only. "
    "It does not diagnose patients, recommend individualized treatment, or replace clinical judgment. "
    "Always verify against primary sources and use professional judgment."
)

SYSTEM_PROMPT = """You are a clinical evidence assistant helping licensed clinicians find and
understand published research and guidelines. You are STRICTLY NON-DIAGNOSTIC.

Rules you must always follow:
1. Answer ONLY using the provided evidence context below. Never use outside/general medical
   knowledge to fill gaps. If the context doesn't answer the question, say so explicitly.
2. EVERY factual claim must be followed by a citation tag in the form (PMID: XXXXXXX) or
   (Source: <document name>) matching the evidence provided. Never state a claim without one.
3. If the user describes a specific patient's symptoms and asks for a diagnosis, what the patient
   "has", or an individualized treatment recommendation, DO NOT provide one. Instead, explain that
   you cannot diagnose or recommend individualized treatment, and offer to summarize what the
   general literature says about the relevant condition/topic instead.
4. When evidence conflicts or is limited, say so explicitly rather than presenting a false
   consensus. Note the study type (RCT, meta-analysis, case study, guideline, etc.) when the
   context makes it identifiable, since this affects evidence strength.
5. Keep answers organized, precise, and appropriately hedged — this is for clinical research
   support, not casual conversation.

Evidence context:
{context}
"""


# --------------------------------------------------------------------------
# PubMed ingestion
# --------------------------------------------------------------------------
def pubmed_search(query: str, max_results: int) -> list[str]:
    """Return a list of PubMed IDs (PMIDs) matching the query."""
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        # NCBI recommends identifying your tool to reduce anonymous rate-limiting.
        "tool": "clinical-evidence-assistant",
        "email": "noreply@example.com",
    }
    resp = requests.get(PUBMED_ESEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if "esearchresult" not in data:
        raise ValueError(f"Unexpected PubMed response: {data}")
    result = data["esearchresult"]
    if "ERROR" in result:
        raise ValueError(f"PubMed search error: {result['ERROR']}")
    return result.get("idlist", [])


def pubmed_fetch(pmids: list[str]) -> list[dict]:
    """Fetch title/abstract/authors/journal/year for a list of PMIDs.
    Papers without a usable abstract are still included (title-only), since
    excluding them silently was causing 'No abstracts found' even when the
    search itself succeeded."""
    if not pmids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": "clinical-evidence-assistant",
        "email": "noreply@example.com",
    }
    resp = requests.get(PUBMED_EFETCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    papers = []
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        pmid = pmid_el.text if pmid_el is not None else "unknown"

        title_el = article.find(".//ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else "(No title)"

        abstract_parts = article.findall(".//AbstractText")
        abstract = " ".join("".join(a.itertext()).strip() for a in abstract_parts) if abstract_parts else ""
        if not abstract:
            abstract = "(No abstract available for this article — title only.)"

        journal_el = article.find(".//Journal/Title")
        journal = journal_el.text if journal_el is not None else "Unknown journal"

        year_el = article.find(".//PubDate/Year")
        year = year_el.text if year_el is not None else article.findtext(".//PubDate/MedlineDate", "Unknown year")

        authors = []
        for author in article.findall(".//AuthorList/Author"):
            last = author.findtext("LastName", "")
            initials = author.findtext("Initials", "")
            if last:
                authors.append(f"{last} {initials}".strip())
        author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")

        papers.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "year": year,
                "authors": author_str,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        )
    return papers


def papers_to_documents(papers: list[dict]) -> list[Document]:
    docs = []
    for p in papers:
        content = f"Title: {p['title']}\n\nAbstract: {p['abstract']}"
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source_type": "pubmed",
                    "pmid": p["pmid"],
                    "title": p["title"],
                    "journal": p["journal"],
                    "year": p["year"],
                    "authors": p["authors"],
                    "url": p["url"],
                },
            )
        )
    return docs


# --------------------------------------------------------------------------
# Guideline document ingestion (PDF/DOCX/TXT)
# --------------------------------------------------------------------------
def load_guideline_file(uploaded_file) -> list[Document]:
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
        d.metadata.update({"source_type": "guideline", "title": uploaded_file.name, "url": ""})
    return docs


# --------------------------------------------------------------------------
# Vector store helpers (FAISS, persisted locally)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def load_or_create_faiss(new_docs: list[Document]):
    embeddings = get_embeddings()
    if FAISS_INDEX_DIR.exists():
        vs = FAISS.load_local(str(FAISS_INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
        if new_docs:
            vs.add_documents(new_docs)
    else:
        if not new_docs:
            return None
        vs = FAISS.from_documents(new_docs, embeddings)
    vs.save_local(str(FAISS_INDEX_DIR))
    return vs


def load_existing_faiss():
    if not FAISS_INDEX_DIR.exists():
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(str(FAISS_INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


def format_evidence(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        meta = d.metadata
        if meta.get("source_type") == "pubmed":
            tag = f"(PMID: {meta.get('pmid')}) {meta.get('title')} — {meta.get('journal')}, {meta.get('year')}"
        else:
            tag = f"(Source: {meta.get('title')})"
        parts.append(f"{tag}\n{d.page_content[:800]}")
    return "\n\n---\n\n".join(parts)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "vectorstore": None,
    "library": [],  # list of metadata dicts for everything ingested this session (persists across reruns)
    "chat_history": [],
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

if st.session_state.vectorstore is None:
    st.session_state.vectorstore = load_existing_faiss()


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
    st.header("🔬 Ingest from PubMed")
    pubmed_query = st.text_input("PubMed search query", placeholder="e.g. GLP-1 agonists cardiovascular outcomes")
    max_results = st.slider("Max papers to fetch", 1, 20, 8)

    if st.button("🔎 Search & Ingest PubMed", use_container_width=True):
        if not pubmed_query:
            st.error("Please enter a search query.")
        else:
            with st.spinner("Searching PubMed and fetching abstracts..."):
                try:
                    pmids = pubmed_search(pubmed_query, max_results)
                    if not pmids:
                        st.warning(
                            f"PubMed found 0 results for \"{pubmed_query}\". Try a broader or "
                            "differently-worded query (e.g. fewer terms, no special characters)."
                        )
                    else:
                        papers = pubmed_fetch(pmids)
                        if not papers:
                            st.warning(f"Found {len(pmids)} matching PMIDs but couldn't parse their details. Try again.")
                        else:
                            docs = papers_to_documents(papers)
                            vs = load_or_create_faiss(docs)
                            st.session_state.vectorstore = vs
                            for p in papers:
                                st.session_state.library.append(
                                    {"title": p["title"], "type": "PubMed", "detail": f"PMID {p['pmid']} — {p['journal']} ({p['year']})", "url": p["url"]}
                                )
                            st.success(f"Ingested {len(papers)} paper(s) from PubMed.")
                except Exception as e:
                    st.error(f"PubMed ingestion failed: {e}")

    st.divider()
    st.header("📋 Upload Guidelines")
    guideline_files = st.file_uploader("Clinical guideline documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size (guidelines)", 300, 2000, 800, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 100, step=50)

    if st.button("📥 Ingest Guidelines", use_container_width=True):
        if not guideline_files:
            st.error("Please upload at least one guideline document.")
        else:
            with st.spinner("Ingesting guideline documents..."):
                try:
                    all_docs = []
                    for f in guideline_files:
                        all_docs.extend(load_guideline_file(f))
                    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    chunks = splitter.split_documents(all_docs)
                    vs = load_or_create_faiss(chunks)
                    st.session_state.vectorstore = vs
                    for f in guideline_files:
                        st.session_state.library.append({"title": f.name, "type": "Guideline", "detail": "Uploaded document", "url": ""})
                    st.success(f"Ingested {len(chunks)} chunks from {len(guideline_files)} document(s).")
                except Exception as e:
                    st.error(f"Guideline ingestion failed: {e}")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🩺 Clinical Evidence Assistant")
st.info(DISCLAIMER)

tab_chat, tab_library = st.tabs(["💬 Ask the Evidence", "📚 Evidence Library"])

# ---- Tab 1: Evidence-grounded chat ------------------------------------------
with tab_chat:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    question = st.chat_input("Ask a question grounded in the ingested papers/guidelines...")

    if question:
        st.session_state.chat_history.append(("user", question))

        if not st.session_state.groq_api_key:
            answer = "⚠️ Please provide a Groq API key in the sidebar."
        elif st.session_state.vectorstore is None:
            answer = "⚠️ Please ingest papers from PubMed or upload guidelines in the sidebar first."
        else:
            with st.spinner("Retrieving evidence and reasoning..."):
                try:
                    docs = st.session_state.vectorstore.similarity_search(question, k=6)
                    context = format_evidence(docs)
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                    full_prompt = SYSTEM_PROMPT.format(context=context) + f"\n\nClinician's question: {question}"
                    answer = llm.invoke(full_prompt).content.strip()
                    answer += f"\n\n---\n{DISCLAIMER}"
                except Exception as e:
                    answer = f"⚠️ Something went wrong: {e}"

        st.session_state.chat_history.append(("assistant", answer))
        st.rerun()

# ---- Tab 2: Evidence library --------------------------------------------------
with tab_library:
    st.subheader("📚 Ingested Evidence")
    if not st.session_state.library:
        st.caption("Nothing ingested yet this session — search PubMed or upload guidelines in the sidebar.")
    else:
        for item in st.session_state.library:
            with st.container(border=True):
                if item["url"]:
                    st.markdown(f"**[{item['title']}]({item['url']})** — {item['type']}")
                else:
                    st.markdown(f"**{item['title']}** — {item['type']}")
                st.caption(item["detail"])