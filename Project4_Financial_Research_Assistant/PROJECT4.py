"""
Project 4: Financial Research Assistant
--------------------------------------------------------------------------
An agentic research assistant for analyzing financial filings (10-K, 10-Q),
earnings call transcripts, and news articles. Unlike a plain RAG chatbot,
this project uses a real LangChain-ecosystem AGENT (via LangGraph's
tool-calling ReAct agent) that decides which of several specialized tools to
call — semantic search with metadata filtering, cross-period comparison,
trend retrieval, and risk-factor retrieval — then reasons over the results
itself, rather than following one fixed retrieval->answer pipeline.

Enhancements over the base spec ("query filings, summarize trends, risk
analysis"):
    1. Metadata-tagged ingestion — every filing is tagged with company,
       filing type (10-K/10-Q/Earnings Call/News), and period (e.g. "Q3
       FY2025"), enabling precise filtered retrieval instead of blind
       semantic search across everything.
    2. A real multi-tool AGENT — the assistant chooses between
       search_filings, compare_periods, get_risk_factors, and
       list_ingested_filings tools autonomously, and can chain multiple
       tool calls to answer one question (e.g. "how did risk factors change
       between Q1 and Q3?" triggers two filtered retrievals + a comparison).
    3. Structured Risk Dashboard — a dedicated tab asks the LLM to return
       risk items as structured JSON (category, severity, description),
       rendered as color-coded severity cards instead of a wall of text.
    4. Trend Summary tab — retrieves a topic/metric across ALL ingested
       periods for a company and produces a structured period-by-period
       summary highlighting increases/decreases/inflection points.

Tech stack:
    LLM         : Groq (Llama 3.1) — tool-calling capable
    Agent       : LangGraph prebuilt ReAct-style tool-calling agent
    RAG         : LangChain + Chroma Cloud + sentence-transformers embeddings
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run PROJECT4.py
    # Paste your Chroma Cloud credentials and Groq API key into the sidebar.
"""

import json
import os
import re
import tempfile

import chromadb
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Financial Research Assistant", page_icon="📊", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "financial-research-assistant")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

FILING_TYPES = ["10-K", "10-Q", "Earnings Call Transcript", "News Article", "Other"]
SEVERITY_COLORS = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}

AGENT_SYSTEM_PROMPT = """You are a financial research assistant analyzing company filings, earnings
call transcripts, and news articles. You have tools to search ingested documents.

Company names and periods must match EXACTLY as stored (e.g. "Solstice Robotics", "Q3 FY2025") for
filtered searches to work. If you're not certain of the exact company name or period string, call
list_ingested_filings FIRST to see what's actually available, then use those exact strings in your
other tool calls. If a filtered search still comes back empty, the tools automatically fall back to
an unfiltered semantic search and will tell you this happened — treat that fallback content with a
bit more caution since it wasn't confirmed to be from the exact filing/period requested.

Always ground your answers in what the tools return — never invent financial figures, dates, or
claims. If a tool returns nothing relevant even after fallback, say so honestly rather than
guessing. When comparing periods or summarizing trends, be specific about which filing/period each
fact came from. Keep answers well-organized with bullet points for multi-part answers."""


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_chroma_cloud_client(api_key: str, tenant: str, database: str):
    # Strip whitespace/newlines that can sneak in from copy-paste and break
    # HTTP header validation ("Invalid token. Must contain only ASCII
    # letters, digits, and punctuation.").
    return chromadb.CloudClient(api_key=api_key.strip(), tenant=tenant.strip(), database=database.strip())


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
    return loader.load()


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "chroma_api_key": os.environ.get("CHROMA_API_KEY", ""),
    "chroma_tenant": os.environ.get("CHROMA_TENANT", ""),
    "chroma_database": os.environ.get("CHROMA_DATABASE", ""),
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "vectorstore": None,
    "ingested_filings": [],  # list of {"company", "filing_type", "period", "filename"}
    "chat_history": [],
    "agent": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# --------------------------------------------------------------------------
# Agent tools — built fresh per request via a factory function so they close
# over local variables (vectorstore, ingested_filings) instead of reading
# st.session_state from inside tool execution. LangGraph/LangChain tool
# calls can run on a worker thread, and Streamlit's session_state is only
# safely accessible from the main script thread — reading it from a tool
# raises "st.session_state has no attribute ...". Closures sidestep this
# entirely since no session_state lookup happens at call time.
# --------------------------------------------------------------------------
# Groq's free tier caps tokens-per-minute (e.g. 6000 TPM for llama-3.1-8b-instant).
# Roughly 4 characters ~= 1 token, so keep total retrieved context well under that
# budget, leaving room for the system prompt, chat history, and the model's own
# response. These caps trade some retrieval breadth for staying under the limit.
MAX_CHARS_PER_CHUNK = 500
MAX_TOTAL_CONTEXT_CHARS = 6000


def _format_docs(docs) -> str:
    if not docs:
        return "No relevant content found for this query."
    parts = []
    total_len = 0
    for d in docs:
        meta = d.metadata
        tag = f"[{meta.get('company', '?')} | {meta.get('filing_type', '?')} | {meta.get('period', '?')}]"
        content = d.page_content[:MAX_CHARS_PER_CHUNK]
        if len(d.page_content) > MAX_CHARS_PER_CHUNK:
            content += "... [truncated]"
        piece = f"{tag}\n{content}"
        if total_len + len(piece) > MAX_TOTAL_CONTEXT_CHARS:
            parts.append("[Additional results omitted to stay within token limits.]")
            break
        parts.append(piece)
        total_len += len(piece)
    return "\n\n---\n\n".join(parts)


def build_tools(vectorstore, ingested_filings: list[dict]):
    def _search_with_fallback(query: str, filters: dict, k: int) -> tuple[list, bool]:
        """Try a filtered search first; if it returns nothing (likely because the agent's guessed
        company/period string doesn't exactly match the metadata typed in at ingestion), fall back
        to an unfiltered semantic search so the agent still gets useful content instead of a dead
        end. Returns (docs, used_fallback)."""
        where = {"$and": [{k_: v} for k_, v in filters.items()]} if len(filters) > 1 else (filters or None)
        docs = vectorstore.similarity_search(query, k=k, filter=where)
        if docs or not filters:
            return docs, False
        # Fallback: drop filters entirely and rely on semantic relevance alone
        docs = vectorstore.similarity_search(query, k=k)
        return docs, True

    @tool
    def search_filings(query: str, company: str = "", filing_type: str = "", period: str = "") -> str:
        """Semantically search ingested financial filings/transcripts/news for relevant content.
        Optionally filter by company name, filing_type (10-K, 10-Q, Earnings Call Transcript, News
        Article, Other), and/or period (e.g. 'Q3 FY2025'). Leave a filter blank to not restrict by it.
        Use this for general questions about what a filing says."""
        if vectorstore is None:
            return "No documents have been ingested yet."
        filters = {}
        if company:
            filters["company"] = company
        if filing_type:
            filters["filing_type"] = filing_type
        if period:
            filters["period"] = period
        docs, used_fallback = _search_with_fallback(query, filters, k=5)
        note = (
            "\n\n(Note: no exact metadata match for the requested filter — showing best semantic "
            "matches across all ingested documents instead. Double-check company/period spelling "
            "against list_ingested_filings if this looks wrong.)\n\n"
            if used_fallback else ""
        )
        return note + _format_docs(docs)

    @tool
    def get_risk_factors(company: str = "", period: str = "") -> str:
        """Retrieve risk-factor-related content (risks, uncertainties, challenges, threats) for a
        company and/or period. Use this specifically for risk analysis questions."""
        if vectorstore is None:
            return "No documents have been ingested yet."
        filters = {}
        if company:
            filters["company"] = company
        if period:
            filters["period"] = period
        docs, used_fallback = _search_with_fallback(
            "risk factors, risks, uncertainties, challenges, litigation, regulatory concerns, competitive threats",
            filters, k=6,
        )
        note = (
            "\n\n(Note: no exact metadata match for the requested filter — showing best semantic "
            "matches across all ingested documents instead.)\n\n"
            if used_fallback else ""
        )
        return note + _format_docs(docs)

    @tool
    def compare_periods(topic: str, company: str, period_a: str, period_b: str) -> str:
        """Retrieve content about a topic/metric for TWO different periods of the SAME company, so it
        can be compared. Use this for questions like 'how did X change between Q1 and Q3'."""
        if vectorstore is None:
            return "No documents have been ingested yet."
        docs_a, fb_a = _search_with_fallback(topic, {"company": company, "period": period_a}, k=4)
        docs_b, fb_b = _search_with_fallback(topic, {"company": company, "period": period_b}, k=4)
        warn_a = " (no exact match — showing closest semantic matches instead)" if fb_a else ""
        warn_b = " (no exact match — showing closest semantic matches instead)" if fb_b else ""
        return (
            f"=== {period_a}{warn_a} ===\n{_format_docs(docs_a)}\n\n"
            f"=== {period_b}{warn_b} ===\n{_format_docs(docs_b)}"
        )

    @tool
    def list_ingested_filings() -> str:
        """List every filing/transcript/article currently ingested, with its company, filing type,
        and period. Use this to check what data is available before searching."""
        if not ingested_filings:
            return "No documents have been ingested yet."
        lines = [
            f"- {f['company']} | {f['filing_type']} | {f['period']} | ({f['filename']})"
            for f in ingested_filings
        ]
        return "\n".join(lines)

    return [search_filings, get_risk_factors, compare_periods, list_ingested_filings]


def build_agent(groq_api_key: str, vectorstore, ingested_filings: list[dict]):
    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=groq_api_key, temperature=0.1)
    tools = build_tools(vectorstore, ingested_filings)
    return create_react_agent(llm, tools, prompt=AGENT_SYSTEM_PROMPT)


# --------------------------------------------------------------------------
# Sidebar: setup + ingestion
# --------------------------------------------------------------------------
with st.sidebar:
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
    st.session_state.chroma_tenant = st.text_input("Tenant ID", value=st.session_state.chroma_tenant)
    st.session_state.chroma_database = st.text_input("Database name", value=st.session_state.chroma_database)

    st.divider()
    st.header("📄 Ingest Filings")
    st.caption("Upload multiple files at once — each one gets its own company/type/period tag below.")
    company_default = st.text_input("Company name (applies to all files below, editable per file)", placeholder="e.g. Solstice Robotics")
    files = st.file_uploader("Upload file(s)", type=["pdf", "docx", "txt"], accept_multiple_files=True)

    file_metadata = {}
    if files:
        st.caption("Set metadata for each file:")
        for f in files:
            with st.expander(f"📎 {f.name}", expanded=True):
                fc = st.text_input("Company", value=company_default, key=f"company_{f.name}")
                ft = st.selectbox("Filing type", FILING_TYPES, key=f"type_{f.name}")
                fp = st.text_input("Period", placeholder="e.g. Q3 FY2025", key=f"period_{f.name}")
                file_metadata[f.name] = {"company": fc, "filing_type": ft, "period": fp}

    chunk_size = st.slider("Chunk size", 300, 2000, 600, step=100, help="Smaller chunks help stay under Groq's free-tier token-per-minute limit.")
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, step=50)

    if st.button("🔄 Ingest All", use_container_width=True):
        missing_creds = not (st.session_state.chroma_api_key and st.session_state.chroma_tenant and st.session_state.chroma_database)
        incomplete_meta = files and any(
            not (file_metadata[f.name]["company"] and file_metadata[f.name]["period"]) for f in files
        )
        if missing_creds:
            st.error("Please fill in all Chroma Cloud fields.")
        elif not files:
            st.error("Please upload at least one file.")
        elif incomplete_meta:
            st.error("Please fill in company and period for every uploaded file.")
        else:
            with st.spinner(f"Ingesting {len(files)} file(s)..."):
                try:
                    all_docs = []
                    for f in files:
                        meta = file_metadata[f.name]
                        docs = load_document(f)
                        for d in docs:
                            d.metadata.update({**meta, "source": f.name})
                        all_docs.extend(docs)

                    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    chunks = splitter.split_documents(all_docs)

                    embeddings = get_embeddings()
                    chroma_client = get_chroma_cloud_client(
                        st.session_state.chroma_api_key, st.session_state.chroma_tenant, st.session_state.chroma_database
                    )
                    vectorstore = Chroma(
                        client=chroma_client, collection_name=CHROMA_COLLECTION_NAME, embedding_function=embeddings
                    )
                    vectorstore.add_documents(chunks)
                    st.session_state.vectorstore = vectorstore

                    for f in files:
                        meta = file_metadata[f.name]
                        st.session_state.ingested_filings.append(
                            {"company": meta["company"], "filing_type": meta["filing_type"], "period": meta["period"], "filename": f.name}
                        )
                    st.success(f"Ingested {len(chunks)} chunks from {len(files)} file(s).")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    if st.session_state.ingested_filings:
        with st.expander(f"📚 Ingested filings ({len(st.session_state.ingested_filings)})"):
            for f in st.session_state.ingested_filings:
                st.markdown(f"- **{f['company']}** — {f['filing_type']} — {f['period']}")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("📊 Financial Research Assistant")
st.caption("Agent-powered analysis of financial filings, earnings calls, and news — with filtered search, risk analysis, and trend comparison.")

tab_chat, tab_risk, tab_trend = st.tabs(["💬 Research Assistant", "🚨 Risk Dashboard", "📈 Trend Summary"])

# ---- Tab 1: Agent chat ------------------------------------------------------
with tab_chat:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(text)

    query = st.chat_input("Ask about a filing, compare periods, or request a risk summary...")

    if query:
        st.session_state.chat_history.append(("user", query))
        if not st.session_state.groq_api_key:
            answer = "⚠️ Please provide a Groq API key in the sidebar."
        elif st.session_state.vectorstore is None:
            answer = "⚠️ Please ingest at least one filing in the sidebar first."
        else:
            with st.spinner("Researching..."):
                try:
                    agent = build_agent(st.session_state.groq_api_key, st.session_state.vectorstore, st.session_state.ingested_filings)
                    result = agent.invoke({"messages": [HumanMessage(content=query)]})
                    answer = result["messages"][-1].content
                except Exception as e:
                    answer = f"⚠️ Something went wrong: {e}"
        st.session_state.chat_history.append(("assistant", answer))
        st.rerun()

# ---- Tab 2: Structured Risk Dashboard ---------------------------------------
with tab_risk:
    st.subheader("🚨 Risk Dashboard")
    available_companies = sorted({f["company"] for f in st.session_state.ingested_filings})
    available_periods = sorted({f["period"] for f in st.session_state.ingested_filings})

    col1, col2 = st.columns(2)
    with col1:
        risk_company = st.selectbox(
            "Company", ["All"] + available_companies, key="risk_company"
        )
        risk_company = "" if risk_company == "All" else risk_company
    with col2:
        risk_period = st.select_slider(
            "Period", options=["All"] + available_periods, value="All", key="risk_period"
        )
        risk_period = "" if risk_period == "All" else risk_period

    if st.button("Generate Risk Report", type="primary"):
        if not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif st.session_state.vectorstore is None:
            st.warning("⚠️ Please ingest at least one filing in the sidebar first.")
        else:
            with st.spinner("Analyzing risk factors..."):
                tools = build_tools(st.session_state.vectorstore, st.session_state.ingested_filings)
                get_risk_factors = tools[1]  # search_filings, get_risk_factors, compare_periods, list_ingested_filings
                context = get_risk_factors.invoke({"company": risk_company, "period": risk_period})
                llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                instruction = f"""Based on the following retrieved content, identify distinct risk items.
Respond with ONLY a JSON array (no markdown fences), each item shaped as:
{{"category": "Market/Regulatory/Operational/Financial/Legal/Other", "severity": "High/Medium/Low", "description": "1-2 sentence description"}}

Content:
{context}"""
                raw = llm.invoke(instruction).content.strip()
                raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
                try:
                    risks = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    risks = []

            if not risks:
                st.error("Couldn't extract structured risks — try broadening the company/period filter.")
            else:
                for r in sorted(risks, key=lambda x: {"High": 0, "Medium": 1, "Low": 2}.get(x.get("severity"), 3)):
                    icon = SEVERITY_COLORS.get(r.get("severity"), "⚪")
                    with st.container(border=True):
                        st.markdown(f"{icon} **{r.get('category', 'Other')}** — {r.get('severity', 'Unknown')} severity")
                        st.caption(r.get("description", ""))

# ---- Tab 3: Trend Summary ---------------------------------------------------
with tab_trend:
    st.subheader("📈 Trend Summary")
    col1, col2 = st.columns(2)
    with col1:
        trend_company = st.text_input("Company", key="trend_company", placeholder="e.g. Acme Corp")
    with col2:
        trend_topic = st.text_input("Metric or topic", key="trend_topic", placeholder="e.g. revenue growth, operating margin")

    if st.button("Summarize Trend", type="primary"):
        if not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif st.session_state.vectorstore is None:
            st.warning("⚠️ Please ingest at least one filing in the sidebar first.")
        elif not trend_company or not trend_topic:
            st.warning("⚠️ Please provide both a company and a topic/metric.")
        else:
            with st.spinner("Retrieving and summarizing trend across periods..."):
                tools = build_tools(st.session_state.vectorstore, st.session_state.ingested_filings)
                search_filings = tools[0]
                context = search_filings.invoke({"query": trend_topic, "company": trend_company})
                llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                instruction = f"""Based on the following retrieved content spanning multiple periods for
{trend_company}, write a period-by-period trend summary for "{trend_topic}". Structure your answer as:
- A short overview sentence
- Bullet points, one per period found, noting the key figures/statements and direction of change
- A closing sentence noting the overall trajectory (improving/declining/stable/mixed)

If the content doesn't clearly cover multiple periods, say so honestly.

Content:
{context}"""
                summary = llm.invoke(instruction).content.strip()
            st.markdown(summary)