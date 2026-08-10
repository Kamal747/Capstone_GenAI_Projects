"""
Project 10: News Intelligence & Misinformation Detector
--------------------------------------------------------------------------
Analyzes news articles for bias, credibility signals, and cross-source
consistency using RAG over a multi-source article corpus — built as an
analysis AID, not a truth-arbitration engine (see the responsible-AI note
below, which shapes every prompt in this file).

Responsible-AI design note (important, please read):
    Automated "misinformation detection" and "bias scoring" are easy to
    build irresponsibly — a model confidently labeling a claim "FALSE" or
    a source "biased" can itself become a source of misinformation if it's
    wrong, and political bias judgments are inherently contestable. This
    project is deliberately designed to:
      - Never declare a claim "true" or "false" — only whether it is
        SUPPORTED, CONTRADICTED, MIXED, or UNVERIFIED *by the specific
        ingested sources*, always citing which sources said what.
      - Present bias/framing observations as descriptive signals (loaded
        language examples, which facts were included/omitted) rather than
        a confident left/right label, and explicitly hedges that this is
        a heuristic aid for a human reader's own judgment, not a verdict.
      - Always ground output in retrieved article text, never general
        knowledge about the topic.

Key features:
    1. Multi-source ingestion — articles can be ingested from URLs
       (scraped) or pasted text, each tagged with source name and topic,
       building a corpus that spans multiple outlets on the same stories.
    2. Fact-checking via retrieval — a claim is checked against what the
       ingested sources actually say, returning a hedged, source-cited
       verdict rather than a bare true/false stamp.
    3. Sentiment and bias analysis — per-article tone, loaded-language
       examples, and descriptive framing observations, with an explicit
       methodology disclaimer.
    4. Multi-source comparison — for a topic, see how different ingested
       outlets framed/covered it side by side.

Tech stack:
    LLM         : Groq (Llama 3.1)
    Vector DB   : Chroma Cloud (hosted — not Pinecone)
    Embeddings  : sentence-transformers/all-MiniLM-L6-v2
    Framework   : LangChain (WebBaseLoader, text splitting, Chroma integration)
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run PROJECT10.py
    # Paste your Groq API key and Chroma Cloud credentials into the sidebar.
"""

import os

import chromadb
import streamlit as st
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="News Intelligence Assistant", page_icon="📰", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
NEWS_COLLECTION = os.environ.get("CHROMA_NEWS_COLLECTION", "news-articles")

DISCLAIMER = (
    "⚠️ **Analysis aid, not a verdict.** Fact-check results reflect only what the ingested sources "
    "say, not independent verification. Bias/framing observations are descriptive signals to support "
    "your own judgment, not an objective bias score. Always consult multiple sources and primary "
    "reporting for anything consequential."
)

FACT_CHECK_PROMPT = """You are a careful news fact-checking assistant. A claim has been submitted.
Below are excerpts retrieved from the ingested multi-source article corpus that are semantically
related to this claim.

Your task: determine whether the retrieved sources SUPPORT, CONTRADICT, present MIXED signals on,
or are simply UNVERIFIED regarding this specific claim. You are NOT ruling on objective truth —
only on what the given sources say.

Respond in this exact structure:
**Verdict:** Supported by sources / Contradicted by sources / Mixed signals across sources / Unverified (no relevant source content)

**Reasoning:** 2-4 sentences explaining the verdict, citing which source(s) said what.

**Sources referenced:** list each source name used, with a one-line note on its stance.

Rules:
- If the retrieved excerpts don't actually address the claim, say UNVERIFIED — don't stretch a
  loosely related excerpt into an answer.
- Never state the claim is objectively "true" or "false" — only what the sources support.
- Quote or closely paraphrase (don't fabricate) what each source actually said.

Claim to check:
{claim}

Retrieved source excerpts:
{context}
"""

BIAS_ANALYSIS_PROMPT = """Analyze this news article for tone and framing. This is a DESCRIPTIVE
analysis to help a reader think critically — not an objective bias score.

Respond in this exact structure:

**Overall Tone:** Positive / Negative / Neutral / Mixed (one sentence on why)

**Loaded Language Examples:** 2-4 specific words/phrases from the article that carry emotional or
persuasive weight beyond neutral description (quote them directly). Write "None notably identified"
if the language is largely neutral.

**Framing Observations:** 2-3 sentences on what the article emphasizes, what perspective(s) are
included or missing, and whether claims are attributed to named sources or presented as unattributed
fact.

**Note on methodology:** This analysis reflects patterns in word choice and framing only, generated
by an AI model reading the text below — it is not a comprehensive ideological classification and
should not be treated as a definitive bias label for the source or outlet.

Article ({source_name}):
{article_text}
"""

COMPARISON_PROMPT = """Compare how different news sources covered this topic, based ONLY on the
excerpts below. For each source, summarize what it emphasized in 1-2 sentences. Then add a brief
"**Notable differences**" section highlighting where sources diverge in framing, facts included, or
tone — without declaring which framing is "correct."

Topic: {topic}

Source excerpts:
{context}
"""


# --------------------------------------------------------------------------
# Chroma Cloud helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_chroma_client(api_key: str, tenant: str, database: str):
    return chromadb.CloudClient(api_key=api_key.strip(), tenant=tenant.strip(), database=database.strip())


def get_vectorstore():
    return Chroma(
        client=get_chroma_client(
            st.session_state.chroma_api_key, st.session_state.chroma_tenant, st.session_state.chroma_database
        ),
        collection_name=NEWS_COLLECTION,
        embedding_function=get_embeddings(),
    )


def missing_chroma_creds() -> bool:
    return not (st.session_state.chroma_api_key and st.session_state.chroma_tenant and st.session_state.chroma_database)


# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------
def ingest_from_urls(urls: list[str], source_name: str, topic: str, chunk_size: int, chunk_overlap: int) -> int:
    all_docs = []
    for url in urls:
        loaded = WebBaseLoader(url).load()
        for d in loaded:
            d.metadata.update({"source_name": source_name, "topic": topic, "url": url})
        all_docs.extend(loaded)

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(all_docs)
    get_vectorstore().add_documents(chunks)
    return len(chunks)


def ingest_pasted_text(text: str, source_name: str, topic: str, title: str, chunk_size: int, chunk_overlap: int) -> int:
    doc = Document(page_content=text, metadata={"source_name": source_name, "topic": topic, "url": "", "title": title})
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents([doc])
    get_vectorstore().add_documents(chunks)
    return len(chunks)


def format_context(docs) -> str:
    parts = []
    for d in docs:
        meta = d.metadata
        tag = f"[Source: {meta.get('source_name', 'Unknown')} | Topic: {meta.get('topic', 'General')}]"
        parts.append(f"{tag}\n{d.page_content[:700]}")
    return "\n\n---\n\n".join(parts) if parts else "(No relevant content retrieved.)"


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "chroma_api_key": os.environ.get("CHROMA_API_KEY", ""),
    "chroma_tenant": os.environ.get("CHROMA_TENANT", ""),
    "chroma_database": os.environ.get("CHROMA_DATABASE", ""),
    "ingested_articles": [],  # [{"source_name", "topic", "title_or_url"}]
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
    st.header("📰 Ingest Articles")
    ingest_mode = st.radio("Ingestion method", ["From URL(s)", "Paste text"], horizontal=True)
    source_name = st.text_input("Source/outlet name", placeholder="e.g. Daily Herald")
    topic = st.text_input("Topic/story tag", placeholder="e.g. 2026 election, climate summit")
    chunk_size = st.slider("Chunk size", 300, 2000, 800, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 100, step=50)

    if ingest_mode == "From URL(s)":
        urls_text = st.text_area("Article URLs (one per line)", height=100)
        if st.button("🔄 Ingest from URLs", use_container_width=True):
            if missing_chroma_creds():
                st.error("Please fill in all Chroma Cloud fields.")
            elif not source_name or not urls_text.strip():
                st.error("Please provide a source name and at least one URL.")
            else:
                urls = [u.strip() for u in urls_text.splitlines() if u.strip()]
                with st.spinner(f"Scraping and indexing {len(urls)} article(s)..."):
                    try:
                        count = ingest_from_urls(urls, source_name, topic or "General", chunk_size, chunk_overlap)
                        for u in urls:
                            st.session_state.ingested_articles.append({"source_name": source_name, "topic": topic or "General", "title_or_url": u})
                        st.success(f"Ingested {count} chunk(s) from {len(urls)} URL(s).")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")
    else:
        article_title = st.text_input("Article title/headline")
        article_text = st.text_area("Paste article text", height=150)
        if st.button("🔄 Ingest pasted article", use_container_width=True):
            if missing_chroma_creds():
                st.error("Please fill in all Chroma Cloud fields.")
            elif not source_name or not article_text.strip():
                st.error("Please provide a source name and article text.")
            else:
                with st.spinner("Indexing article..."):
                    try:
                        count = ingest_pasted_text(article_text, source_name, topic or "General", article_title, chunk_size, chunk_overlap)
                        st.session_state.ingested_articles.append({"source_name": source_name, "topic": topic or "General", "title_or_url": article_title or "(untitled)"})
                        st.success(f"Ingested {count} chunk(s).")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

    if st.session_state.ingested_articles:
        with st.expander(f"📚 Ingested articles ({len(st.session_state.ingested_articles)})"):
            for a in st.session_state.ingested_articles:
                st.markdown(f"- **{a['source_name']}** [{a['topic']}] — {a['title_or_url']}")


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("📰 News Intelligence & Misinformation Detector")
st.info(DISCLAIMER)

tab_factcheck, tab_bias, tab_compare = st.tabs(
    ["🔍 Fact-Check a Claim", "📊 Bias & Sentiment Analysis", "🗺️ Multi-Source Comparison"]
)

# ---- Tab 1: Fact-checking via retrieval -------------------------------------
with tab_factcheck:
    st.subheader("🔍 Fact-Check a Claim")
    st.caption("Checks a claim against what your ingested sources actually say — not an independent truth arbiter.")
    claim = st.text_area("Enter a claim or statement to check", height=100, placeholder="e.g. 'The new policy will cut emissions by 40% by 2030.'")

    if st.button("Check Claim", type="primary"):
        if not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif missing_chroma_creds():
            st.warning("⚠️ Please fill in all Chroma Cloud fields in the sidebar.")
        elif not claim.strip():
            st.warning("⚠️ Please enter a claim to check.")
        else:
            with st.spinner("Retrieving related coverage and checking..."):
                try:
                    docs = get_vectorstore().similarity_search(claim, k=6)
                    context = format_context(docs)
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                    result = llm.invoke(FACT_CHECK_PROMPT.format(claim=claim, context=context)).content.strip()
                    st.markdown(result)
                    with st.expander("📄 Retrieved excerpts used"):
                        st.markdown(context)
                except Exception as e:
                    st.error(f"Fact-check failed: {e}")

# ---- Tab 2: Bias and sentiment analysis -------------------------------------
with tab_bias:
    st.subheader("📊 Bias & Sentiment Analysis")
    st.caption("Descriptive tone/framing analysis of a single ingested article or pasted text — not an objective bias score.")

    analysis_mode = st.radio("Analyze", ["An ingested article (by topic search)", "Paste new text to analyze"], horizontal=True)

    if analysis_mode == "An ingested article (by topic search)":
        search_hint = st.text_input("Search for the article (by headline/topic keywords)")
        if search_hint and st.button("Find & Analyze", type="primary"):
            if not st.session_state.groq_api_key:
                st.warning("⚠️ Please provide a Groq API key in the sidebar.")
            elif missing_chroma_creds():
                st.warning("⚠️ Please fill in all Chroma Cloud fields in the sidebar.")
            else:
                with st.spinner("Retrieving article and analyzing..."):
                    try:
                        docs = get_vectorstore().similarity_search(search_hint, k=1)
                        if not docs:
                            st.info("No matching article found.")
                        else:
                            doc = docs[0]
                            llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                            analysis = llm.invoke(
                                BIAS_ANALYSIS_PROMPT.format(source_name=doc.metadata.get("source_name", "Unknown"), article_text=doc.page_content[:3000])
                            ).content.strip()
                            st.caption(f"Analyzing content from: {doc.metadata.get('source_name', 'Unknown')}")
                            st.markdown(analysis)
                    except Exception as e:
                        st.error(f"Analysis failed: {e}")
    else:
        pasted = st.text_area("Paste article text to analyze", height=200)
        source_label = st.text_input("Source name (optional)", value="Pasted text")
        if st.button("Analyze", type="primary"):
            if not st.session_state.groq_api_key:
                st.warning("⚠️ Please provide a Groq API key in the sidebar.")
            elif not pasted.strip():
                st.warning("⚠️ Please paste some article text.")
            else:
                with st.spinner("Analyzing..."):
                    try:
                        llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                        analysis = llm.invoke(BIAS_ANALYSIS_PROMPT.format(source_name=source_label, article_text=pasted[:3000])).content.strip()
                        st.markdown(analysis)
                    except Exception as e:
                        st.error(f"Analysis failed: {e}")

# ---- Tab 3: Multi-source comparison -----------------------------------------
with tab_compare:
    st.subheader("🗺️ Multi-Source Comparison")
    st.caption("See how different ingested sources covered the same topic, side by side.")
    compare_topic = st.text_input("Topic to compare across sources", placeholder="e.g. 2026 election, climate summit")

    if st.button("Compare Coverage", type="primary"):
        if not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif missing_chroma_creds():
            st.warning("⚠️ Please fill in all Chroma Cloud fields in the sidebar.")
        elif not compare_topic.strip():
            st.warning("⚠️ Please enter a topic.")
        else:
            with st.spinner("Retrieving multi-source coverage..."):
                try:
                    docs = get_vectorstore().similarity_search(compare_topic, k=10)
                    if not docs:
                        st.info("No relevant content found for this topic.")
                    else:
                        context = format_context(docs)
                        llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                        comparison = llm.invoke(COMPARISON_PROMPT.format(topic=compare_topic, context=context)).content.strip()
                        st.markdown(comparison)
                        sources_seen = sorted({d.metadata.get("source_name", "Unknown") for d in docs})
                        st.caption(f"Sources referenced: {', '.join(sources_seen)}")
                except Exception as e:
                    st.error(f"Comparison failed: {e}")