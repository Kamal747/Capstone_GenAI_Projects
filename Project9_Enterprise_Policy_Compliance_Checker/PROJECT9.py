"""
Project 9: Enterprise Policy Compliance Checker
--------------------------------------------------------------------------
Checks a submitted document (contract, procedure, SOP, vendor agreement,
etc.) section-by-section against a company's ingested policies and
regulations, producing a weighted compliance score, a highlighted list of
violations with severity, and a downloadable audit report — the kind of
tool a compliance/legal ops team would actually use, not just a chatbot.

Why FAISS (local): company policies and the documents being checked
against them are typically confidential internal material. As with the
healthcare, resume-screening, and codebase-assistant projects in this
series, embeddings stay local rather than going to a third-party cloud
vector database.

Key features:
    1. Policy ingestion — policies are ingested with a CATEGORY tag (e.g.
       Data Privacy, Security, Financial, HR, Legal) so violations can be
       traced back to a specific policy domain, not just "some policy."
    2. Section-by-section compliance checking via an explicit LangChain
       LCEL chain (prompt | LLM | parser) — the document under review is
       split into sections, each is checked against its most relevant
       retrieved policy clauses, and the chain returns a structured
       verdict (status, severity, matched policy, explanation, suggested
       fix) rather than a single freeform paragraph for the whole document.
    3. Weighted compliance scoring — Compliant/Partial/Violation verdicts
       are weighted by severity into an overall 0-100 compliance score,
       not just a simple pass/fail count.
    4. Highlighted violations — a dedicated view lists every violation and
       partial-compliance finding, sorted by severity, with the offending
       text, the policy clause it conflicts with, and a suggested fix.
    5. Downloadable audit report — the full section-by-section findings
       can be exported as a Markdown report.

Tech stack:
    LLM         : Groq (Llama 3.1)
    Chains      : LangChain LCEL (prompt | llm | parser)
    RAG         : LangChain + FAISS (local, persisted) + sentence-
                  transformers embeddings
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run PROJECT9.py
    # Paste your Groq API key into the sidebar.
"""

import json
import os
import re
import tempfile
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Policy Compliance Checker", page_icon="📏", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
FAISS_INDEX_DIR = Path("policy_faiss_index")

POLICY_CATEGORIES = ["Data Privacy", "Security", "Financial", "HR", "Legal", "Operational", "Other"]
SEVERITY_WEIGHT = {"Compliant": 1.0, "Partial": 0.5, "Violation": 0.0}
SEVERITY_ICON = {"Critical": "🔴", "Major": "🟠", "Minor": "🟡", "None": "⚪"}

# --------------------------------------------------------------------------
# LangChain LCEL chain for section-level compliance checking
# --------------------------------------------------------------------------
COMPLIANCE_PROMPT = ChatPromptTemplate.from_template(
    """You are an enterprise compliance auditor. Check the DOCUMENT SECTION below against the
RELEVANT POLICY CLAUSES retrieved for it. Respond with ONLY JSON (no markdown fences), shaped
exactly as:

{{"status": "Compliant" | "Partial" | "Violation",
"severity": "None" | "Minor" | "Major" | "Critical",
"matched_policy": "short reference to which policy/clause applies, or 'None found' if no relevant
policy was retrieved",
"explanation": "1-3 sentences on why this status was given, grounded in the policy text",
"suggested_fix": "a concrete, actionable suggestion to bring this section into compliance, or
'N/A' if already compliant"}}

Rules:
- If no relevant policy clauses were retrieved at all, use status "Compliant" with matched_policy
  "None found" — absence of an applicable policy is not itself a violation.
- severity should be "None" only when status is "Compliant".
- Be specific: reference what the policy actually requires, don't give generic compliance advice.

Relevant policy clauses (retrieved for this section):
{policy_context}

Document section under review:
{section_text}
"""
)


def build_compliance_chain(llm: ChatGroq):
    return COMPLIANCE_PROMPT | llm | StrOutputParser()


def _extract_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}


# --------------------------------------------------------------------------
# Ingestion helpers
# --------------------------------------------------------------------------
def load_file_text(uploaded_file) -> str:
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
    return FAISS.load_local(str(FAISS_INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True)


def format_policy_context(docs) -> str:
    if not docs:
        return "(No relevant policy clauses were found for this section.)"
    parts = []
    for d in docs:
        meta = d.metadata
        tag = f"[{meta.get('category', 'Other')} | {meta.get('source', 'policy')}]"
        parts.append(f"{tag}\n{d.page_content[:600]}")
    return "\n\n---\n\n".join(parts)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "vectorstore": None,
    "ingested_policies": [],  # [{"filename", "category"}]
    "audit_results": None,  # list of {"section_text", "status", "severity", "matched_policy", "explanation", "suggested_fix"}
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
    st.header("📚 Ingest Company Policies")
    policy_category = st.selectbox("Policy category", POLICY_CATEGORIES)
    policy_files = st.file_uploader("Policy documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    chunk_size = st.slider("Policy chunk size", 300, 1500, 700, step=100)

    if st.button("🔄 Ingest Policies", use_container_width=True):
        if not policy_files:
            st.error("Please upload at least one policy document.")
        else:
            with st.spinner("Ingesting policies..."):
                try:
                    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=100)
                    all_docs = []
                    for f in policy_files:
                        text = load_file_text(f)
                        chunks = splitter.split_text(text)
                        for chunk in chunks:
                            all_docs.append(
                                Document(page_content=chunk, metadata={"source": f.name, "category": policy_category})
                            )
                        st.session_state.ingested_policies.append({"filename": f.name, "category": policy_category})

                    vs = load_or_create_faiss(all_docs)
                    st.session_state.vectorstore = vs
                    st.success(f"Ingested {len(all_docs)} policy chunk(s) from {len(policy_files)} document(s).")
                except Exception as e:
                    st.error(f"Policy ingestion failed: {e}")

    if st.session_state.ingested_policies:
        with st.expander(f"📋 Ingested policies ({len(st.session_state.ingested_policies)})"):
            for p in st.session_state.ingested_policies:
                st.markdown(f"- `{p['filename']}` — {p['category']}")

    st.divider()
    if st.button("🗑️ Clear audit results", use_container_width=True):
        st.session_state.audit_results = None
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("📏 Enterprise Policy Compliance Checker")
st.caption("Check a document section-by-section against your ingested company policies — with a weighted compliance score and highlighted violations.")

tab_check, tab_dashboard, tab_violations = st.tabs(
    ["📝 Check a Document", "📊 Compliance Dashboard", "🚩 Violations"]
)

# ---- Tab 1: Run the compliance check ----------------------------------------
with tab_check:
    st.subheader("📝 Document to Check")
    input_mode = st.radio("Input method", ["Paste text", "Upload file"], horizontal=True)

    doc_text = ""
    if input_mode == "Paste text":
        doc_text = st.text_area("Paste the document text", height=250, placeholder="Paste a contract, SOP, vendor agreement, or policy draft here...")
    else:
        check_file = st.file_uploader("Upload document to check", type=["pdf", "docx", "txt"], key="check_file")
        if check_file:
            doc_text = load_file_text(check_file)
            st.text_area("Preview", value=doc_text[:2000] + ("..." if len(doc_text) > 2000 else ""), height=200, disabled=True)

    section_size = st.slider("Section size (characters)", 300, 1500, 600, step=100, help="The document is split into sections of roughly this size for individual compliance checks.")

    if st.button("🔍 Run Compliance Check", type="primary"):
        if not st.session_state.groq_api_key:
            st.warning("⚠️ Please provide a Groq API key in the sidebar.")
        elif st.session_state.vectorstore is None:
            st.warning("⚠️ Please ingest company policies in the sidebar first.")
        elif not doc_text.strip():
            st.warning("⚠️ Please paste or upload a document to check.")
        else:
            with st.spinner("Checking document sections against policies..."):
                try:
                    splitter = RecursiveCharacterTextSplitter(chunk_size=section_size, chunk_overlap=0)
                    sections = splitter.split_text(doc_text)

                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.1)
                    chain = build_compliance_chain(llm)

                    results = []
                    progress = st.progress(0.0)
                    for i, section in enumerate(sections):
                        policy_docs = st.session_state.vectorstore.similarity_search(section, k=3)
                        policy_context = format_policy_context(policy_docs)

                        raw = chain.invoke({"policy_context": policy_context, "section_text": section})
                        verdict = _extract_json(raw)

                        results.append(
                            {
                                "section_index": i + 1,
                                "section_text": section,
                                "status": verdict.get("status", "Compliant"),
                                "severity": verdict.get("severity", "None"),
                                "matched_policy": verdict.get("matched_policy", "None found"),
                                "explanation": verdict.get("explanation", ""),
                                "suggested_fix": verdict.get("suggested_fix", "N/A"),
                            }
                        )
                        progress.progress((i + 1) / len(sections))

                    st.session_state.audit_results = results
                    st.success(f"Checked {len(sections)} section(s).")
                except Exception as e:
                    st.error(f"Compliance check failed: {e}")

# ---- Tab 2: Compliance Dashboard --------------------------------------------
with tab_dashboard:
    st.subheader("📊 Compliance Dashboard")
    results = st.session_state.audit_results
    if not results:
        st.caption("Run a compliance check in the first tab to see results here.")
    else:
        weighted_score = sum(SEVERITY_WEIGHT.get(r["status"], 0.5) for r in results) / len(results) * 100

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Overall Compliance Score", f"{weighted_score:.0f}/100")
        col2.metric("Compliant Sections", sum(1 for r in results if r["status"] == "Compliant"))
        col3.metric("Partial Sections", sum(1 for r in results if r["status"] == "Partial"))
        col4.metric("Violations", sum(1 for r in results if r["status"] == "Violation"))

        status_counts = {"Compliant": 0, "Partial": 0, "Violation": 0}
        for r in results:
            status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        st.bar_chart(status_counts)

        st.divider()
        st.subheader("📄 Full Section-by-Section Report")
        report_lines = [f"# Compliance Audit Report\n\n**Overall Score:** {weighted_score:.0f}/100\n"]
        for r in results:
            icon = {"Compliant": "✅", "Partial": "⚠️", "Violation": "❌"}.get(r["status"], "❔")
            with st.expander(f"{icon} Section {r['section_index']} — {r['status']} ({r['severity']})"):
                st.markdown(f"**Matched Policy:** {r['matched_policy']}")
                st.markdown(f"**Explanation:** {r['explanation']}")
                st.markdown(f"**Suggested Fix:** {r['suggested_fix']}")
                st.caption(r["section_text"][:300] + ("..." if len(r["section_text"]) > 300 else ""))
            report_lines.append(
                f"\n## Section {r['section_index']} — {r['status']} ({r['severity']})\n"
                f"**Matched Policy:** {r['matched_policy']}\n\n"
                f"**Explanation:** {r['explanation']}\n\n"
                f"**Suggested Fix:** {r['suggested_fix']}\n\n"
                f"**Excerpt:** {r['section_text'][:300]}\n"
            )

        st.download_button(
            "⬇️ Download full audit report (Markdown)",
            data="\n".join(report_lines).encode("utf-8"),
            file_name="compliance_audit_report.md",
            mime="text/markdown",
        )

# ---- Tab 3: Highlighted Violations ------------------------------------------
with tab_violations:
    st.subheader("🚩 Highlighted Violations")
    results = st.session_state.audit_results
    if not results:
        st.caption("Run a compliance check in the first tab to see violations here.")
    else:
        violations = [r for r in results if r["status"] in ("Violation", "Partial")]
        severity_order = {"Critical": 0, "Major": 1, "Minor": 2, "None": 3}
        violations.sort(key=lambda r: severity_order.get(r["severity"], 3))

        if not violations:
            st.success("✅ No violations or partial-compliance findings — the document is fully compliant with the ingested policies.")
        else:
            for v in violations:
                icon = SEVERITY_ICON.get(v["severity"], "⚪")
                with st.container(border=True):
                    st.markdown(f"{icon} **{v['severity']} — Section {v['section_index']} ({v['status']})**")
                    st.markdown(f"**Policy matched:** {v['matched_policy']}")
                    st.markdown(f"**Issue:** {v['explanation']}")
                    st.markdown(f"**Suggested fix:** {v['suggested_fix']}")
                    with st.expander("View flagged text"):
                        st.markdown(v["section_text"])