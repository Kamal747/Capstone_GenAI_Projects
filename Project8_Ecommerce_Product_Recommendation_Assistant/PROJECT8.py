"""
Project 8: E-commerce Product Recommendation + Q&A Assistant
--------------------------------------------------------------------------
Provides intelligent, semantic product recommendations and answers product
questions using RAG over a product catalog and customer reviews.

Vector DB choice: Chroma Cloud (hosted, NOT Pinecone) — a real, managed
vector database with production-grade scaling, distinct from the local
FAISS/local-Chroma choices used in earlier projects in this series.

Key features:
    1. Semantic product search — a dedicated search tab with a natural-
       language query PLUS structured filters (category, price range,
       minimum rating) combined via Chroma's metadata filtering, with
       sortable results (relevance / price / rating), returning ranked
       product cards rather than a flat text list.
    2. Conversational shopping assistant — a chat interface that
       recommends products conversationally with STRUCTURED output
       (numbered recommendations + a "Reason" bullet list, or a clear
       Yes/No + Reason for suitability questions), remembers recent turns
       so follow-ups like "show me something cheaper" or "any with better
       reviews?" work naturally, always grounds recommendations in the
       actual ingested catalog (never invents products), cites the
       specific product names behind every answer, and surfaces the
       products it used as structured recommendation cards alongside its
       reply — not just prose.
    3. Product comparison — select 2-4 products and get a structured
       markdown comparison table (price, rating, category, key features,
       pros, cons) plus a short recommendation on which suits which kind
       of shopper.
    4. Review-based insights — a dedicated tab that retrieves all reviews
       for a selected product and has the LLM synthesize a Positive/
       Negative bullet-point summary and an overall sentiment read, so a
       shopper doesn't have to read every review individually.

Tech stack:
    LLM         : Groq (Llama 3.1)
    Vector DB   : Chroma Cloud (hosted — not Pinecone)
    Embeddings  : sentence-transformers/all-MiniLM-L6-v2
    UI          : Streamlit

Run:
    pip install -r requirements.txt
    streamlit run project8.py
    # Paste your Groq API key and Chroma Cloud credentials into the sidebar.
"""

import os

import chromadb
import pandas as pd
import streamlit as st
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Shopping Assistant", page_icon="🛍️", layout="wide")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
PRODUCTS_COLLECTION = os.environ.get("CHROMA_PRODUCTS_COLLECTION", "ecommerce-products")
REVIEWS_COLLECTION = os.environ.get("CHROMA_REVIEWS_COLLECTION", "ecommerce-reviews")

ASSISTANT_SYSTEM_PROMPT = """You are an AI shopping assistant. Answer using ONLY the product
information provided in the context below — never invent products, prices, specs, or features
that aren't shown to you. If nothing in the catalog matches what the shopper wants, say so
honestly and suggest what to search for instead.

Format your answer based on what kind of question this is:

- RECOMMENDATION requests (e.g. "recommend a X under $Y", "show me lightweight Z"):
  Respond with a numbered list of product names, followed by a "**Reason**" section with bullet
  points explaining the pick (key specs/features drawn from the product context — price, rating,
  category, and notable features mentioned in the description).

- SUITABILITY / YES-NO questions (e.g. "is this good for X?", "would this work for Y?"):
  Start with a clear **Yes** or **No** (or "Partially" if genuinely mixed), then a "**Reason**"
  section with bullet points citing the specific product features that support your answer.

- GENERAL questions: answer directly and concisely, still grounded only in the given context.

Always cite the product name(s) you're referencing (e.g. "(SoundWave Pro Wireless Headphones)")
so the shopper knows exactly which catalog entries backed the answer — this is a source citation,
not optional flavor text.

If the shopper asks a follow-up (e.g. "cheaper options", "anything with better reviews"), use the
conversation history to understand what they're comparing against.

Product context:
{context}

Recent conversation:
{history}
"""

COMPARE_PROMPT = """Compare these products for a shopper. Using ONLY the product information given
below, produce a structured comparison formatted as a markdown table with these rows (skip a row
only if truly no information exists for it across all products):

| Aspect | {product_names_row} |
|---|---|
| Price | ... |
| Rating | ... |
| Category | ... |
| Key Features | ... |
| Pros | ... |
| Cons | ... |

After the table, add a short "**Recommendation**" section (2-3 sentences) on which product suits
which kind of shopper, grounded only in what's shown below — do not invent specs not present in
the descriptions.

Products to compare:
{products_text}"""

REVIEW_INSIGHT_PROMPT = """Summarize these customer reviews for "{product_name}". Base this ONLY
on the reviews below — don't invent points reviewers didn't make. Format your answer exactly as:

**Overall Sentiment:** Positive / Mixed / Negative (one sentence justification)

**Positive**
• (specific point mentioned by reviewers)
• ...

**Negative**
• (specific point/complaint mentioned by reviewers)
• ...

**Should you buy it?** One sentence of practical advice for a shopper deciding.

Reviews:
{reviews_text}"""


# --------------------------------------------------------------------------
# Chroma helpers (local, persistent — no external account needed)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_chroma_client(api_key: str, tenant: str, database: str):
    return chromadb.CloudClient(api_key=api_key.strip(), tenant=tenant.strip(), database=database.strip())


def get_vectorstore(collection_name: str):
    return Chroma(
        client=get_chroma_client(
            st.session_state.chroma_api_key, st.session_state.chroma_tenant, st.session_state.chroma_database
        ),
        collection_name=collection_name,
        embedding_function=get_embeddings(),
    )


# --------------------------------------------------------------------------
# Catalog / review ingestion
# --------------------------------------------------------------------------
REQUIRED_PRODUCT_COLS = {"product_id", "name", "description", "category", "price", "rating"}
REQUIRED_REVIEW_COLS = {"product_id", "review_text", "rating"}


def ingest_products(df: pd.DataFrame):
    missing = REQUIRED_PRODUCT_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Product CSV is missing required columns: {', '.join(missing)}")

    docs = []
    for _, row in df.iterrows():
        content = f"{row['name']}. {row['description']}"
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "product_id": str(row["product_id"]),
                    "name": str(row["name"]),
                    "category": str(row["category"]),
                    "price": float(row["price"]),
                    "rating": float(row["rating"]),
                    "review_count": int(row.get("review_count", 0)) if pd.notna(row.get("review_count", None)) else 0,
                },
            )
        )
    vs = get_vectorstore(PRODUCTS_COLLECTION)
    vs.add_documents(docs)
    return len(docs)


def ingest_reviews(df: pd.DataFrame, product_lookup: dict):
    missing = REQUIRED_REVIEW_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Review CSV is missing required columns: {', '.join(missing)}")

    docs = []
    for _, row in df.iterrows():
        pid = str(row["product_id"])
        docs.append(
            Document(
                page_content=str(row["review_text"]),
                metadata={
                    "product_id": pid,
                    "product_name": product_lookup.get(pid, "Unknown product"),
                    "rating": float(row["rating"]),
                },
            )
        )
    vs = get_vectorstore(REVIEWS_COLLECTION)
    vs.add_documents(docs)
    return len(docs)


def build_price_rating_filter(category: str, price_range: tuple, min_rating: float) -> dict | None:
    conditions = []
    if category and category != "All":
        conditions.append({"category": category})
    conditions.append({"price": {"$gte": price_range[0]}})
    conditions.append({"price": {"$lte": price_range[1]}})
    if min_rating > 0:
        conditions.append({"rating": {"$gte": min_rating}})
    return {"$and": conditions} if len(conditions) > 1 else (conditions[0] if conditions else None)


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
defaults = {
    "groq_api_key": os.environ.get("GROQ_API_KEY", ""),
    "chroma_api_key": os.environ.get("CHROMA_API_KEY", ""),
    "chroma_tenant": os.environ.get("CHROMA_TENANT", ""),
    "chroma_database": os.environ.get("CHROMA_DATABASE", ""),
    "products_df": None,
    "product_lookup": {},  # product_id -> name
    "chat_history": [],
    "last_recommendations": [],  # products used to ground the most recent assistant reply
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
    st.caption(f"Collections: `{PRODUCTS_COLLECTION}`, `{REVIEWS_COLLECTION}`")

    st.divider()
    st.header("📦 Product Catalog")
    st.caption("CSV columns required: product_id, name, description, category, price, rating (review_count optional)")
    product_csv = st.file_uploader("Upload products CSV", type=["csv"], key="product_csv")

    def _missing_chroma_creds() -> bool:
        return not (st.session_state.chroma_api_key and st.session_state.chroma_tenant and st.session_state.chroma_database)

    if st.button("📥 Ingest Products", use_container_width=True):
        if _missing_chroma_creds():
            st.error("Please fill in all Chroma Cloud fields.")
        elif not product_csv:
            st.error("Please upload a products CSV.")
        else:
            try:
                df = pd.read_csv(product_csv)
                count = ingest_products(df)
                st.session_state.products_df = pd.concat([st.session_state.products_df, df]) if st.session_state.products_df is not None else df
                st.session_state.product_lookup.update({str(r["product_id"]): str(r["name"]) for _, r in df.iterrows()})
                st.success(f"Ingested {count} product(s) into Chroma Cloud.")
            except Exception as e:
                st.error(f"Product ingestion failed: {e}")

    st.divider()
    st.header("⭐ Product Reviews")
    st.caption("CSV columns required: product_id, review_text, rating")
    review_csv = st.file_uploader("Upload reviews CSV", type=["csv"], key="review_csv")

    if st.button("📥 Ingest Reviews", use_container_width=True):
        if _missing_chroma_creds():
            st.error("Please fill in all Chroma Cloud fields.")
        elif not review_csv:
            st.error("Please upload a reviews CSV.")
        elif not st.session_state.product_lookup:
            st.error("Please ingest products first, so reviews can be linked to product names.")
        else:
            try:
                df = pd.read_csv(review_csv)
                count = ingest_reviews(df, st.session_state.product_lookup)
                st.success(f"Ingested {count} review(s) into Chroma Cloud.")
            except Exception as e:
                st.error(f"Review ingestion failed: {e}")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🛍️ Shopping Assistant")
st.caption("Semantic product search, conversational recommendations, and review-based insights.")

tab_search, tab_chat, tab_compare, tab_reviews = st.tabs(
    ["🔎 Product Search", "💬 Shopping Assistant", "⚖️ Compare Products", "⭐ Review Insights"]
)

# ---- Tab 1: Semantic product search with filters ---------------------------
with tab_search:
    st.subheader("🔎 Search Products")
    query = st.text_input("What are you looking for?", placeholder="e.g. wireless headphones with noise cancellation")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        categories = ["All"]
        if st.session_state.products_df is not None:
            categories += sorted(st.session_state.products_df["category"].unique().tolist())
        category_filter = st.selectbox("Category", categories)
    with col2:
        max_price_default = 500.0
        if st.session_state.products_df is not None and not st.session_state.products_df.empty:
            max_price_default = float(st.session_state.products_df["price"].max())
        price_range = st.slider("Price range", 0.0, max(max_price_default, 10.0), (0.0, max_price_default))
    with col3:
        min_rating = st.slider("Minimum rating", 0.0, 5.0, 0.0, step=0.5)
    with col4:
        sort_by = st.selectbox("Sort by", ["Relevance", "Price: Low to High", "Price: High to Low", "Rating: High to Low"])

    if st.button("Search", type="primary"):
        if not query:
            st.warning("⚠️ Please enter a search term.")
        elif st.session_state.products_df is None:
            st.warning("⚠️ Please ingest a product catalog in the sidebar first.")
        else:
            vs = get_vectorstore(PRODUCTS_COLLECTION)
            where = build_price_rating_filter(category_filter, price_range, min_rating)
            results = vs.similarity_search(query, k=9, filter=where)

            if sort_by == "Price: Low to High":
                results.sort(key=lambda d: d.metadata["price"])
            elif sort_by == "Price: High to Low":
                results.sort(key=lambda d: d.metadata["price"], reverse=True)
            elif sort_by == "Rating: High to Low":
                results.sort(key=lambda d: d.metadata["rating"], reverse=True)
            # "Relevance" keeps Chroma's own similarity ranking as-is

            if not results:
                st.info("No products matched your search and filters.")
            else:
                cols = st.columns(3)
                for i, doc in enumerate(results):
                    meta = doc.metadata
                    with cols[i % 3]:
                        with st.container(border=True):
                            st.markdown(f"**{meta['name']}**")
                            st.markdown(f"💰 ${meta['price']:.2f}  ·  ⭐ {meta['rating']:.1f}")
                            st.caption(meta.get("category", ""))
                            st.markdown(doc.page_content[:150] + ("..." if len(doc.page_content) > 150 else ""))

# ---- Tab 2: Conversational shopping assistant -------------------------------
with tab_chat:
    for entry in st.session_state.chat_history:
        role, text = entry[0], entry[1]
        recs = entry[2] if len(entry) > 2 else []
        with st.chat_message(role):
            st.markdown(text)
            if recs:
                rec_cols = st.columns(min(len(recs), 3))
                for i, meta in enumerate(recs):
                    with rec_cols[i % 3]:
                        with st.container(border=True):
                            st.markdown(f"**{meta['name']}**")
                            st.caption(f"💰 ${meta['price']:.2f}  ·  ⭐ {meta['rating']:.1f}  ·  {meta.get('category', '')}")

    user_msg = st.chat_input("Ask for recommendations, e.g. 'I need a birthday gift under $50'")

    if user_msg:
        st.session_state.chat_history.append(("user", user_msg))
        recs_for_reply = []
        if not st.session_state.groq_api_key:
            reply = "⚠️ Please provide a Groq API key in the sidebar."
        elif st.session_state.products_df is None:
            reply = "⚠️ Please ingest a product catalog in the sidebar first."
        else:
            with st.spinner("Finding recommendations..."):
                try:
                    vs = get_vectorstore(PRODUCTS_COLLECTION)
                    docs = vs.similarity_search(user_msg, k=5)
                    context = "\n\n".join(
                        f"{d.metadata['name']} — ${d.metadata['price']:.2f}, {d.metadata['rating']:.1f}★, "
                        f"{d.metadata['category']}\n{d.page_content}"
                        for d in docs
                    )
                    history_text = "\n".join(f"{r}: {t}" for r, t, *_ in st.session_state.chat_history[-6:])
                    llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.4)
                    prompt = ASSISTANT_SYSTEM_PROMPT.format(context=context, history=history_text) + f"\n\nShopper: {user_msg}"
                    reply = llm.invoke(prompt).content.strip()
                    # Surface the top 3 retrieved products as structured cards under the reply,
                    # so the shopper sees exactly what grounded the recommendation, not just prose.
                    recs_for_reply = [d.metadata for d in docs[:3]]
                except Exception as e:
                    reply = f"⚠️ Something went wrong: {e}"
        st.session_state.chat_history.append(("assistant", reply, recs_for_reply))
        st.rerun()

# ---- Tab 3: Compare Products ------------------------------------------------
with tab_compare:
    st.subheader("⚖️ Compare Products")
    if st.session_state.products_df is None:
        st.caption("Ingest a product catalog in the sidebar to use this tab.")
    else:
        product_options = list(
            zip(st.session_state.products_df["product_id"].astype(str), st.session_state.products_df["name"])
        )
        selected_products = st.multiselect(
            "Select 2-4 products to compare",
            product_options,
            format_func=lambda x: x[1],
            max_selections=4,
        )

        if st.button("Compare", type="primary"):
            if not st.session_state.groq_api_key:
                st.warning("⚠️ Please provide a Groq API key in the sidebar.")
            elif len(selected_products) < 2:
                st.warning("⚠️ Please select at least 2 products to compare.")
            else:
                with st.spinner("Comparing products..."):
                    try:
                        rows = st.session_state.products_df[
                            st.session_state.products_df["product_id"].astype(str).isin([p[0] for p in selected_products])
                        ]
                        products_text = "\n\n".join(
                            f"Name: {r['name']}\nPrice: ${r['price']:.2f}\nRating: {r['rating']}★\n"
                            f"Category: {r['category']}\nDescription: {r['description']}"
                            for _, r in rows.iterrows()
                        )
                        product_names_row = " | ".join(p[1] for p in selected_products)
                        llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                        comparison = llm.invoke(
                            COMPARE_PROMPT.format(product_names_row=product_names_row, products_text=products_text)
                        ).content.strip()
                        st.markdown(comparison)
                    except Exception as e:
                        st.error(f"Comparison failed: {e}")

# ---- Tab 4: Review-based insights -------------------------------------------
with tab_reviews:
    st.subheader("⭐ Review Insights")
    if not st.session_state.product_lookup:
        st.caption("Ingest products (and reviews) in the sidebar to use this tab.")
    else:
        product_options = list(st.session_state.product_lookup.items())  # (id, name)
        selected = st.selectbox("Select a product", product_options, format_func=lambda x: x[1])

        if st.button("Generate Insights", type="primary"):
            if not st.session_state.groq_api_key:
                st.warning("⚠️ Please provide a Groq API key in the sidebar.")
            else:
                with st.spinner("Analyzing reviews..."):
                    try:
                        vs = get_vectorstore(REVIEWS_COLLECTION)
                        reviews = vs.similarity_search("", k=50, filter={"product_id": selected[0]})
                        if not reviews:
                            st.info("No reviews found for this product.")
                        else:
                            reviews_text = "\n\n".join(f"({r.metadata['rating']}★) {r.page_content}" for r in reviews)
                            llm = ChatGroq(model=GROQ_MODEL, groq_api_key=st.session_state.groq_api_key, temperature=0.2)
                            insights = llm.invoke(
                                REVIEW_INSIGHT_PROMPT.format(product_name=selected[1], reviews_text=reviews_text[:6000])
                            ).content.strip()
                            st.markdown(insights)
                            st.caption(f"Based on {len(reviews)} review(s).")
                    except Exception as e:
                        st.error(f"Analysis failed: {e}")