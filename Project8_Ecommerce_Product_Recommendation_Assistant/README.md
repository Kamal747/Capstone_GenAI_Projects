# 🛍️ Project 8: E-commerce Product Recommendation + Q&A Assistant

## 🌐 Live Demo

🔗 https://capstonegenaiprojects-yvjk5rw4blpyhxc2hgdtxz.streamlit.app

An AI-powered shopping assistant that recommends products, answers
customer questions, compares products, and provides review-based insights
using RAG and semantic search — built to respond the way a real shopping
assistant chatbot would, with structured recommendations, comparison
tables, and Positive/Negative review summaries, not just free-text prose.

## The Real-World Problem

Online stores have thousands of products. Customers ask things like:
- *"Which laptop is best for programming?"*
- *"Compare iPhone vs Samsung."*
- *"Show budget gaming laptops under ₹70,000."*
- *"Is this product worth buying?"*

Instead of manually filtering and searching, this assistant understands
the query semantically and responds with structured, grounded answers.

## Key Features

✅ Product Search (semantic, with category/price/rating filters + sorting)
✅ Semantic Search (understands intent — "lightweight gaming laptops" — not just keywords)
✅ AI Shopping Assistant (conversational, remembers recent turns)
✅ Product Recommendations (numbered list + structured "Reason" bullets)
✅ Product Comparison (structured markdown table: price, rating, category, features, pros, cons)
✅ Review Summarization (Positive / Negative bullet format + overall sentiment)
✅ Conversational Q&A ("Is this good for X?" → Yes/No + Reason)
✅ Similar Product Suggestions (via semantic retrieval)
✅ Source Citation (every answer cites the specific product name(s) used)

## Example interactions

**Recommendation**
> "Recommend a laptop under $600 for Python programming."
→ Numbered list of matching products + a **Reason** section citing specs
from the catalog (RAM, storage, etc. — whatever's in your product
descriptions).

**Comparison**
> Select 2 products in the ⚖️ Compare Products tab.
→ A markdown table: Price | Rating | Category | Key Features | Pros | Cons,
plus a short recommendation on which suits which shopper.

**Review Insights**
> Select a product in ⭐ Review Insights.
→ **Overall Sentiment**, **Positive** bullets, **Negative** bullets, and a
one-line "Should you buy it?" verdict — grounded only in the ingested
reviews.

**Suitability Q&A**
> "Is this laptop good for AI development?"
→ **Yes** / **No**, followed by a **Reason** section citing the actual
specs shown in the catalog.

## Architecture

```
📦 Product catalog CSV  ──┐
                           ├──► Chroma Cloud: "products" collection
⭐ Reviews CSV         ──┘        + "reviews" collection
                                          │
        ┌─────────────────────┬──────────┼──────────────┬───────────────┐
        ▼                     ▼          ▼               ▼               
🔎 Product Search      💬 Shopping    ⚖️ Compare      ⭐ Review        
(semantic + filters     Assistant     Products        Insights          
 + sort)                (structured   (structured     (Positive/       
                         recs/Q&A,     comparison      Negative         
                         cited)        table)          bullets)         
```

## Tech stack

| Component        | Choice                                                       |
|-------------------|-----------------------------------------------------------------|
| LLM               | Llama 3.1 8B Instant via [Groq API](https://console.groq.com)   |
| Vector DB         | [Chroma Cloud](https://www.trychroma.com/) (hosted — not Pinecone) |
| Embeddings        | sentence-transformers/all-MiniLM-L6-v2                            |
| UI                | Streamlit                                                          |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get free API keys
- **Groq**: [console.groq.com/keys](https://console.groq.com/keys)
- **Chroma Cloud**: [trychroma.com](https://www.trychroma.com/) — create a
  database and note your API Key, Tenant ID, and Database name

### 3. Run the app
```bash
streamlit run project8.py
```

### 4. Ingest your catalog
- Paste your Groq key and Chroma Cloud credentials into the sidebar.
- Upload a **products CSV** (columns: `product_id, name, description,
  category, price, rating`, optional `review_count`) and click **Ingest
  Products**.
- Upload a **reviews CSV** (columns: `product_id, review_text, rating`)
  and click **Ingest Reviews**.

### 5. Use the four tabs
- **🔎 Product Search** — query + filters + sort, product card grid
- **💬 Shopping Assistant** — conversational recommendations/Q&A with
  structured, cited answers
- **⚖️ Compare Products** — pick 2-4 products for a structured comparison
- **⭐ Review Insights** — pick a product for a Positive/Negative review summary

## Environment variables

| Variable                 | Default                     | Purpose                                              |
|----------------------------|--------------------------------|--------------------------------------------------------------|
| `GROQ_API_KEY`            | *(unset)*                     | Pre-fills the Groq API key field                                |
| `GROQ_MODEL`              | `llama-3.1-8b-instant`       | Which Groq-hosted model powers recommendations/comparisons/insights |
| `CHROMA_API_KEY`          | *(unset)*                     | Pre-fills the Chroma Cloud API key field                        |
| `CHROMA_TENANT`           | *(unset)*                     | Pre-fills the Chroma Cloud tenant ID field                      |
| `CHROMA_DATABASE`         | *(unset)*                     | Pre-fills the Chroma Cloud database field                        |
| `CHROMA_PRODUCTS_COLLECTION` | `ecommerce-products`      | Chroma Cloud collection name for products                        |
| `CHROMA_REVIEWS_COLLECTION`  | `ecommerce-reviews`       | Chroma Cloud collection name for reviews                         |

## Notes

- **Structured output depends on the LLM following formatting
  instructions** — Llama 3.1 8B generally follows them well, but for
  stricter consistency you can try `llama-3.3-70b-versatile` via
  `GROQ_MODEL`, at the cost of a lower free-tier rate limit.
- Comparison and Q&A answers are grounded entirely in your `description`
  column — if your catalog doesn't mention a spec (e.g. "Display" for a
  laptop), the assistant won't invent one; write richer descriptions for
  richer comparisons.
- Re-ingesting adds to the existing Chroma Cloud collections; use the
  Chroma Cloud dashboard to delete/reset a collection to start fresh.
- Reviews and products must share the same `product_id` values to be
  correctly linked in Review Insights.
