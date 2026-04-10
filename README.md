# Document Q&A

A RAG-based document question-answering system. Upload 1–3 PDFs and ask natural language questions — answers are grounded in the documents and include source citations.

## Quick Start

```bash
# 1. Clone the repo
git clone [<repo-url>](https://github.com/Ashishjagrawal/document-qa.git) && cd document-qa

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your OpenAI API key
cp .env.example .env
# edit .env and add your key

# 4. Run
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## How It Works

```
PDF Upload → Text Extraction → Chunking → Embedding → ChromaDB (in-memory)
                                                              ↓
User Question → Embed Question → Similarity Search → Top-5 Chunks
                                                              ↓
                                         gpt-4o-mini + Context → Streamed Answer + Citations
```

**Ingestion pipeline** (`core/document_processor.py`)
- PDFs are parsed page-by-page using `pypdf`.
- Each page's text is split into 500-character chunks with a 100-character overlap so context isn't lost at chunk boundaries.
- Every chunk carries `source` (filename) and `page` metadata.

**Vector store** (`core/vector_store.py`)
- Chunks are embedded with `text-embedding-3-small` via the OpenAI Embeddings API.
- Embeddings are stored in an in-memory ChromaDB collection (ephemeral — reset when you upload new documents).
- At query time the question is embedded and the top-5 most similar chunks are retrieved by cosine similarity.

**QA engine** (`core/qa_engine.py`)
- The retrieved chunks are assembled into a numbered context block and passed to `gpt-4o-mini` along with the full conversation history.
- The model is instructed to cite sources inline using `[Source: filename, Page n]` and to avoid hallucinating beyond the provided context.
- Responses are streamed token-by-token.

**UI** (`app.py`)
- Streamlit multi-turn chat interface.
- Each assistant response includes a collapsible "View sources" expander showing the exact text chunk and page number the answer drew from.

## Project Structure

```
.
├── app.py                        # Streamlit entry point
├── core/
│   ├── document_processor.py     # PDF parsing and chunking
│   ├── vector_store.py           # Embeddings + ChromaDB retrieval
│   └── qa_engine.py              # RAG pipeline + OpenAI chat
├── requirements.txt
├── .env.example
└── README.md
```

## Known Limitations

- **Scanned PDFs**: `pypdf` extracts selectable text only. Image-based or scanned PDFs will yield no content. An OCR step (e.g. `pytesseract`) would be required to support them.
- **Ephemeral store**: The vector index is rebuilt every time you upload documents. There is no persistence across sessions by design — this keeps the implementation simple and avoids stale-index issues.
- **Chunk boundaries**: Fixed-size character splitting can cut sentences mid-way. A sentence-aware or semantic splitter (e.g. `langchain`'s `RecursiveCharacterTextSplitter`) would improve retrieval accuracy on dense technical documents.
- **No re-ranking**: Retrieved chunks are ranked by embedding cosine similarity alone. A cross-encoder re-ranker (e.g. via `sentence-transformers`) would improve precision, especially for ambiguous queries.

## Improvements With More Time

- Add OCR support for scanned documents.
- Persistent vector store so documents survive page refreshes.
- Smarter chunking (semantic / sentence-boundary aware).
- Re-ranking retrieved chunks before passing to the LLM.
- Document-level metadata display (page count, upload time).
- Streaming token count / cost estimate in the sidebar.
- Docker Compose for zero-setup onboarding.
