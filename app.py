"""
app.py

Streamlit entry point for the Document Q&A application.

Run with:
    streamlit run app.py

The app lets users upload 1–3 PDFs, processes and indexes them into an
in-memory vector store, then provides a multi-turn chat interface with
streaming answers and collapsible source citations.
"""

import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from core.document_processor import process_pdfs
from core.qa_engine import QAEngine
from core.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

# Load OPENAI_API_KEY from a .env file if present (ignored in production
# environments where the variable is set directly).
load_dotenv()


# ---------------------------------------------------------------------------
# Page configuration  (must be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📄",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
# Using explicit initialisation guards ensures these keys exist before any
# widget reads them, regardless of Streamlit's re-run order.

if "chat_history" not in st.session_state:
    # List of {"role": "user"|"assistant", "content": "…"} dicts.
    st.session_state.chat_history: list[dict[str, str]] = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store: VectorStore | None = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files: list[str] = []

if "openai_client" not in st.session_state:
    st.session_state.openai_client: OpenAI | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_openai_client() -> OpenAI:
    """
    Return a cached OpenAI client from session state, creating it on first
    call.  Halts the app with a clear error if no API key is configured.
    """
    if st.session_state.openai_client is not None:
        return st.session_state.openai_client

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error(
            "**OPENAI_API_KEY is not set.**\n\n"
            "Copy `.env.example` to `.env`, add your key, then restart the app."
        )
        st.stop()

    client = OpenAI(api_key=api_key)
    st.session_state.openai_client = client
    return client


# ---------------------------------------------------------------------------
# Sidebar — document upload & processing
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDFs (1–3 files)",
        type="pdf",
        accept_multiple_files=True,
        help="Accepted: PDF files only. Maximum 3 documents.",
    )

    # Guard against exceeding the 3-file limit.
    if uploaded_files and len(uploaded_files) > 3:
        st.warning("Only the first 3 files will be used.")
        uploaded_files = uploaded_files[:3]

    # Label changes to make it clear the user can re-index with new files at any time.
    button_label = (
        "Re-index Documents"
        if st.session_state.processed_files
        else "Process Documents"
    )
    process_clicked = st.button(
        button_label,
        disabled=not uploaded_files,
        use_container_width=True,
        type="primary",
    )
    if st.session_state.processed_files:
        st.caption("Uploading new files and clicking above replaces the current index.")

    if process_clicked and uploaded_files:
        client = _get_openai_client()

        with st.spinner("Parsing and indexing… this may take a moment."):
            chunks = process_pdfs(uploaded_files)

            if not chunks:
                st.error(
                    "No text could be extracted from the uploaded files. "
                    "Make sure the PDFs contain selectable text (not scanned images)."
                )
            else:
                store = VectorStore(client)
                store.add_chunks(chunks)

                # Commit to session state and reset the conversation.
                st.session_state.vector_store = store
                st.session_state.processed_files = [f.name for f in uploaded_files]
                st.session_state.chat_history = []

                st.success(
                    f"Indexed **{len(chunks)} chunks** from "
                    f"**{len(uploaded_files)} file(s)**. Ready to answer questions."
                )

    # Show currently loaded documents below the upload widget.
    if st.session_state.processed_files:
        st.divider()
        st.markdown("**Loaded documents**")
        for name in st.session_state.processed_files:
            st.markdown(f"- `{name}`")


# ---------------------------------------------------------------------------
# Main area — header
# ---------------------------------------------------------------------------

st.title("📄 Document Q&A")
st.caption(
    "Upload up to 3 PDFs using the sidebar, then ask questions about their content. "
    "Answers are grounded in the documents and include source citations."
)

# Gate the chat interface until at least one document set has been processed.
if not st.session_state.vector_store:
    st.info("Upload and process your documents using the sidebar to get started.")
    st.stop()


# ---------------------------------------------------------------------------
# Main area — chat interface
# ---------------------------------------------------------------------------

# Render the full conversation history so far.
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept a new question from the user.
if user_question := st.chat_input("Ask a question about your documents…"):

    # Display the user's message immediately (before we wait for the LLM).
    with st.chat_message("user"):
        st.markdown(user_question)

    client = _get_openai_client()
    qa_engine = QAEngine(client, st.session_state.vector_store)

    with st.chat_message("assistant"):
        # Show a live status indicator while retrieving chunks and waiting for
        # the first token — gives the user clear feedback during the latency gap.
        with st.status("Searching documents…", expanded=False) as status:
            token_stream, source_chunks = qa_engine.answer(
                question=user_question,
                chat_history=st.session_state.chat_history,
            )
            status.update(label="Generating answer…", state="running")

        # st.write_stream consumes the generator and renders tokens as they arrive.
        response_text: str = st.write_stream(token_stream)

        # Render collapsible source citations beneath the answer.
        if source_chunks:
            with st.expander(f"Sources ({len(source_chunks)})", expanded=False):
                for i, chunk in enumerate(source_chunks, start=1):
                    with st.container(border=True):
                        left, right = st.columns([5, 1])
                        left.markdown(f"**{chunk['source']}**")
                        right.markdown(
                            f"<span style='background:#e8f0fe;color:#1a56db;"
                            f"padding:2px 8px;border-radius:10px;font-size:0.8rem'>"
                            f"Page {chunk['page']}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(chunk["text"])

    # Persist both turns so they appear on the next re-run and feed into
    # the next question's chat history.
    st.session_state.chat_history.append(
        {"role": "user", "content": user_question}
    )
    st.session_state.chat_history.append(
        {"role": "assistant", "content": response_text}
    )
