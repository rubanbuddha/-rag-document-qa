"""
RAG Document Q&A Assistant
Author: Ruban Buddha Kanmani Rajan
Description: Upload PDFs and ask questions — powered by LangChain + ChromaDB + Mistral/OpenAI
"""

import streamlit as st
import os
from src.document_processor import process_documents
from src.rag_chain import build_rag_chain, ask_question
from src.utils import format_sources, clear_vectorstore

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 600; margin-bottom: 0.25rem; }
    .sub-header  { color: #666; font-size: 1rem; margin-bottom: 2rem; }
    .source-box  { background: #f8f9fa; border-left: 3px solid #0066cc;
                   padding: 0.75rem 1rem; border-radius: 4px; margin: 0.5rem 0;
                   font-size: 0.875rem; }
    .answer-box  { background: #f0f7ff; border-radius: 8px;
                   padding: 1.25rem; margin: 1rem 0; }
    .metric-card { background: #fff; border: 1px solid #e0e0e0;
                   border-radius: 8px; padding: 1rem; text-align: center; }
    .stButton > button { width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── Session state init ────────────────────────────────────────────────────────
if "rag_chain"       not in st.session_state: st.session_state.rag_chain       = None
if "chat_history"    not in st.session_state: st.session_state.chat_history    = []
if "docs_processed"  not in st.session_state: st.session_state.docs_processed  = False
if "doc_count"       not in st.session_state: st.session_state.doc_count       = 0
if "chunk_count"     not in st.session_state: st.session_state.chunk_count     = 0

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    llm_provider = st.selectbox(
        "LLM Provider",
        ["OpenAI (GPT-3.5)", "Ollama (Mistral 7B — local, free)"],
        help="OpenAI requires an API key. Ollama runs fully locally for free.",
    )

    if llm_provider == "OpenAI (GPT-3.5)":
        api_key = st.text_input("OpenAI API Key", type="password",
                                value=os.getenv("OPENAI_API_KEY", ""))
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    else:
        st.info("Make sure Ollama is running: `ollama serve`\nModel: `ollama pull mistral`")
        api_key = None

    st.divider()
    st.markdown("## 📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF documents to query against.",
    )

    chunk_size    = st.slider("Chunk size (tokens)",    200, 1000, 500, 50)
    chunk_overlap = st.slider("Chunk overlap (tokens)",  0,  200,  50, 10)

    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("🔄 Process Docs", type="primary", use_container_width=True)
    with col2:
        clear_btn = st.button("🗑️ Clear All", use_container_width=True)

    if clear_btn:
        clear_vectorstore()
        st.session_state.rag_chain      = None
        st.session_state.chat_history   = []
        st.session_state.docs_processed = False
        st.session_state.doc_count      = 0
        st.session_state.chunk_count    = 0
        st.success("Cleared!")

    if process_btn and uploaded_files:
        with st.spinner("Processing documents…"):
            try:
                use_openai = llm_provider == "OpenAI (GPT-3.5)"
                vectorstore, n_chunks = process_documents(
                    uploaded_files, chunk_size, chunk_overlap, use_openai=use_openai
                )
                st.session_state.rag_chain = build_rag_chain(
                    vectorstore, use_openai=use_openai
                )
                st.session_state.docs_processed = True
                st.session_state.doc_count      = len(uploaded_files)
                st.session_state.chunk_count    = n_chunks
                st.success(f"✅ {len(uploaded_files)} doc(s) processed into {n_chunks} chunks!")
            except Exception as e:
                st.error(f"Error: {e}")

    elif process_btn and not uploaded_files:
        st.warning("Please upload at least one PDF first.")

    if st.session_state.docs_processed:
        st.divider()
        st.markdown("### 📊 Index Stats")
        c1, c2 = st.columns(2)
        c1.metric("Documents", st.session_state.doc_count)
        c2.metric("Chunks",    st.session_state.chunk_count)

# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📄 RAG Document Q&A Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Upload PDFs → Ask questions → Get answers with cited sources</div>', unsafe_allow_html=True)

if not st.session_state.docs_processed:
    st.info("👈 Upload PDF documents in the sidebar and click **Process Docs** to get started.")

    with st.expander("ℹ️ How it works"):
        st.markdown("""
        **Retrieval-Augmented Generation (RAG)** is a technique that combines:
        1. **Document ingestion** — PDFs are split into overlapping text chunks
        2. **Embedding** — each chunk is converted to a vector using an embedding model
        3. **Vector storage** — chunks are stored in ChromaDB for fast similarity search
        4. **Retrieval** — when you ask a question, the top-k most relevant chunks are retrieved
        5. **Generation** — the LLM generates an answer grounded in those retrieved chunks

        This means answers are **always based on your documents**, not hallucinated.
        """)
else:
    # ── Chat interface ────────────────────────────────────────────────────────
    st.markdown("### 💬 Ask a Question")

    with st.form("question_form", clear_on_submit=True):
        user_question = st.text_input(
            "Your question",
            placeholder="e.g. What are the main findings of this report?",
        )
        col_ask, col_ex = st.columns([3, 1])
        with col_ask:
            submit = st.form_submit_button("Ask →", type="primary", use_container_width=True)
        with col_ex:
            example = st.form_submit_button("Example question", use_container_width=True)

    if example:
        user_question = "Summarise the key points in these documents."
        submit        = True

    if submit and user_question.strip():
        with st.spinner("Searching documents and generating answer…"):
            try:
                result = ask_question(st.session_state.rag_chain, user_question)
                st.session_state.chat_history.append({
                    "question": user_question,
                    "answer":   result["answer"],
                    "sources":  result["sources"],
                })
            except Exception as e:
                st.error(f"Error generating answer: {e}")

    # ── Chat history ──────────────────────────────────────────────────────────
    if st.session_state.chat_history:
        st.markdown("---")
        for i, entry in enumerate(reversed(st.session_state.chat_history)):
            idx = len(st.session_state.chat_history) - i
            with st.expander(f"Q{idx}: {entry['question']}", expanded=(i == 0)):
                st.markdown(f'<div class="answer-box">{entry["answer"]}</div>',
                            unsafe_allow_html=True)

                if entry["sources"]:
                    st.markdown("**📎 Sources used:**")
                    for src in format_sources(entry["sources"]):
                        st.markdown(f'<div class="source-box">{src}</div>',
                                    unsafe_allow_html=True)

        if st.button("🗑️ Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()
