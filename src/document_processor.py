"""
Document Processor
Handles PDF loading, text splitting, embedding, and ChromaDB storage.
"""

import os
import tempfile
from typing import List, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings

CHROMA_DIR = "./chroma_db"


def get_embeddings(use_openai: bool = True):
    """Return the appropriate embeddings model."""
    if use_openai:
        return OpenAIEmbeddings(model="text-embedding-3-small")
    return OllamaEmbeddings(model="mistral")


def process_documents(
    uploaded_files,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    use_openai: bool = True,
) -> Tuple[Chroma, int]:
    """
    Process uploaded PDF files into a ChromaDB vectorstore.

    Args:
        uploaded_files : list of Streamlit UploadedFile objects
        chunk_size     : max tokens per chunk
        chunk_overlap  : overlap between consecutive chunks
        use_openai     : use OpenAI embeddings (else Ollama/Mistral)

    Returns:
        vectorstore : Chroma instance ready for similarity search
        n_chunks    : total number of chunks indexed
    """
    all_docs = []

    for uploaded_file in uploaded_files:
        # Write to a temp file so PyPDFLoader can read it
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            pages  = loader.load()

            # Tag each page with its source filename
            for page in pages:
                page.metadata["source"] = uploaded_file.name

            all_docs.extend(pages)
        finally:
            os.unlink(tmp_path)

    if not all_docs:
        raise ValueError("No text could be extracted from the uploaded documents.")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)

    if not chunks:
        raise ValueError("Document splitting produced zero chunks. Try a larger chunk size.")

    # Build / update ChromaDB vectorstore
    embeddings  = get_embeddings(use_openai)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vectorstore.persist()

    return vectorstore, len(chunks)


def load_existing_vectorstore(use_openai: bool = True) -> Chroma:
    """Load a previously persisted ChromaDB vectorstore."""
    embeddings = get_embeddings(use_openai)
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
