# RAG Document Q&A Assistant

Upload PDFs. Ask questions. Get answers grounded in your documents — not hallucinated.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)

---

## What is RAG?

Retrieval-Augmented Generation (RAG) enhances LLMs by grounding their responses in your own documents rather than relying on training memory.

```
User Question
     |
     v
[PDF docs]  -->  [ChromaDB Vector Store]  -->  [LLM: GPT-3.5 or Mistral]
(chunked &       (similarity search)            |
 embedded)                                      v
                                         Grounded Answer + Source Citations
```

---

## Features

- Multi-PDF upload — process multiple documents at once
- Semantic search — MMR-based retrieval for diverse, relevant chunks
- Conversational memory — remembers context from previous questions
- Source citations — every answer shows which document and page it came from
- Free local mode — use Ollama + Mistral 7B with zero API costs
- Configurable — adjust chunk size, overlap, and top-k retrieval

---

## Project Structure

```
rag-document-qa/
├── app.py                     # Streamlit UI — main entry point
├── src/
│   ├── document_processor.py  # PDF loading, chunking, embedding, ChromaDB
│   ├── rag_chain.py           # LangChain RAG chain with conversational memory
│   └── utils.py               # Source formatting, cleanup helpers
├── tests/
│   └── test_rag.py            # Unit tests (pytest)
├── data/
│   └── sample_docs/           # Put sample PDFs here for testing
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/rubanbuddha/rag-document-qa.git
cd rag-document-qa
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4a. Use OpenAI (requires API key)
```bash
cp .env.example .env
# Add your OpenAI API key to .env
```

### 4b. Use Ollama + Mistral (free, runs locally)
```bash
# Install Ollama from https://ollama.ai
ollama pull mistral
ollama serve         # run in a separate terminal
```

### 5. Launch
```bash
streamlit run app.py
# Open http://localhost:8501
```

---

## Run Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Configuration

| Setting | Default | Description |
|---|---|---|
| Chunk size | 500 | Max tokens per text chunk |
| Chunk overlap | 50 | Overlap between consecutive chunks |
| Top-k retrieval | 5 | Number of chunks retrieved per query |
| LLM temperature | 0.1 | Lower = more factual |
| Memory window | 5 | Past turns kept in context |

---

## Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM (cloud) | OpenAI GPT-3.5-turbo |
| LLM (local) | Mistral 7B via Ollama |
| Embeddings | OpenAI text-embedding-3-small / Ollama |
| Vector store | ChromaDB |
| RAG framework | LangChain |
| PDF parsing | PyPDF + PyMuPDF |

---

## Key Concepts Demonstrated

- RAG architecture (chunking, embedding, retrieval, generation)
- Vector similarity search with MMR re-ranking
- Conversational memory management
- Multi-provider LLM support (cloud + local)
- Production-style project structure with tests

---

## Author

Ruban Buddha Kanmani Rajan
rubann1707@gmail.com | linkedin.com/in/rubanbuddha
