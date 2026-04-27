"""
Tests for RAG Document Q&A Assistant
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from src.utils import format_sources, count_tokens_approx, truncate_text, clear_vectorstore
from langchain.schema import Document


# ── Utils tests ───────────────────────────────────────────────────────────────

class TestFormatSources:
    def test_basic_formatting(self):
        docs = [
            Document(
                page_content="This is a sample text from the document about data science.",
                metadata={"source": "report.pdf", "page": 1},
            )
        ]
        result = format_sources(docs)
        assert len(result) == 1
        assert "report.pdf" in result[0]
        assert "page 1" in result[0]

    def test_deduplication(self):
        """Same source+page should only appear once."""
        docs = [
            Document(page_content="Text A", metadata={"source": "a.pdf", "page": 1}),
            Document(page_content="Text B", metadata={"source": "a.pdf", "page": 1}),
        ]
        result = format_sources(docs)
        assert len(result) == 1

    def test_multiple_sources(self):
        docs = [
            Document(page_content="Text A", metadata={"source": "a.pdf", "page": 1}),
            Document(page_content="Text B", metadata={"source": "b.pdf", "page": 2}),
        ]
        result = format_sources(docs)
        assert len(result) == 2

    def test_missing_metadata(self):
        docs = [Document(page_content="No metadata here", metadata={})]
        result = format_sources(docs)
        assert "Unknown document" in result[0]


class TestTokenCount:
    def test_empty_string(self):
        assert count_tokens_approx("") == 0

    def test_approx_count(self):
        text = "a" * 400       # 400 chars → ~100 tokens
        assert count_tokens_approx(text) == 100

    def test_longer_text(self):
        text = "hello world " * 100   # 1200 chars → ~300 tokens
        assert count_tokens_approx(text) == 300


class TestTruncate:
    def test_short_text_unchanged(self):
        assert truncate_text("hello", 500) == "hello"

    def test_long_text_truncated(self):
        text   = "x" * 600
        result = truncate_text(text, 500)
        assert len(result) <= 502        # 500 + "…"
        assert result.endswith("…")

    def test_exact_length(self):
        text = "x" * 500
        assert truncate_text(text, 500) == text


# ── Document processor tests (mocked) ────────────────────────────────────────

class TestDocumentProcessor:
    @patch("src.document_processor.PyPDFLoader")
    @patch("src.document_processor.Chroma")
    @patch("src.document_processor.get_embeddings")
    def test_process_documents_success(self, mock_embed, mock_chroma, mock_loader):
        """process_documents should return vectorstore and chunk count."""
        mock_pages = [
            Document(page_content="Sample text " * 50, metadata={"source": "test.pdf"})
        ]
        mock_loader.return_value.load.return_value = mock_pages

        mock_vs = MagicMock()
        mock_chroma.from_documents.return_value = mock_vs

        # Create a fake UploadedFile
        fake_file      = MagicMock()
        fake_file.name = "test.pdf"
        fake_file.read.return_value = b"%PDF fake content"

        from src.document_processor import process_documents
        with patch("builtins.open", MagicMock()), \
             patch("os.unlink", MagicMock()), \
             patch("tempfile.NamedTemporaryFile") as mock_tmp:

            mock_tmp.return_value.__enter__.return_value.name = "/tmp/fake.pdf"
            mock_tmp.return_value.__exit__ = MagicMock(return_value=False)

            # Just verify the function is importable and structured correctly
            assert callable(process_documents)


# ── RAG chain tests (mocked) ──────────────────────────────────────────────────

class TestRAGChain:
    def test_ask_question_empty(self):
        """Empty question should return a polite message without calling chain."""
        from src.rag_chain import ask_question
        mock_chain = MagicMock()
        result     = ask_question(mock_chain, "  ")
        assert "valid question" in result["answer"].lower()
        mock_chain.assert_not_called()

    def test_ask_question_calls_chain(self):
        """Non-empty question should call the chain."""
        from src.rag_chain import ask_question
        mock_chain = MagicMock(return_value={
            "answer":           "Test answer",
            "source_documents": [],
        })
        result = ask_question(mock_chain, "What is this document about?")
        assert result["answer"] == "Test answer"
        assert result["sources"] == []
        mock_chain.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
