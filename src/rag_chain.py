"""
RAG Chain
Builds the retrieval-augmented generation chain and handles Q&A.
"""

from typing import Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate


# ── Prompt template ───────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    template="""You are a helpful document assistant. Answer the user's question
using ONLY the context provided below. If the answer is not found in the context,
say "I couldn't find that information in the uploaded documents."

Always be concise, accurate, and cite which document/page your answer comes from
when possible.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:""",
    input_variables=["context", "chat_history", "question"],
)


def get_llm(use_openai: bool = True):
    """Return the configured LLM."""
    if use_openai:
        return ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.1,          # low temp for factual retrieval
            max_tokens=1024,
        )
    # Free local alternative via Ollama
    return Ollama(model="mistral", temperature=0.1)


def build_rag_chain(vectorstore: Chroma, use_openai: bool = True) -> ConversationalRetrievalChain:
    """
    Build a ConversationalRetrievalChain with memory.

    Args:
        vectorstore : ChromaDB vectorstore with indexed documents
        use_openai  : use OpenAI LLM (else Ollama Mistral)

    Returns:
        A ready-to-use ConversationalRetrievalChain
    """
    llm = get_llm(use_openai)

    retriever = vectorstore.as_retriever(
        search_type="mmr",            # Maximal Marginal Relevance — reduces redundancy
        search_kwargs={
            "k": 5,                   # top-5 chunks
            "fetch_k": 20,            # candidates before MMR re-ranking
            "lambda_mult": 0.7,       # diversity vs relevance balance
        },
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        output_key="answer",
        return_messages=True,
        k=5,                          # keep last 5 turns in memory
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": RAG_PROMPT},
        return_source_documents=True,
        verbose=False,
    )

    return chain


def ask_question(chain: ConversationalRetrievalChain, question: str) -> Dict[str, Any]:
    """
    Ask a question against the RAG chain.

    Args:
        chain    : built ConversationalRetrievalChain
        question : user's natural language question

    Returns:
        dict with keys: answer (str), sources (list of Document)
    """
    if not question.strip():
        return {"answer": "Please enter a valid question.", "sources": []}

    result = chain({"question": question})

    return {
        "answer":  result.get("answer", "No answer generated."),
        "sources": result.get("source_documents", []),
    }
