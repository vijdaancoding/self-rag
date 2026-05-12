"""
@tool decorated functions used by the Self-RAG graph.

All tools use Pydantic input schemas and descriptive docstrings.
LLM and vector store are initialised lazily on first call.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "university_kb"
EMBED_MODEL = "models/gemini-embedding-001"


# ── Lazy singletons ──────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_llm() -> ChatGoogleGenerativeAI:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(model=model, temperature=0)


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    if not CHROMA_DIR.exists():
        raise RuntimeError(
            f"ChromaDB not found at {CHROMA_DIR}. Run `python ingest.py` first."
        )
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


# ── Pydantic input schemas ───────────────────────────────────────────────────

class RetrieveInput(BaseModel):
    query: str = Field(description="Natural-language query to search in the university knowledge base.")
    k: int = Field(default=5, description="Number of documents to retrieve (top-k by similarity).")


class WebSearchInput(BaseModel):
    query: str = Field(description="Search query to send to DuckDuckGo.")
    max_results: int = Field(default=5, description="Maximum number of web results to return.")


class GradeRelevanceInput(BaseModel):
    query: str = Field(description="The user's original question.")
    document_content: str = Field(description="Text content of the retrieved document chunk to evaluate.")


class CheckGroundednessInput(BaseModel):
    answer: str = Field(description="The generated answer to verify.")
    context: str = Field(description="The source context (retrieved docs or web snippets) used to generate the answer.")


# ── Tools ────────────────────────────────────────────────────────────────────

@tool(args_schema=RetrieveInput)
def retrieve_from_knowledge_base(query: str, k: int = 5) -> list[dict]:
    """Search the university knowledge base (ChromaDB) for documents relevant to the query.

    Returns a list of dicts with keys: 'content', 'source', 'department', 'doc_type',
    'course_level', and 'page'.
    """
    vs = _get_vectorstore()
    docs = vs.similarity_search(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", ""),
            "department": doc.metadata.get("department", ""),
            "doc_type": doc.metadata.get("doc_type", ""),
            "course_level": doc.metadata.get("course_level", ""),
            "page": doc.metadata.get("page", ""),
        }
        for doc in docs
    ]


@tool(args_schema=WebSearchInput)
def search_web(query: str, max_results: int = 5) -> list[str]:
    """Search the web using DuckDuckGo (free, no API key required).

    Returns a list of result snippets in the format 'Title: Body'.
    Falls back to an empty list on connection errors.
    """
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
            return [
                f"{r.get('title', '')}: {r.get('body', '')}"
                for r in (results or [])
            ]
    except Exception as exc:
        return [f"[Web search failed: {exc}]"]


@tool(args_schema=GradeRelevanceInput)
def grade_document_relevance(query: str, document_content: str) -> dict:
    """Use Gemini to assess whether a document chunk is relevant to the query.

    Returns {'relevant': bool, 'reason': str}.
    A document is relevant only if it directly helps answer the query.
    """
    from pydantic import BaseModel as _BaseModel

    class _Grade(_BaseModel):
        relevant: bool = Field(description="True if the document directly helps answer the query.")
        reason: str = Field(description="One-sentence justification.")

    llm = _get_llm().with_structured_output(_Grade)
    prompt = (
        "You are a relevance grader for a university knowledge base.\n"
        "Assess whether the document excerpt below is relevant to the query.\n\n"
        f"Query: {query}\n\n"
        f"Document:\n{document_content}"
    )
    result = llm.invoke(prompt)
    return {"relevant": result.relevant, "reason": result.reason}


@tool(args_schema=CheckGroundednessInput)
def check_answer_groundedness(answer: str, context: str) -> dict:
    """Use Gemini to verify that the answer is fully grounded in the provided context.

    Returns {'grounded': bool, 'reason': str}.
    An answer is grounded when every factual claim can be traced to the context.
    Honest statements like 'I don't have information on this' are always grounded.
    """
    from pydantic import BaseModel as _BaseModel

    class _Check(_BaseModel):
        grounded: bool = Field(
            description="True if every factual claim in the answer is supported by the context."
        )
        reason: str = Field(description="One-sentence explanation.")

    llm = _get_llm().with_structured_output(_Check)
    prompt = (
        "You are a fact-checker for a university assistant.\n"
        "Decide if the answer is fully grounded in the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Answer:\n{answer}"
    )
    result = llm.invoke(prompt)
    return {"grounded": result.grounded, "reason": result.reason}
