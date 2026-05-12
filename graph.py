"""
Self-RAG LangGraph StateGraph.

Pipeline:
  decide_retrieval
    ├─[direct]─→ answer_directly → END
    └─[retrieve]─→ retrieve → grade_documents
                                  ├─[relevant]─→ generate_answer ─→ check_hallucination
                                  │                                    ├─[grounded]──────→ finalize_answer → END
                                  │                                    ├─[retry < 3]─────→ generate_answer (loop)
                                  │                                    └─[exceeded]──────→ respond_with_disclaimer → END
                                  └─[none]────→ web_search ──────→ generate_answer (same hallucination loop)
"""

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from tools import (
    retrieve_from_knowledge_base,
    search_web,
    grade_document_relevance,
    check_answer_groundedness,
)

load_dotenv()

MAX_RETRIES = 3  # total generation attempts (= 1 initial + 2 retries)


# ── State ────────────────────────────────────────────────────────────────────

class GraphState(TypedDict):
    query: str
    needs_retrieval: bool
    retrieved_docs: list          # list[dict] from retrieve tool
    relevant_docs: list           # filtered subset
    web_results: list             # list[str] from web search
    context_source: str           # "none" | "kb" | "web"
    answer: str                   # current draft
    grounded: bool
    retry_count: int              # incremented each call to generate_answer
    final_answer: str             # populated at terminal nodes


# ── LLM ──────────────────────────────────────────────────────────────────────

def _llm() -> ChatGoogleGenerativeAI:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(model=model, temperature=0)


# ── Pydantic schemas for structured decisions ────────────────────────────────

class RetrievalDecision(BaseModel):
    needs_retrieval: bool = Field(
        description="True if the query requires searching the university knowledge base."
    )
    reason: str = Field(description="Brief justification.")


# ── Nodes ────────────────────────────────────────────────────────────────────

def node_decide_retrieval(state: GraphState) -> dict:
    """Classify whether the query needs RAG or can be answered directly."""
    llm = _llm().with_structured_output(RetrievalDecision)
    prompt = (
        "You are a retrieval-decision classifier for a university assistant.\n"
        "The knowledge base contains: CS / EE / BBA course catalogs, a faculty directory, "
        "and academic policies.\n\n"
        "Set needs_retrieval=False for:\n"
        "  • Greetings and small-talk (Hi, Thanks, Goodbye, etc.)\n"
        "  • General world-knowledge questions (what does GPA stand for, what is Python, etc.)\n"
        "  • Pure math or logic questions\n\n"
        "Set needs_retrieval=True for:\n"
        "  • Questions about specific courses, professors, departments, or schedules\n"
        "  • Questions about prerequisites, degree requirements, or policies\n"
        "  • Anything needing university-specific facts\n\n"
        f"Query: {state['query']}"
    )
    result = llm.invoke(prompt)
    print(f"  [decide] needs_retrieval={result.needs_retrieval} — {result.reason}")
    return {"needs_retrieval": result.needs_retrieval}


def node_answer_directly(state: GraphState) -> dict:
    """Answer conversational or general-knowledge queries without retrieval."""
    print("  [path] direct answer (no retrieval needed)")
    llm = _llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful university assistant. Answer concisely and accurately."),
        ("human", "{query}"),
    ])
    answer = (prompt | llm | StrOutputParser()).invoke({"query": state["query"]})
    return {"final_answer": answer, "context_source": "none"}


def node_retrieve(state: GraphState) -> dict:
    """Retrieve top-k documents from the ChromaDB knowledge base."""
    print("  [path] retrieving from knowledge base…")
    docs = retrieve_from_knowledge_base.invoke({"query": state["query"], "k": 5})
    print(f"  [retrieve] got {len(docs)} documents")
    return {"retrieved_docs": docs}


def node_grade_documents(state: GraphState) -> dict:
    """Grade each retrieved document for relevance; keep only relevant ones."""
    relevant = []
    for doc in state["retrieved_docs"]:
        result = grade_document_relevance.invoke({
            "query": state["query"],
            "document_content": doc["content"],
        })
        if result["relevant"]:
            relevant.append(doc)

    context_source = "kb" if relevant else state.get("context_source", "none")
    print(f"  [grade] {len(relevant)}/{len(state['retrieved_docs'])} docs relevant")
    return {"relevant_docs": relevant, "context_source": context_source}


def node_web_search(state: GraphState) -> dict:
    """Fall back to DuckDuckGo web search when the knowledge base yields no relevant docs."""
    print("  [path] KB had no relevant docs — falling back to web search…")
    results = search_web.invoke({"query": state["query"], "max_results": 5})
    print(f"  [web] got {len(results)} results")
    return {"web_results": results, "context_source": "web"}


def _build_context(state: GraphState) -> str:
    """Build a context string from KB docs or web results."""
    if state.get("context_source") == "web":
        return "\n\n".join(state.get("web_results", []))
    return "\n\n".join(
        f"[{d.get('doc_type','')} | {d.get('department','')} | p.{d.get('page','')}]\n{d['content']}"
        for d in state.get("relevant_docs", [])
    )


def node_generate_answer(state: GraphState) -> dict:
    """Generate (or regenerate) an answer from the available context."""
    retry_count = state.get("retry_count", 0) + 1
    source = state.get("context_source", "kb")
    context = _build_context(state)

    retry_note = ""
    if retry_count > 1:
        retry_note = (
            "\nIMPORTANT: A previous draft was flagged as potentially ungrounded. "
            "Regenerate more carefully using ONLY information explicitly present in the context."
        )

    print(f"  [generate] attempt {retry_count}/{MAX_RETRIES} (source={source})")
    llm = _llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful university assistant. Answer the query using ONLY the provided "
            "context. If the context lacks enough information, say so clearly — do not fabricate."
            + retry_note,
        ),
        ("human", "Context:\n{context}\n\nQuery: {query}"),
    ])
    answer = (prompt | llm | StrOutputParser()).invoke({
        "context": context,
        "query": state["query"],
    })
    return {"answer": answer, "retry_count": retry_count}


def node_check_hallucination(state: GraphState) -> dict:
    """Verify the generated answer is grounded in the retrieved context."""
    context = _build_context(state)
    result = check_answer_groundedness.invoke({
        "answer": state["answer"],
        "context": context,
    })
    print(f"  [hallucination] grounded={result['grounded']} — {result['reason']}")
    return {"grounded": result["grounded"]}


def node_finalize_answer(state: GraphState) -> dict:
    """Accept the verified answer as the final response."""
    source_tag = {
        "kb": "[Source: university knowledge base]",
        "web": "[Source: web search]",
        "none": "",
    }.get(state.get("context_source", "none"), "")
    final = state["answer"]
    if source_tag:
        final = f"{final}\n\n{source_tag}"
    return {"final_answer": final}


def node_respond_with_disclaimer(state: GraphState) -> dict:
    """Return a disclaimer when all hallucination-check retries are exhausted."""
    print("  [disclaimer] max retries reached — returning unverified draft")
    disclaimer = (
        "I was unable to verify the accuracy of this response after multiple attempts. "
        "Please consult the official university website or administration for accurate information.\n\n"
        f"[Unverified draft]\n{state.get('answer', 'No answer was generated.')}"
    )
    return {"final_answer": disclaimer}


# ── Conditional edges ────────────────────────────────────────────────────────

def route_after_decide(state: GraphState) -> Literal["retrieve", "answer_directly"]:
    return "retrieve" if state["needs_retrieval"] else "answer_directly"


def route_after_grade(state: GraphState) -> Literal["generate_answer", "web_search"]:
    return "generate_answer" if state.get("relevant_docs") else "web_search"


def route_after_hallucination(
    state: GraphState,
) -> Literal["finalize_answer", "generate_answer", "respond_with_disclaimer"]:
    if state.get("grounded"):
        return "finalize_answer"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "generate_answer"
    return "respond_with_disclaimer"


# ── Graph compilation ─────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(GraphState)

    g.add_node("decide_retrieval", node_decide_retrieval)
    g.add_node("answer_directly", node_answer_directly)
    g.add_node("retrieve", node_retrieve)
    g.add_node("grade_documents", node_grade_documents)
    g.add_node("web_search", node_web_search)
    g.add_node("generate_answer", node_generate_answer)
    g.add_node("check_hallucination", node_check_hallucination)
    g.add_node("finalize_answer", node_finalize_answer)
    g.add_node("respond_with_disclaimer", node_respond_with_disclaimer)

    g.add_edge(START, "decide_retrieval")
    g.add_conditional_edges("decide_retrieval", route_after_decide)
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", route_after_grade)
    g.add_edge("web_search", "generate_answer")
    g.add_edge("generate_answer", "check_hallucination")
    g.add_conditional_edges("check_hallucination", route_after_hallucination)
    g.add_edge("finalize_answer", END)
    g.add_edge("answer_directly", END)
    g.add_edge("respond_with_disclaimer", END)

    return g.compile()


# Compiled graph — import this in main.py
app = build_graph()


def run_query(query: str) -> str:
    """Run a single query through the Self-RAG pipeline and return the final answer."""
    initial: GraphState = {
        "query": query,
        "needs_retrieval": False,
        "retrieved_docs": [],
        "relevant_docs": [],
        "web_results": [],
        "context_source": "none",
        "answer": "",
        "grounded": False,
        "retry_count": 0,
        "final_answer": "",
    }
    result = app.invoke(initial)
    return result["final_answer"]
