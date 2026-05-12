#!/usr/bin/env python3
"""
One-time ingestion script: loads university PDFs → chunks → ChromaDB.

Run: python ingest.py
"""

import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "university_kb"
EMBED_MODEL = "models/gemini-embedding-001"


# ── Document classification ──────────────────────────────────────────────────

def classify_document(filename: str) -> dict:
    """Return department and doc_type metadata inferred from filename."""
    name = filename.lower()
    if name.startswith("cs_"):
        return {"department": "CS", "doc_type": "course_catalog"}
    if name.startswith("ee_"):
        return {"department": "EE", "doc_type": "course_catalog"}
    if "bba" in name:
        return {"department": "BBA", "doc_type": "course_catalog"}
    if "faculty" in name:
        return {"department": "University", "doc_type": "faculty_directory"}
    if "polic" in name or "academic" in name:
        return {"department": "University", "doc_type": "academic_policy"}
    return {"department": "Unknown", "doc_type": "general"}


# ── Chunking strategy ────────────────────────────────────────────────────────

_SPLITTERS = {
    "course_catalog": RecursiveCharacterTextSplitter(
        # Double-newlines separate courses; keep descriptions intact
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=600,
        chunk_overlap=80,
    ),
    "faculty_directory": RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". "],
        chunk_size=500,
        chunk_overlap=60,
    ),
    "academic_policy": RecursiveCharacterTextSplitter(
        # Larger size keeps policy sections / rules together
        separators=["\n\n\n", "\n\n", "\n", ". "],
        chunk_size=800,
        chunk_overlap=120,
    ),
}
_DEFAULT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)


def get_splitter(doc_type: str) -> RecursiveCharacterTextSplitter:
    return _SPLITTERS.get(doc_type, _DEFAULT_SPLITTER)


# ── Course-level inference ───────────────────────────────────────────────────

_COURSE_RE = re.compile(r"\b[A-Z]{2,4}\s+(\d{3,4})\b")

def infer_course_level(text: str) -> str:
    match = _COURSE_RE.search(text)
    if not match:
        return "unknown"
    num = int(match.group(1))
    if num < 200:
        return "100"
    if num < 300:
        return "200"
    if num < 400:
        return "300"
    if num < 500:
        return "400"
    return "graduate"


# ── Main ingestion ───────────────────────────────────────────────────────────

def ingest() -> Chroma:
    pdf_paths = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {DATA_DIR}")

    all_chunks = []

    for pdf_path in pdf_paths:
        print(f"  Loading: {pdf_path.name}")
        meta = classify_document(pdf_path.name)
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        for page in pages:
            page.metadata.update(
                source=pdf_path.name,
                department=meta["department"],
                doc_type=meta["doc_type"],
            )

        splitter = get_splitter(meta["doc_type"])
        chunks = splitter.split_documents(pages)

        if meta["doc_type"] == "course_catalog":
            for chunk in chunks:
                chunk.metadata["course_level"] = infer_course_level(chunk.page_content)
        else:
            for chunk in chunks:
                chunk.metadata["course_level"] = "n/a"

        all_chunks.extend(chunks)
        print(f"    → {len(chunks)} chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Building vector store (downloading embedding model on first run)…")

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

    vectorstore = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME,
    )

    print(f"Vector store saved → {CHROMA_DIR}")
    print("Ingestion complete.\n")
    return vectorstore


if __name__ == "__main__":
    ingest()
