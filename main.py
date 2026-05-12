#!/usr/bin/env python3
"""
Interactive CLI for the Self-RAG university assistant.

Usage:
  python main.py            # start the chat REPL
  python main.py --ingest   # rebuild the knowledge base, then start the REPL
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def check_env() -> None:
    import os
    if not os.getenv("GOOGLE_API_KEY"):
        sys.exit(
            "Error: GOOGLE_API_KEY is not set.\n"
            "Copy .env.example → .env and add your Google AI Studio key."
        )


def check_vectorstore() -> None:
    chroma_dir = Path(__file__).parent / "chroma_db"
    if not chroma_dir.exists():
        sys.exit(
            "Error: knowledge base not found.\n"
            "Run `python ingest.py` (or `python main.py --ingest`) first."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-RAG University Assistant")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="(Re)build the ChromaDB knowledge base before starting the chat.",
    )
    args = parser.parse_args()

    check_env()

    if args.ingest:
        from ingest import ingest
        ingest()

    check_vectorstore()

    from graph import run_query

    print("=" * 60)
    print("  University Self-RAG Assistant  (Gemini + ChromaDB)")
    print("  Type 'quit' or press Ctrl-C to exit.")
    print("=" * 60)
    print()

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q", "bye"}:
            print("Goodbye!")
            break

        print()
        answer = run_query(query)
        print(f"\nAssistant: {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
