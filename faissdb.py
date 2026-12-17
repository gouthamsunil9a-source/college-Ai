"""Backward-compatible FAISS index builder."""

import os

os.environ["RAG_VECTOR_STORE"] = "faiss"

from build_database import main


if __name__ == "__main__":
    raise SystemExit(main())
