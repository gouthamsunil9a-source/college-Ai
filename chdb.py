"""Backward-compatible Chroma index builder."""

import os

os.environ["RAG_VECTOR_STORE"] = "chroma"

from build_database import main


if __name__ == "__main__":
    raise SystemExit(main())

