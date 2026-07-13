"""
Stage 04 — RAG (Retrieval-Augmented Generation)
Build vector embeddings and serve a conversational Q&A interface
over financial documents.
"""

from financial_bot.utils import get_logger, mlflow_stage, clear_vram
from financial_bot.config import (
    STORE_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    TOP_K,
)

log = get_logger(__name__)


@mlflow_stage("stage_04_rag")
def run():
    """Execute the RAG pipeline stage."""
    log.info("Starting RAG stage — embedding model: %s", EMBEDDING_MODEL)

    # TODO: Implement RAG pipeline
    #   1. Chunk documents (CHUNK_SIZE / CHUNK_OVERLAP)
    #   2. Generate embeddings with EMBEDDING_MODEL
    #   3. Store vectors in STORE_DIR (e.g., ChromaDB, FAISS)
    #   4. Expose a retrieval + generation interface

    clear_vram()
    log.info("RAG stage complete.")


if __name__ == "__main__":
    run()
