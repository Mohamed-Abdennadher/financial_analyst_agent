"""
Global settings: VRAM limits, file paths, thresholds.

All paths are derived from PROJECT_ROOT, which is the directory
containing this file (the project root).
"""

import os
from pathlib import Path

# ── Project Paths ───────────────────────────────────────────────
# config.py lives at the project root → single .parent
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
STORE_DIR = DATA_DIR / "store"

# ── VRAM / Hardware ─────────────────────────────────────────────
# RTX 3050 Laptop = 4 GB VRAM. This is the hard ceiling.
VRAM_LIMIT_GB = float(os.getenv("VRAM_LIMIT_GB", "4.0"))

# ── OCR ─────────────────────────────────────────────────────────
OCR_CONFIDENCE_THRESHOLD = 0.85
OCR_DPI = 300

# ── Validation ──────────────────────────────────────────────────
VALIDATION_TOLERANCE = 0.01  # Acceptable rounding tolerance

# ── RAG / Vector Store ──────────────────────────────────────────
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

# ── Database ────────────────────────────────────────────────────
DUCKDB_PATH = STORE_DIR / "financial.duckdb"

# ── MLflow ──────────────────────────────────────────────────────
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
MLFLOW_EXPERIMENT_NAME = "financial_bot"
