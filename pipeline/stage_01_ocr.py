"""
Stage 01 — OCR
Extract text and tables from raw PDF financial documents.
Outputs structured JSON artifacts to data/artifacts/.
"""

from financial_bot.utils import get_logger, mlflow_stage, clear_vram
from financial_bot.config import RAW_DIR, ARTIFACTS_DIR, OCR_DPI, OCR_CONFIDENCE_THRESHOLD

log = get_logger(__name__)


@mlflow_stage("stage_01_ocr")
def run():
    """Execute the OCR pipeline stage."""
    log.info("Starting OCR stage — scanning %s", RAW_DIR)

    # TODO: Implement OCR logic
    #   1. Iterate over PDFs in RAW_DIR
    #   2. Run OCR (e.g., Tesseract, Doctr, PaddleOCR)
    #   3. Filter by OCR_CONFIDENCE_THRESHOLD
    #   4. Write structured JSON to ARTIFACTS_DIR

    clear_vram()
    log.info("OCR stage complete.")


if __name__ == "__main__":
    run()
