"""
Stage 02 — Validation
Validate OCR outputs: cross-check totals, flag anomalies, ensure data quality.
"""

from financial_bot.utils import get_logger, mlflow_stage
from financial_bot.config import ARTIFACTS_DIR, VALIDATION_TOLERANCE

log = get_logger(__name__)


@mlflow_stage("stage_02_validation")
def run():
    """Execute the validation pipeline stage."""
    log.info("Starting validation stage — reading artifacts from %s", ARTIFACTS_DIR)

    # TODO: Implement validation logic
    #   1. Load JSON artifacts from ARTIFACTS_DIR
    #   2. Cross-check financial totals within VALIDATION_TOLERANCE
    #   3. Flag anomalies / missing fields
    #   4. Write validated artifacts back

    log.info("Validation stage complete.")


if __name__ == "__main__":
    run()
