"""
Stage 03 — Database Ingestion
Load validated artifacts into DuckDB for structured querying.
"""

from financial_bot.utils import get_logger, mlflow_stage
from financial_bot.config import ARTIFACTS_DIR, DUCKDB_PATH

log = get_logger(__name__)


@mlflow_stage("stage_03_db")
def run():
    """Execute the database ingestion pipeline stage."""
    log.info("Starting DB ingestion — loading into %s", DUCKDB_PATH)

    # TODO: Implement database ingestion
    #   1. Load validated JSON artifacts
    #   2. Create / update DuckDB tables
    #   3. Log row counts to MLflow

    log.info("DB ingestion stage complete.")


if __name__ == "__main__":
    run()
