# backend_setup.py

from src.data_ingestion.ingestion_pipeline import run_data_ingestion_pipeline

# ---------- 1. Run data ingestion ----------
print("Running ingestion pipeline...")
run_data_ingestion_pipeline()
print("Setup complete.")