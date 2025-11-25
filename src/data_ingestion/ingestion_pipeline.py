from src.data_ingestion.pdf_saver import pdf_saver
from src.data_ingestion.pdf_loader import pdf_loader
from src.data_ingestion.text_cleaner import text_cleaner
from src.data_ingestion.text_splitter import text_splitter
from src.data_ingestion.text_embedder import text_embedder

def run_data_ingestion_pipeline():
    pdf_saver()
    raw_txt = pdf_loader()

    cleaned_txt = text_cleaner(raw_txt)

    split_text = text_splitter(cleaned_txt)

    text_embedder(split_text)