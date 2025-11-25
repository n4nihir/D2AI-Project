from src.utils.constants import RAW_DATA_PATH
import pymupdf

def pdf_loader():
    print(f"Loading PDF from path: {RAW_DATA_PATH}/source.pdf")
    doc = pymupdf.open(f"{RAW_DATA_PATH}/source.pdf")

    raw_text = ""
    for page in doc:
        raw_text += page.get_text()

    ## Save raw text to a file
    with open(f"{RAW_DATA_PATH}/source.txt", "w", encoding="utf-8") as f:
        f.write(raw_text)

    return raw_text