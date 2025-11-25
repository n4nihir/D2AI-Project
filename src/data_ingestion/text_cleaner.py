import re
from src.utils.constants import PROCESSED_DATA_PATH
import os

def remove_headers_footers(text):
    # Remove page numbers like "Page 12"
    text = re.sub(r"Page\s+\d+", " ", text)

    # Remove standalone lines like "ETSI", "3GPP"
    text = re.sub(r"^(ETSI|3GPP)\s*$", " ", text, flags=re.M)

    # Remove URLs
    text = re.sub(r"https?://\S+", " ", text)

    # Remove long horizontal rules (------)
    text = re.sub(r"[-_]{3,}", " ", text)

    return text

def normalize_newlines(text):
    text = re.sub(r"\n{2,}", "\n", text)      # collapse >2 newlines to 1
    return text

def normalize_whitespace(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def fix_hyphens(text):
    return re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)

def remove_long_dots(text):
    return re.sub(r"\.{3,}", "", text)

def text_cleaner(text):
    text = remove_headers_footers(text)
    text = normalize_newlines(text)
    text = fix_hyphens(text)
    text = remove_long_dots(text)
    text = normalize_whitespace(text)

    ## Make directories if not exist
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

    ## Save cleaned text to a file
    with open(f"{PROCESSED_DATA_PATH}/clean_text.txt", "w", encoding="utf-8") as f:
        f.write(text)

    return text