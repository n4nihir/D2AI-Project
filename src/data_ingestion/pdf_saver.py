from src.utils.constants import URL, RAW_DATA_PATH
import requests
import os


def pdf_saver():
    print(f"Saving PDF from URL: {URL}")

    ## Download PDF
    response = requests.get(URL)

    ## Make directories if not exist
    os.makedirs(RAW_DATA_PATH, exist_ok=True)

    ## Save PDF to local path
    with open(f"{RAW_DATA_PATH}/source.pdf", "wb") as f:
        f.write(response.content)