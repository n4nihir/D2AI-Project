from src.utils.constants import PROCESSED_DATA_PATH
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def text_splitter(text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                               chunk_overlap=200)
    split_text = text_splitter.split_text(text)

    doc_chunks = []

    for i, chunk in enumerate(split_text):
        doc_chunks.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": "test.pdf",
                    "chunk": i
                }
            )
        )

    ## Save the chunks to a file for verification
    with open(f"{PROCESSED_DATA_PATH}/text_chunks.txt", "w", encoding="utf-8") as f:
        for doc in doc_chunks:
            f.write(f"Chunk {doc.metadata['chunk']}:\n")
            f.write(doc.page_content + "\n\n")
    
    return doc_chunks