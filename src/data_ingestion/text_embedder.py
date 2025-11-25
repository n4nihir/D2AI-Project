from src.utils.constants import HUGGINGFACE_EMBEDDING_MODEL, VECTORSTORE_PATH
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def text_embedder(text_chunks):

    model = HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(text_chunks, model)

    ## Save the vectorstore for later use
    vectorstore.save_local(f"{VECTORSTORE_PATH}/RAG_Store")