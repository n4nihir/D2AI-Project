import json
from src.utils.constants import HUGGINGFACE_EMBEDDING_MODEL, VECTORSTORE_PATH
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore import InMemoryDocstore
import os
import faiss

def safe_json_loads(text):
    try:
        return json.loads(text)
    except:
        # attempt to extract first {...} block
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except:
                pass
        # ultimate fallback
        return {
            "support": "NOT_SUPPORTED",
            "contradiction": "YES",
            "instruction": "Fix JSON format and regenerate answer."
        }

def load_or_create_memory_store():
    """
    Loads a FAISS memory store from disk, or creates a new empty one.
    """
    if os.path.exists(f"{VECTORSTORE_PATH}/Memory_Store"):
        try:
            return FAISS.load_local(
                f"{VECTORSTORE_PATH}/Memory_Store",
                embeddings= HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL),
                allow_dangerous_deserialization=True
            )
        except Exception as e:
            print("Error loading memory store:", e)

    # If nothing exists, create an empty memory store
    return FAISS.from_documents([], HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL))

def load_memory_store():
    
    # get dimension safely
    test_vec = HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL).embed_query("hello world")
    embed_dim = len(test_vec)
    faiss_path = os.path.join(f"{VECTORSTORE_PATH}/Memory_Store", "index.faiss")
    meta_path  = os.path.join(f"{VECTORSTORE_PATH}/Memory_Store", "index.pkl")

    # -------- LOAD IF EXISTS --------
    if os.path.exists(faiss_path) and os.path.exists(meta_path):
        return FAISS.load_local(
            f"{VECTORSTORE_PATH}/Memory_Store",
            embeddings=HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL),
            allow_dangerous_deserialization=True
        )

    # -------- CREATE EMPTY INDEX --------
    index = faiss.IndexFlatL2(embed_dim)

    # LangChain FAISS wrapper requires docstore + mapping

    return FAISS(
        embedding_function=HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL),
        index=index,
        docstore=InMemoryDocstore({}),
        index_to_docstore_id={}
    )

def save_memory_store(vs):
    vs.save_local(f"{VECTORSTORE_PATH}/Memory_Store")

# --- Memory Ops ---
def save_memory(text, metadata=None):
    if metadata is None:
        metadata = {}

    doc = Document(page_content=text, metadata=metadata)
    memory_vs = load_memory_store()
    memory_vs.add_documents([doc])
    save_memory_store(memory_vs)   # persist

def retrieve_memory(query, k=5):
    memory_vs = load_memory_store()
    retriever = memory_vs.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)

def add_memory(vs, text, metadata=None):
    """
    Add a text memory entry into FAISS long-term memory.
    """
    doc = Document(page_content=text, metadata=metadata or {})
    vs.add_documents([doc])
    save_memory_store(vs)