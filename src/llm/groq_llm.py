from src.utils.constants import GROQ_LLM_MODEL
from langchain_groq import ChatGroq

def groq_llm():
    llm = ChatGroq(model=GROQ_LLM_MODEL, temperature=0)

    return llm