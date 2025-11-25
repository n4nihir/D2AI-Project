from langchain_tavily import TavilySearch
from src.llm.groq_llm import groq_llm
from src.utils.config import save_memory
from dotenv import load_dotenv
import os

load_dotenv()

os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")

tavily = TavilySearch()

def web_node(state):
    """
    Node: web

    Purpose:
    - Perform external web search (Tavily)
    - Summarize and refine the results using an LLM
    """

    print("---WEB NODE---")

    question = state["question"]
    model = groq_llm()
    result = tavily.run(question)

    # Extract top results (2–3 max)
    top_items = result.get("results", [])[:3]

    if not top_items:
        return {"answer": "No reliable online information found."}

    # Combine content from top sources
    combined = "\n\n".join(
        f"Title: {item.get('title')}\nContent: {item.get('content')}"
        for item in top_items
    )

    # Prepare prompt for LLM refinement
    refine_prompt = f"""
    You are a senior research assistant.

    Summarize the following internet search results into a single, 
    concise answer for the user. Avoid unnecessary details.

    User question:
    {question}

    Search results:
    {combined}

    Provide a clean final answer:
    """

    refined_answer = model.invoke(refine_prompt).content.strip()

    
    save_memory(f"Q: {question}\nA (Web): {refined_answer}", metadata={"source": "web"})

    return {
    "proposed_answer": refined_answer,
    "doc_context": combined,
    "success": True,
    "source_node": "Web"
    }