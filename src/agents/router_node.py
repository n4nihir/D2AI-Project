from langchain_core.prompts import PromptTemplate
from src.llm.groq_llm import groq_llm

def router_node(state):
    """
    Pure LLM-based Router.
    Only the router prompt decides.
    """
    print("---ROUTER NODE---")

    question = state["question"]
    model = groq_llm()

    router_prompt = PromptTemplate.from_template("""
        You are a routing classifier. Your job is to choose the *single most appropriate* tool.

        Your options:
        - "rag" → use internal knowledge from the PDF / vectorstore. Use this when the question is asking about concepts, facts, definitions, or details that are likely contained in the ingested documents.
        - "web" → use this when the question requires real-time, up-to-date, or internet-sourced information.
        - "calculator" → use this when the question asks for a numeric calculation, arithmetic, equations, or mathematical reasoning.
        - "llm" → use this only when the question is general knowledge, creative, open-ended, or does not clearly belong to any other category.

        Rules:
        1. Prefer RAG if the question seems informational, factual, or definitional and could plausibly be answered by the ingested documents. Keep RAG on priority.
        2. Prefer Web if the question requires current, real-time, or online information.
        3. Prefer Calculator if the question expresses a mathematical operation or requires computation in mathematical form.
        4. Use the LLM tool ONLY if none of the above clearly apply.

        Return exactly one tool name: rag, web, calculator, llm.

        User question:
        {question}
    """)

    decision = model.invoke(
        router_prompt.format(question=question)
    ).content.strip().lower()

    # safety clamp
    if decision not in ["rag", "web", "calculator", "llm"]:
        decision = "llm"

    return {"route": decision}