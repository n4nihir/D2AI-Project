import numexpr as ne
from src.llm.groq_llm import groq_llm
from src.utils.config import save_memory

def calculator_node(state):
    """
    Calculator with failure signaling.
    If it fails to interpret or evaluate → success=False
    """

    print("---CALCULATOR NODE---")
    question = state["question"]
    model = groq_llm()

    # Step 1: Try to evaluate directly
    try:
        result = ne.evaluate(question)
        raw = str(result)
    except:
        # Calculator cannot handle natural-language math
        return {"success": False}

    # Step 2: LLM refinement
    refine_prompt = f"""
    The user asked: {question}
    The result of the calculation is: {raw}
    Provide a clean natural-language answer in one sentence.
    """

    refined = model.invoke(refine_prompt).content.strip()

    
    save_memory(f"Q: {question}\nA (Calculator): {refined}", metadata={"source": "calculator"})

    return {
    "proposed_answer": refined,
    "doc_context": "",
    "success": True,
    "source_node": "Calculator"
    }