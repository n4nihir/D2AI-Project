from src.llm.groq_llm import groq_llm
from src.utils.config import safe_json_loads


def critic_node(state):
    question = state["question"]
    answer = state["proposed_answer"]
    memory_context = state.get("memory_context","")
    doc_context = state.get("doc_context","")
    model = groq_llm()

    print("---CRITIC NODE---")

    prompt = f"""
    You are a strict JSON-only validator.

    Analyze the following:

    Question: {question}
    Answer: {answer}
    Memory: {memory_context}
    DocContext: {doc_context}

    Return ONLY a valid JSON dictionary and nothing else.
    No explanation. No preamble. No markdown.

    The JSON structure must be exactly:

    {{
    "support": "SUPPORTED" or "NOT_SUPPORTED",
    "contradiction": "YES" or "NO",
    "instruction": "<string, may be empty>"
    }}

    Begin output now.
    """


    raw = model.invoke(prompt).content
    parsed = safe_json_loads(raw)

    return {"validation": parsed}