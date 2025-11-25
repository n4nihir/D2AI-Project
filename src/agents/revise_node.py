from src.llm.groq_llm import groq_llm


def revise_node(state):
    instr = state["validation"]["instruction"]
    prev = state["proposed_answer"]
    model = groq_llm()
    if not instr or instr.strip()=="":
        return {"final_answer": prev}
    
    print("---REVISE NODE---")

    prompt = f"""
    Revise the answer to fix this:
    Instruction: {instr}

    Original answer:
    {prev}

    Keep strictly to document context and memory.
    """
    new_answer = model.invoke(prompt).content.strip()
    
    return {
    "final_answer": new_answer,
    "success": True,
    "source_node": "Reviser"
    }
