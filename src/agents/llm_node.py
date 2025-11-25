from src.llm.groq_llm import groq_llm
from src.utils.config import save_memory


def llm_node(state):
    """
    Node: llm
    Purpose:
        - Handle general knowledge questions
        - Provide explanations, reasoning, rewriting, etc.

    Input: question
    Output: answer
    """
    print("---LLM NODE---")

    question = state["question"]
    chat_history = state.get("chat_history", [])
    model = groq_llm()

    history_text = "\n".join(
        f"{turn['role']}: {turn['content']}"
        for turn in chat_history
    )

    prompt = f"""
        You are an assistant in a multi-turn conversation.

        Conversation so far:
        {history_text}

        User question: {question}

        Answer as the assistant.
    """

    result = model.invoke(prompt)
    answer = result.content.strip()

    save_memory(f"Q: {question}\nA (LLM): {answer}", metadata={"source": "llm"})

    return {
    "proposed_answer": answer,
    "doc_context": "",
    "success": True,
    "source_node": "LLM"
    }