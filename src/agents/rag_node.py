from src.utils.constants import VECTORSTORE_PATH, HUGGINGFACE_EMBEDDING_MODEL
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from src.llm.groq_llm import groq_llm
from src.utils.config import save_memory

def rag_retriever():
    vector_db = FAISS.load_local(f"{VECTORSTORE_PATH}/RAG_Store", HuggingFaceEmbeddings(model_name = HUGGINGFACE_EMBEDDING_MODEL), allow_dangerous_deserialization=True)

    retriever = vector_db.as_retriever()

    return retriever

def rag_node(state):
    """
    Node: rag
    Purpose:
        Sub-process for retrieval-based answering:
            1. Retrieve relevant chunks
            2. Check if chunks are relevant and sufficient
            3. Compress or merge context
            4. Use LLM to answer using ONLY local knowledge
            5. Detect hallucinations or insufficient evidence
            6. Return success/failure to allow fallback to LLM node

    Returns:
        On success: {"answer": "...", "success": True}
        On failure: {"success": False}
    """

    print("---RAG NODE---")

    question = state["question"]
    model = groq_llm()
    retriever = rag_retriever()


    # 1. Retrieve chunks
    docs = retriever.invoke(question)
    if not docs:
        return {"success": False}

    # 2. Check basic sufficiency: requires some minimum content
    merged_context = "\n\n".join(d.page_content for d in docs)

    if len(merged_context.strip()) < 100:
        return {"success": False}

    # 3. LLM answer using ONLY retrieved content
    answer_prompt = f"""
        You are a strict RAG answering agent.

        Use ONLY the following retrieved context to answer the question.
        If the answer cannot be found in this context, explicitly say:
        "The context does not contain the required information."

        ---- CONTEXT START ----
        {merged_context}
        ---- CONTEXT END ----

        Question: {question}
        Answer:
    """

    answer = model.invoke(answer_prompt).content.strip()


    # 4. Hallucination detection
    # If the model thinks there is insufficient info → FAIL
    hallucination_signals = [
        "not in the context",
        "context does not",
        "no information",
        "cannot be answered",
        "not provided",
        "not found",
        "insufficient",
    ]

    answer_lower = answer.lower()

    if any(signal in answer_lower for signal in hallucination_signals):
        return {"success": False}

    # 5. Confidence scoring (LLM self-check)
    validation_prompt = f"""
    You are a consistency validator.

    Question: {question}
    Retrieved Context: {merged_context}
    Proposed Answer: {answer}

    Does the answer strictly follow from the retrieved context?
    Respond with "yes" or "no".
    """

    validation = model.invoke(validation_prompt).content.strip().lower()

    if validation != "yes":
        # Not confident → fallback
        return {"success": False}


    # 6. Save memory event
    save_memory(f"Q: {question}\nA (RAG): {answer}", metadata={"source": "rag"})

    
    # 6. Successful RAG output
    return {
    "proposed_answer": answer,
    "doc_context": merged_context,
    "success": True,
    "source_node": "RAG"
    }