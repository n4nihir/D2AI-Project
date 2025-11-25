def memory_node(state):
    """
    Node: memory
    Purpose:
        - Retrieve long-term memory from FAISS based on the query
        - Insert memory_context into graph state
    """

    print("---MEMORY NODE---")
    question = state["question"]
    memory_vs = state["memory_vs"]

    memories = memory_vs.similarity_search(question, k=5)

    memory_context = "\n\n".join([m.page_content for m in memories])

    return {"memory_context": memory_context}