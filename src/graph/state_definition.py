from typing import TypedDict, Optional, Dict, Any

class GraphState(TypedDict):
    question: str
    route: Optional[str]
    memory_context: Optional[str]
    memory_vs: Any
    proposed_answer: Optional[str]
    doc_context: Optional[str]
    success: Optional[bool]
    validation: Optional[Dict]
    final_answer: Optional[str]
    chat_history: list
    source_node: Optional[str]