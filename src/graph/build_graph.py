# src/graph/build_graph.py

from langgraph.graph import StateGraph, END
from src.graph.state_definition import GraphState

# Import agent nodes
from src.agents.router_node import router_node
from src.agents.memory_node import memory_node
from src.agents.rag_node import rag_node
from src.agents.web_node import web_node
from src.agents.calculator_node import calculator_node
from src.agents.llm_node import llm_node
from src.agents.critic_node import critic_node
from src.agents.revise_node import revise_node


def build_app():

    print("Entering build_app()")

    graph = StateGraph(GraphState)

    # ----------------------------
    # Register nodes
    # ----------------------------

    graph.add_node("router", router_node)
    graph.add_node("memory", memory_node)
    graph.add_node("rag", rag_node)
    graph.add_node("web", web_node)
    graph.add_node("calculator", calculator_node)
    graph.add_node("llm", llm_node)
    graph.add_node("critic", critic_node)
    graph.add_node("revise", revise_node)

    # ----------------------------
    # Entry point
    # ----------------------------
    graph.set_entry_point("router")

    # ----------------------------
    # 1. router → memory
    # ----------------------------
    graph.add_edge("router", "memory")

    # ----------------------------
    # 2. memory → agent route
    # ----------------------------
    graph.add_conditional_edges(
        "memory",
        lambda state: state["route"],
        {
            "rag": "rag",
            "web": "web",
            "calculator": "calculator",
            "llm": "llm",
        }
    )

    # ----------------------------
    # 3. calculator → critic or llm
    # ----------------------------
    graph.add_conditional_edges(
        "calculator",
        lambda state: state.get("success", False),
        {
            True: "critic",
            False: "llm"
        }
    )

    # ----------------------------
    # 4. rag → critic or llm
    # ----------------------------
    graph.add_conditional_edges(
        "rag",
        lambda state: state.get("success", False),
        {
            True: "critic",
            False: "llm"
        }
    )

    # ----------------------------
    # 5. web → critic (always)
    # ----------------------------
    graph.add_edge("web", "critic")

    # ----------------------------
    # 6. llm → critic (always)
    # ----------------------------
    graph.add_edge("llm", "critic")

    # ----------------------------
    # 7. critic → revise OR END
    # ----------------------------
    graph.add_conditional_edges(
        "critic",
        lambda state: (
            "revise"
            if state.get("validation", {}).get("instruction")
            else "end"
        ),
        {
            "revise": "revise",
            "end": END
        }
    )

    # ----------------------------
    # 8. revise → critic (loop)
    # ----------------------------
    graph.add_edge("revise", "critic")

    # Compile app
    app = graph.compile()
    
    print("Exiting build_app()")
    return app
