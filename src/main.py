from src.utils.config import add_memory, load_or_create_memory_store
import streamlit as st
import os
from dotenv import load_dotenv

from src.data_ingestion.ingestion_pipeline import run_data_ingestion_pipeline
from src.graph.build_graph import build_app


# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
os.environ["TAVILY_API_KEY"] = os.getenv("TAVILY_API_KEY")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

def load_agentic_app():
    # -------------------------------
    # Streamlit Page Configuration
    # -------------------------------
    st.set_page_config(page_title="Agentic RAG Chatbot", layout="wide")
    st.title("🤖 Agentic RAG Chatbot for 3GPP 23.501")
    st.caption("Powered by LangGraph + Streamlit")

    # -------------------------------
    # Run data ingestion ONCE
    # -------------------------------
    if "data_ingested" not in st.session_state:
        with st.spinner("Running data ingestion pipeline..."):
            run_data_ingestion_pipeline()
        st.success("Data ingestion complete! Vectorstore ready.")
        st.session_state.data_ingested = True
    else:
        st.info("Data already loaded. Ready to chat!")


    # -------------------------------
    # Build the LangGraph app (only once)
    # -------------------------------
    if "agent_app" not in st.session_state:
        with st.spinner("Initializing Agentic Workflow Engine..."):
            st.session_state.agent_app = build_app()
        st.success("Agentic Graph Ready!")
    else:
        app = st.session_state.agent_app


    # ---------- Load Long-Term Memory ----------
    if "memory_vs" not in st.session_state:
        st.session_state.memory_vs = load_or_create_memory_store()

    # -------------------------------
    # Chat UI
    # -------------------------------
    st.subheader("💬 Ask a question")

    # Session memory for chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display previous messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])


    # Chat input box
    user_input = st.chat_input("Ask me anything...")

    if user_input:
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        # Run agent pipeline
        with st.spinner("Thinking..."):
            result = app.invoke({
                "question": user_input,
                "memory_vs": st.session_state.memory_vs,
                "chat_history": st.session_state.chat_history
            })

        # Decide final answer
        final_answer = (
            result.get("proposed_answer")
            or result.get("final_answer")
        )

        # Show assistant message
        st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
        st.chat_message("assistant").write(final_answer)

        # -------- Save to FAISS long-term memory --------
        add_memory(
            st.session_state.memory_vs,
            text=final_answer,
            metadata={"source": "assistant_response"}
        )
