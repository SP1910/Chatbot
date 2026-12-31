from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph

from src.nodes import chat_node, should_summarize, summarize_node
from src.schemas import ChatState

def build_graph():
    builder = StateGraph(ChatState)

    builder.add_node("chat", chat_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "chat")

    builder.add_conditional_edges(
        "chat",
        should_summarize,
        {
            "summarize":"summarize",
            END: END,
        },
    )

    builder.add_edge("summarize", END)
    
    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)