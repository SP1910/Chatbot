from typing import Annotated, List
from pydantic import BaseModel
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ChatState(BaseModel):
    messages: Annotated[List[AnyMessage], add_messages] = []
    summary: str = ""
    key_facts: List[str] = []


class SummaryOutput(BaseModel):
    updated_summary: str
    key_facts: List[str] = []


# messages: Annotated[list[AnyMessage], add_messages] = []
# list[AnyMessage]: Holds a list of LangChain message objects (like HumanMessage, AIMessage, SystemMessage).
# add_messages: A built-in LangGraph reducer function. Instead of overwriting the messages list when a node returns new messages, it appends them (and updates existing messages if they share an ID).