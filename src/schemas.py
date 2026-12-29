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
