from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, RemoveMessage
from langgraph.graph import END
from src.config import get_settings
from src.schemas import ChatState, SummaryOutput

settings = get_settings()

chat_llm = ChatGoogleGenerativeAI(
    model = settings.gemini_model,
    google_api_key = settings.google_api_key,
    temperature = settings.temperature
)

summarizer_llm = ChatGoogleGenerativeAI(
    model = settings.gemini_model,
    google_api_key = settings.google_api_key,
    temperature = 0.0,
).with_structured_output(SummaryOutput)


def chat_node(state: ChatState) -> dict:
    system_parts = ["You are a helpful, concise AI assistant."]

    if state.summary:
        system_parts.append(f"Summary of earlier conversations:\n{state.summary}")

    if state.key_facts:
        facts_text = "\n".join(f"- {fact}" for fact in state.key_facts)
        system_parts.append(f"Important facts to remember:\n{facts_text}")

    system_msg = SystemMessage(content="\n\n".join(system_parts))
    response = chat_llm.invoke([system_msg] + state.messages)

    return {"messages": [response]}


def should_summarize(state: ChatState) -> str:
    if len(state.messages)>settings.max_messages_before_summary:
        return "summarize"
    return END

def summarize_node(state: ChatState) -> dict:
    n = settings.keep_last_n
    messages_to_archive = state.messages[:-n] if n>0 else state.messages

    if not messages_to_archive:
        return {}

    formatted_history = "\n".join(
        f"{msg.type.upper()}: {msg.content}" for msg in messages_to_archive
    )

    prompt = f"""Update the conversation summary and key facts using the newly archived messages.

Existing summary:
{state.summary or "None"}

Existing key facts:
{chr(10).join(f"- {f}" for f in state.key_facts) if state.key_facts else "None"}

Newly archived messages:
{formatted_history}

Instructions:
- Merge the old summary and new messages into a concise summary (2-4 sentences).
- Keep important existing key facts unless contradicted by newer messages.
- Extract any new user preferences, names, goals, or decisions into key_facts.
"""

    result : SummaryOutput = summarizer_llm.invoke([HumanMessage(content=prompt)])

    delete_ops = [RemoveMessage(id=msg.id) for msg in messages_to_archive]

    return {
        "summary": result.updated_summary,
        "key_facts": result.key_facts,
        "messages": delete_ops,
    }