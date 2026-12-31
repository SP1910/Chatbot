# Chatbot

A lightweight, modular conversational AI chatbot built with **LangGraph**, **LangChain**, **Google Gemini**, and **Pydantic**.

Instead of passing the entire chat history on every turn, it uses a **hybrid memory strategy**: it keeps the last *N* messages verbatim for immediate context while rolling older messages into a structured summary and a list of key facts.

## How It Works

1. **'chat' node** — Combines the running `summary`, extracted `key_facts`, and recent `messages`, then invokes Gemini to generate a reply.
2. **'should_summarize' conditional edge** — Checks whether `len(messages)` exceeds `MAX_MESSAGES_BEFORE_SUMMARY`.
3. **'summarize' node** — Archives older messages (everything except the last `KEEP_LAST_N`), updates `summary` and `key_facts` using structured Pydantic output (`SummaryOutput`), and removes those old messages from state using `RemoveMessage`.

## Project Structure

```text
hybrid-memory-chatbot/
├── .env.example        # Environment variable template
├── .gitignore
├── requirements.txt
├── main.py             # CLI loop to run and test the chatbot
└── src/
    ├── __init__.py
    ├── config.py       # Settings validation via Pydantic
    ├── schemas.py      # ChatState and SummaryOutput Pydantic models
    ├── nodes.py        # chat_node, summarize_node, and routing logic
    └── graph.py        # StateGraph wiring and InMemorySaver checkpointer
