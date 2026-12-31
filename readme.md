# Hybrid Memory Chatbot

A lightweight, modular conversational AI chatbot built with **LangGraph**, **LangChain**, **Google Gemini**, and **Pydantic**.

Instead of passing the entire chat history on every turn, it uses a **hybrid memory strategy**: it keeps the last *N* messages verbatim for immediate context while rolling older messages into a structured summary and a list of key facts.

## How It Works

1. **`chat` node** — Combines the running `summary`, extracted `key_facts`, and recent `messages`, then invokes Gemini to generate a reply.
2. **`should_summarize` conditional edge** — Checks whether `len(messages)` exceeds `MAX_MESSAGES_BEFORE_SUMMARY`.
3. **`summarize` node** — Archives older messages (everything except the last `KEEP_LAST_N`), updates `summary` and `key_facts` using structured Pydantic output (`SummaryOutput`), and removes those old messages from state using `RemoveMessage`.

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
```

## Setup

### 1. Clone and create a virtual environment

```powershell
git clone <your-repo-url>
cd hybrid-memory-chatbot

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Google AI Studio API key:

```env
GOOGLE_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
MAX_MESSAGES_BEFORE_SUMMARY=6
KEEP_LAST_N=2
MODEL_TEMPERATURE=0.3
```

## Usage

Run the CLI chatbot:

```powershell
python main.py
```

### Built-in Commands

* `/state` — Inspect the current message buffer count, running `summary`, and extracted `key_facts`.
* `exit` or `quit` — End the session.

## Planned Improvements (Non-RAG)

* Persistent storage using SQLite or PostgreSQL checkpointers instead of `InMemorySaver`.
* Token-based trimming rather than message-count thresholds.
* Cross-thread long-term memory using LangGraph `Store`.
* Tool calling and human-in-the-loop interrupts.