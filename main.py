from langchain_core.messages import HumanMessage
from src.graph import build_graph

def extract_text(content) -> str:
    """Return plain text whether content is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(parts)
    return str(content)


def main():
    graph = build_graph()
    config = {"configurable":{"thread_id":"demo_thread_1"}}
    print("Chatbot ready!! Type 'exit' to quit and '/state' to inspect memory\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("GoodBye.")
            break
        if user_input.lower() == '/state':
            snapshot = graph.get_state(config)
            values = snapshot.values

            print("\n--- Current Graph State ---")
            print(f"Messages in buffer : {len(values.get('messages', []))}")
            print(f"Summary            : {values.get('summary', '') or '(empty)'}")
            print(f"Key facts          : {values.get('key_facts', [])}")
            print("---------------------------\n")
            continue

        result = graph.invoke(
            {"messages":[HumanMessage(content= user_input)]},
            config=config,
        )

        ai_reply = extract_text(result["messages"][-1].content)
        print(f"AI: {ai_reply}\n")

if __name__ == "__main__":
    main()