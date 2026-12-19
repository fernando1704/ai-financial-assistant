MAX_MEMORY_MESSAGES = 10


def generate_history(memory: dict[str, list[dict]], session_id: str) -> str:
    history = ""
    for msg in memory[session_id]:
        history += f"{msg['role']}: {msg['content']}\n"

    return history


def insert_message(
    memory: dict[str, list[dict]], session_id: str, user_text: str, response: str
):

    if len(memory[session_id]) >= MAX_MEMORY_MESSAGES:
        del memory[session_id][:2]

    memory[session_id].append({"role": "user", "content": user_text})
    memory[session_id].append({"role": "assistant", "content": response})
