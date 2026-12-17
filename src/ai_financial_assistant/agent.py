from ai_financial_assistant.embeddings import EmbeddingClient
from ai_financial_assistant.llm import LLMClient
from ai_financial_assistant.repository import DocumentRepository
from ai_financial_assistant.tools import TOOLS, execute_tool


async def run_agent(
    prompt: str,
    llm_client: LLMClient,
    embedding_client: EmbeddingClient,
    repository: DocumentRepository,
) -> str:

    system = (
        "You are a helpful assistant that answers questions about finance. "
        "Use the available tools to search for relevant information before answering. "
        "Answer based ONLY on the data returned by the tools. "
        "Do not make up information."
    )

    messages: list[dict[str, str]] = []

    if system:
        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})

    data = await llm_client.chat(messages=messages, tools=TOOLS)

    retries = 1

    while data["message"].get("tool_calls") and retries < 5:
        tool = data["message"]["tool_calls"][0]["function"]
        arguments = tool["arguments"]
        tool_response = await execute_tool(
            name=tool["name"],
            arguments=arguments,
            embedding_client=embedding_client,
            repository=repository,
        )
        messages.append(data["message"])
        messages.append({"role": "tool", "content": tool_response})

        data = await llm_client.chat(messages=messages, tools=TOOLS)

        retries += 1
    return data["message"]["content"]
