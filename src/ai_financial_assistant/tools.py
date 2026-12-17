from ai_financial_assistant.embeddings import EmbeddingClient
from ai_financial_assistant.repository import DocumentRepository

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search financial documents by semantic similarity",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "limit": {
                        "type": "integer",
                        "description": "Max number of results",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    }
]


async def execute_tool(
    name: str,
    arguments: dict,
    embedding_client: EmbeddingClient,
    repository: DocumentRepository,
) -> str:

    if name == "search_documents":
        embedding = await embedding_client.embed([arguments["query"]])
        documents = await repository.search(
            embedding=str(embedding[0]), limit=int(arguments.get("limit", 3))
        )
        return "\n".join(d["content"] for d in documents)

    return f"Unknown tool: {name}"
