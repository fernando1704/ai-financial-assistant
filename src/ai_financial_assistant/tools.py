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
    },
    {
        "type": "function",
        "function": {
            "name": "simple_yield_calculator",
            "description": "Calculate compound interest yield given initial value,"
            " annual rate and time period",
            "parameters": {
                "type": "object",
                "properties": {
                    "initial_value": {
                        "type": "number",
                        "description": "The initial value to calculate the yield",
                    },
                    "annual_rate": {
                        "type": "number",
                        "description": "Annual yield rate",
                    },
                    "time": {
                        "type": "integer",
                        "description": "Time of investment in months",
                    },
                },
                "required": ["initial_value", "annual_rate", "time"],
            },
        },
    },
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

    if name == "simple_yield_calculator":
        initial_value = float(arguments["initial_value"])
        annual_rate = float(arguments["annual_rate"])
        time = int(arguments["time"])

        final_value = initial_value * (1 + (annual_rate / 12)) ** time
        yield_value = final_value - initial_value

        return f"Final value: R${final_value:.2f}, Yield: R${yield_value:.2f}"

    return f"Unknown tool: {name}"
