import asyncio
from pathlib import Path

import asyncpg
import httpx
import pymupdf

project_root = Path(__file__).resolve().parent.parent.parent.parent
docs_filepath = project_root / "docs"


CONFIG = {
    "chunk_size": 500,
    "overlap_size": 100,
    "timeout": 60.0,
    "ollama_base_url": "http://localhost:11434",
    "ollama_embed_model": "nomic-embed-text",
    "database_url": (
        "postgresql://assistant:assistant@localhost:5432/ai_financial_assistant"
    ),
}


def clean_text(text: str) -> str:
    cleaned_text = ""

    for line in text.split("\n"):
        if len(line.split()) > 2:
            cleaned_text += line + "\n"

    return cleaned_text


async def embed(texts: list[str]) -> list[list[float]]:
    async with httpx.AsyncClient(
        base_url=CONFIG["ollama_base_url"], timeout=CONFIG["timeout"]
    ) as client:
        response = await client.post(
            "/api/embed", json={"model": CONFIG["ollama_embed_model"], "input": texts}
        )

        response.raise_for_status()
        data = response.json()

        return data["embeddings"]


async def insert_database(contents: list[str], embeddings: list[str], source: str):
    conn = await asyncpg.connect(CONFIG["database_url"])

    for content, embedding in zip(contents, embeddings, strict=False):
        await conn.execute(
            "INSERT INTO documents (content, embedding, source) VALUES ($1, $2, $3)",
            content,
            str(embedding),
            source,
        )

    await conn.close()


def calculate_start_index(end_index: int, text: str) -> int:
    index = end_index - CONFIG["overlap_size"]

    # search previous blank space
    while index >= 0 and text[index] != " ":
        index -= 1

    return index


def calculate_end_index(start_index: int, text: str) -> int:

    index = start_index + CONFIG["chunk_size"]

    # search next blank space
    while index < len(text) and text[index] != " ":
        index += 1

    return index


# extract chunks and return the remaining text
def extract_chunks(text: str) -> tuple[list[str], str]:

    remaining_text = ""
    texts_to_embed = []

    start_index = 0
    end_index = CONFIG["chunk_size"]

    while end_index < len(text):
        texts_to_embed.append(text[start_index:end_index])

        start_index = calculate_start_index(end_index=end_index, text=text)
        end_index = calculate_end_index(start_index=start_index, text=text)

    if start_index == 0:
        remaining_text = text[start_index : len(text)]
    else:
        remaining_text = text[start_index + CONFIG["overlap_size"] : len(text)]

    return texts_to_embed, remaining_text


async def main():

    for file in docs_filepath.glob("*.pdf"):
        with pymupdf.open(file) as doc:
            remaining_text = ""
            for page in doc:
                text = remaining_text + clean_text(page.get_text())
                texts_to_embed, remaining_text = extract_chunks(text=text)

                if texts_to_embed:
                    embeddings = await embed(texts=texts_to_embed)
                    await insert_database(texts_to_embed, embeddings, file.name)

            if remaining_text:
                remaining_embedded = await embed(texts=[remaining_text])
                await insert_database([remaining_text], remaining_embedded, file.name)


asyncio.run(main())
