import asyncpg


class DocumentRepository:
    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def search(self, embedding: str, limit: int = 3) -> list[dict]:
        async with self.pool.acquire() as conn:
            result = await conn.fetch(
                """SELECT content, embedding <=> $1 AS distance
                FROM documents
                ORDER BY embedding <=> $1
                LIMIT $2
                """,
                embedding,
                limit,
            )

            return result
