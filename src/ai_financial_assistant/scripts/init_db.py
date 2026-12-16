import asyncio

import asyncpg


async def main():
    conn = await asyncpg.connect(
        "postgresql://assistant:assistant@localhost:5432/ai_financial_assistant"
    )

    await conn.execute("""
        CREATE EXTENSION IF NOT EXISTS vector;
        DROP TABLE IF EXISTS documents;
        CREATE TABLE IF NOT EXISTS documents (
                        id SERIAL PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding VECTOR(768),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
    """)

    print("Table created")
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
