from fastapi import FastAPI

app = FastAPI("AI Financial Assistant")


@app.get("/health")
async def health() -> str:

    return "OK"
