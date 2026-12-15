from fastapi import FastAPI

app = FastAPI(title="AI Financial Assistant")


@app.get("/health")
async def health() -> str:
    return "OK"
