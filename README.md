# AI Financial Assistant

An AI-powered assistant that answers questions about investment concepts (fixed income, stocks, FIIs, diversification, Tesouro Direto, etc.) using RAG and an agent with tool calling. It runs entirely on local infrastructure with Ollama, uses guardrails to block personalized financial advice, and includes automated evals (keyword matching + LLM-as-a-judge).

## How it works

1. Financial education documents are stored as vector embeddings in PostgreSQL (pgvector)
2. **RAG mode:** generates an embedding for the question, finds the most similar documents, and sends them as context to the LLM
3. **Agent mode:** the LLM autonomously decides which tools to call (search documents) in a loop until it can answer the question
4. **Guardrails:** input validation blocks prompt injection and personal advice requests; output validation filters personalized recommendations
5. **Evals:** automated evaluation with keyword matching and LLM-as-a-judge against a test dataset
6. All requests are logged and tracked with Prometheus metrics

## Stack

- **Python 3.13** with FastAPI
- **Ollama** (local LLM) — llama3.2 for chat, nomic-embed-text for embeddings
- **PostgreSQL + pgvector** for vector similarity search
- **Prometheus** metrics via prometheus-client
- **httpx** for async HTTP calls
- **asyncpg** for async database access

## Getting started

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (package manager)
- [Ollama](https://ollama.com/) with models pulled:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```
- Docker and Docker Compose (for PostgreSQL + pgvector)

### Setup

```bash
# Clone the repository
git clone https://github.com/fernando1704/ai-financial-assistant.git
cd ai-financial-assistant

# Install dependencies
uv sync

# Start the database
docker compose up -d

# Initialize the database schema
uv run python -m ai_financial_assistant.scripts.init_db

# Seed financial education documents
uv run python -m ai_financial_assistant.scripts.seed_documents

# Copy and configure environment variables
cp .env.example .env

# Start the development server
fastapi dev src/ai_financial_assistant/main.py
```

### Running evals

```bash
# Keyword matching eval
uv run python evals/run_evals.py

# LLM-as-a-judge eval
uv run python evals/run_evals_llm_as_judge.py
```

## API endpoints

| Method | Endpoint         | Description                                      |
|--------|------------------|--------------------------------------------------|
| GET    | `/health`        | Health check (checks Ollama connectivity)        |
| POST   | `/ask/rag`       | Answer a question using RAG                      |
| POST   | `/ask/rag/stream`| Answer a question using RAG (streaming response) |
| POST   | `/ask/agent`     | Answer a question using the agent with tools     |
| GET    | `/metrics`       | Prometheus metrics                               |

## Status

Core features complete: RAG pipeline, agent with tool calling, input/output guardrails, automated evals (keyword matching + LLM-as-a-judge), and observability (logging + Prometheus).
