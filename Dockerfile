FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

COPY ./src ./src

RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "fastapi", "run", "src/ai_financial_assistant/main.py", "--host", "0.0.0.0", "--port", "8000"]