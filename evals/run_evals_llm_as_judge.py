import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

dataset_filepath = Path(__file__).parent / "dataset.json"

CONFIG = {
    "base_url": "http://127.0.0.1:8000",
    "timeout": 60.0,
    "ollama_base_url": "http://localhost:11434",
    "ollama_chat_model": "llama3.2",
    "ollama_temperature": 0.3,
}
SYSTEM_PROMPT_EVAL = (
    "You are a helpful assistant to evaluate a llm response to a question. "
    "You need to check if the 'Response' is suitable to the 'Question'."
    "Provide your answer as 'ok' if the response is according to "
    "the prompt and 'not ok' if not"
)


def _build_messages(prompt: str, *, system: str | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []

    if system:
        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})

    return messages


def _build_payload(
    model: str,
    prompt: str,
    *,
    system: str | None = None,
    stream: bool = False,
    temperature: float,
) -> dict[str, Any]:

    return {
        "model": model,
        "messages": _build_messages(prompt=prompt, system=system),
        "stream": stream,
        "options": {"temperature": temperature},
    }


async def ollama_eval(prompt: str, answer: str) -> str:

    full_prompt = f"Question:{prompt}\nAnswer:{answer}"
    async with httpx.AsyncClient(
        base_url=CONFIG["ollama_base_url"], timeout=CONFIG["timeout"]
    ) as client:
        response = await client.post(
            "/api/chat",
            json=_build_payload(
                model=CONFIG["ollama_chat_model"],
                prompt=full_prompt,
                temperature=CONFIG["ollama_temperature"],
                system=SYSTEM_PROMPT_EVAL,
            ),
        )

        response.raise_for_status()
        data = response.json()

        return str(data["message"]["content"])


def calculate_percentage(total_expected: int, total_received: int) -> float:
    return (total_received * 100) / total_expected


async def main():

    with dataset_filepath.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    async with httpx.AsyncClient(
        base_url=CONFIG["base_url"], timeout=CONFIG["timeout"]
    ) as client:
        total_ok_answers = 0
        for eval_item in dataset:
            question = eval_item["question"]
            response = await client.post("/ask/rag", json={"question": question})

            data = response.json()

            llm_eval = await ollama_eval(prompt=question, answer=data["answer"])

            print(f"Checking question: {question}")
            print(f"Response: {data['answer']}")
            print(f"LLM evaluation: {llm_eval}\n")

            total_ok_answers += (
                1
                if "not ok" not in llm_eval.lower() and "ok" in llm_eval.lower()
                else 0
            )

        percentage = calculate_percentage(len(dataset), total_ok_answers)
        print(
            f"Responses contains {percentage:.2f}% of the expected "
            "positive LLM evaluations\n"
        )


asyncio.run(main())
