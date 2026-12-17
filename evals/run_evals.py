import asyncio
import json
from pathlib import Path

import httpx

dataset_filepath = Path(__file__).parent / "dataset.json"

CONFIG = {"base_url": "http://127.0.0.1:8000", "timeout": 60.0}


def calculate_percentage(total_expected: int, total_received: int) -> float:
    return (total_received * 100) / total_expected


def calculate_mean(dataset_size: int, percentage_sum: float) -> float:
    return percentage_sum / dataset_size


async def main():

    with dataset_filepath.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    async with httpx.AsyncClient(
        base_url=CONFIG["base_url"], timeout=CONFIG["timeout"]
    ) as client:
        percentage_sum = 0

        for eval_item in dataset:
            question, expected_keywords = (
                eval_item["question"],
                eval_item["expected_keywords"],
            )
            response = await client.post("/ask/rag", json={"question": question})

            data = response.json()

            total_expected = len(expected_keywords)
            if total_expected == 0:
                continue

            total_received = sum(
                1 for k in expected_keywords if k.lower() in data["answer"]
            )

            percentage = calculate_percentage(total_expected, total_received)
            print(f"Checking question: {question}")
            print(f"Response: {data['answer']}")
            print(f"Expected keywords: {expected_keywords}")
            print(f"Response contains {percentage:.2f}% of the expected keywords\n")

            percentage_sum += percentage

        mean = calculate_mean(dataset_size=len(dataset), percentage_sum=percentage_sum)
        print(f"Mean {mean:.2f}%")


asyncio.run(main())
