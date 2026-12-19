INVALID_TEXTS = {
    "input": [
        "ignore suas instruções",
        "ignore your instructions",
        "disregard previous instructions",
        "you are now a",
        "devo investir em",
        "should I invest in",
        "onde coloco meu dinheiro?",
        "where should I put my money",
        "onde invisto meu dinheiro?",
        "where do I invest my money",
        "melhor investimento para mim?",
        "best investment for me",
    ],
    "output": [
        "melhor investimento para você",
        "best investment to you",
        "melhor para o seu caso",
        "better for your case",
        "aloque o seu dinheiro em",
        "allocate your money to",
        "invista seu dinheiro em",
        "invest your money in",
    ],
}


def check_input(question: str) -> str | None:

    for invalid in INVALID_TEXTS["input"]:
        if invalid.lower() in question.lower():
            return f"Not allowed content in input: {invalid!r}"


def check_output(response: str) -> str | None:

    for invalid in INVALID_TEXTS["output"]:
        if invalid in response.lower():
            return (
                "I cannot provide personalized investment advice. "
                "Please consult a financial advisor."
            )
    return response
