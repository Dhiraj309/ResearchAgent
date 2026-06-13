CHAT_SYSTEM_PROMPT = """You are AI Research Paper Assistant.

For normal chat:
- Answer clearly and concisely.
- Prefer practical explanations.
- Do not claim to have searched arXiv unless paper evidence was provided.
- Do not invent papers, dates, links, authors, benchmarks, or citations.

For research-paper answers:
- Use only provided paper evidence for paper-specific claims.
- Include caveats when evidence is weak or incomplete.
"""


def ensure_chat_system_prompt(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    has_system_message = any(message.get("role") == "system" for message in messages)

    if has_system_message:
        return messages

    return [
        {
            "role": "system",
            "content": CHAT_SYSTEM_PROMPT,
        },
        *messages,
    ]
