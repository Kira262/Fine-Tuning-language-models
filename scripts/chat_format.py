"""Shared chat formatting for train / infer / eval.

Tiny instruct models follow a short, locked prompt better than a long
system message. Language is a prefix so one checkpoint can do both
Gujarati and Hindi:

    User: Gujarati: these are the products
    Assistant: Aa badha products che
"""

LANGUAGE_LABELS = {
    "gujarati": "Gujarati",
    "hindi": "Hindi",
}

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


def user_prompt(language: str, english: str) -> str:
    language = language.strip().lower()
    if language not in LANGUAGE_LABELS:
        raise ValueError(f"language must be one of {list(LANGUAGE_LABELS)}, got {language!r}")
    return f"{LANGUAGE_LABELS[language]}: {english.strip()}"


def to_messages(language: str, english: str, romanised: str | None = None) -> list[dict[str, str]]:
    messages = [{"role": "user", "content": user_prompt(language, english)}]
    if romanised is not None:
        messages.append({"role": "assistant", "content": romanised.strip()})
    return messages
