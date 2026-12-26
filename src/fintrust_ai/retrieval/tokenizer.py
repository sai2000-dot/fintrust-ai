import re


TOKEN_PATTERN = re.compile(
    r"\d+-[a-z][a-z0-9]*"
    r"|[+-]?\d+(?:\.\d+)?%?"
    r"|[a-z]+(?:[-'][a-z0-9]+)*"
)


def tokenize(text: str) -> list[str]:
    """Convert financial text into searchable tokens."""

    text = text.lower()

    # Normalize comma-separated numbers.
    text = re.sub(
        r"(?<=\d),(?=\d{3}\b)",
        "",
        text,
    )

    # Normalize spaces before percentage signs.
    text = re.sub(
        r"(\d)\s+%",
        r"\1%",
        text,
    )

    return TOKEN_PATTERN.findall(text)
