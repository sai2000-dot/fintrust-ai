import pytest

from fintrust_ai.retrieval.tokenizer import tokenize


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Revenue", ["revenue"]),
        ("REVENUE", ["revenue"]),
        ("25%", ["25%"]),
        ("25 %", ["25%"]),
        ("-2.5%", ["-2.5%"]),
        ("$3.8 million", ["3.8", "million"]),
        ("1,250,000", ["1250000"]),
        ("1,250.75", ["1250.75"]),
        ("Form 10-K", ["form", "10-k"]),
        ("LIBOR", ["libor"]),
        ("2024", ["2024"]),
        ("Revenue, profit!", ["revenue", "profit"]),
        ("revenue revenue", ["revenue", "revenue"]),
        ("", []),
        ("...", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected
