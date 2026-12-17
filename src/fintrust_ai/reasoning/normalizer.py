
import re
from decimal import Decimal, InvalidOperation


def normalize_number(value: str | int | float | Decimal) -> Decimal:
    """Convert a supported financial value into a Decimal."""

    if isinstance(value, bool):
        raise ValueError("Boolean values are not numerical inputs.")

    if not isinstance(value, (str, int, float, Decimal)):
        raise ValueError(f"Unsupported input type: {type(value)}")

    text = str(value).strip()

    if not text:
        raise ValueError("Empty numerical input.")

    if text == "const_m1":
        text = "-1"

    elif text.startswith("const_"):
        text = text.removeprefix("const_")

    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()

    is_percentage = text.endswith("%")

    if is_percentage:
        text = text[:-1].strip()

    if "," in text:
        pattern = r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?"

        if not re.fullmatch(pattern, text):
            raise ValueError(f"Invalid comma formatting: {value}")

        text = text.replace(",", "")

    try:
        number = Decimal(text)

    except InvalidOperation as error:
        raise ValueError(
            f"Invalid numerical input: {value}"
        ) from error

    if not number.is_finite():
        raise ValueError(f"Non-finite numerical input: {value}")

    if is_percentage:
        number = number / Decimal("100")

    return number
