"""Conservative, non-corrective normalization for extracted MRZ text."""


def normalize_conservative(text: str) -> str:
    """Remove whitespace, uppercase text, and normalize MRZ filler punctuation.

    This intentionally does not resolve visually ambiguous characters such as
    ``O``/``0`` or ``I``/``1``. Those characters remain exactly as extracted.
    """
    text = "".join(character for character in text if not character.isspace()).upper()
    return text.replace("=", "<").replace("-", "<")
