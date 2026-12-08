"""Pure ICAO 9303 TD3 MRZ structure and check-digit validation helpers."""

import calendar


MRZ_ALLOWED = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
WEIGHTS = (7, 3, 1)
CHECKS = {
    "passport_number": (0, 9, 9),
    "date_of_birth": (13, 19, 19),
    "date_of_expiry": (21, 27, 27),
    "optional_data": (28, 42, 42),
    "composite": (None, None, 43),
}


def character_value(character: str) -> int:
    """Return the ICAO numeric value for one allowed MRZ character."""
    if character.isdigit():
        return int(character)
    if "A" <= character <= "Z":
        return ord(character) - ord("A") + 10
    if character == "<":
        return 0
    raise ValueError(f"Invalid ICAO MRZ character: {character!r}")


def check_digit(data: str) -> str:
    """Calculate the ICAO 9303 7-3-1 weighted check digit for MRZ data."""
    return str(
        sum(
            character_value(character) * WEIGHTS[index % 3]
            for index, character in enumerate(data)
        )
        % 10
    )


def is_date_format_valid(value: str) -> bool:
    """Validate a six-character, century-agnostic TD3 YYMMDD date field."""
    if len(value) != 6 or not value.isdigit():
        return False
    year, month, day = int(value[:2]), int(value[2:4]), int(value[4:])
    if not 1 <= month <= 12:
        return False
    return any(
        1 <= day <= calendar.monthrange(century + year, month)[1]
        for century in (1900, 2000)
    )


def structural_failures(line0: str | None, line1: str | None) -> list[str]:
    """Return TD3 line-count, length, character, and field-format failures."""
    failures = []
    if line0 is None or line1 is None:
        return ["line_count"]
    for label, line in (("line0", line0), ("line1", line1)):
        if len(line) != 44:
            failures.append(f"{label}_length")
        invalid = sorted(set(line) - MRZ_ALLOWED)
        if invalid:
            failures.append(f"{label}_invalid_characters")
    if len(line0) == 44:
        if not all(character.isalnum() or character == "<" for character in line0[:2]):
            failures.append("document_code_format")
        if not line0[2:5].isalpha() or not line0[2:5].isupper():
            failures.append("issuing_state_format")
        if not all(character.isalpha() or character == "<" for character in line0[5:]):
            failures.append("name_field_format")
    if len(line1) == 44:
        if not all(character.isalnum() or character == "<" for character in line1[:9]):
            failures.append("passport_number_format")
        if not line1[9].isdigit():
            failures.append("passport_number_check_digit_format")
        if not line1[10:13].isalpha() or not line1[10:13].isupper():
            failures.append("nationality_format")
        if not is_date_format_valid(line1[13:19]):
            failures.append("date_of_birth_format")
        if not line1[19].isdigit():
            failures.append("date_of_birth_check_digit_format")
        if line1[20] not in "MF<":
            failures.append("sex_format")
        if not is_date_format_valid(line1[21:27]):
            failures.append("date_of_expiry_format")
        if not line1[27].isdigit():
            failures.append("date_of_expiry_check_digit_format")
        if not all(character.isalnum() or character == "<" for character in line1[28:42]):
            failures.append("optional_data_format")
        if not line1[42].isdigit():
            failures.append("optional_data_check_digit_format")
        if not line1[43].isdigit():
            failures.append("composite_check_digit_format")
    return failures


def check_data(line: str, check_name: str) -> str:
    """Return the TD3 source characters protected by one named check digit."""
    if check_name == "composite":
        return line[0:10] + line[13:20] + line[21:43]
    start, end, _ = CHECKS[check_name]
    return line[start:end]


def validate_checks(line1: str | None) -> dict:
    """Return individual TD3 line-2 ICAO check-digit validation facts."""
    results = {}
    if line1 is None or len(line1) != 44:
        return {
            name: {
                "evaluated": False,
                "valid": False,
                "reason": "invalid_length",
            }
            for name in CHECKS
        }
    for name, (_, _, digit_position) in CHECKS.items():
        data = check_data(line1, name)
        expected = line1[digit_position]
        try:
            calculated = check_digit(data)
        except ValueError:
            results[name] = {
                "evaluated": False,
                "valid": False,
                "reason": "invalid_character",
                "expected_check_digit": expected,
            }
            continue
        results[name] = {
            "evaluated": expected.isdigit(),
            "valid": expected.isdigit() and calculated == expected,
            "calculated_check_digit": calculated,
            "expected_check_digit": expected,
        }
    return results
