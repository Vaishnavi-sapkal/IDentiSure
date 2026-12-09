"""Pure MRZ line-selection rules for preprocessing candidates."""

from collections.abc import Mapping, Sequence
from typing import Any


def select_lines(
    candidates: Mapping[str, Mapping[str, Any]], order: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Select each TD3 line from its first qualifying detected candidate.

    The two lines are deliberately selected independently. Candidates with no
    PassportEye detection are skipped, and iteration stops once both lines are
    qualified. This function does not run OCR or access files.
    """
    selection = {
        "line0": {"text": "", "source_variant": None, "qualified": False},
        "line1": {"text": "", "source_variant": None, "qualified": False},
    }
    for name in order:
        candidate = candidates.get(name)
        if not candidate or not candidate.get("detected"):
            continue
        if not selection["line0"]["qualified"] and candidate.get("line0_qualifies"):
            selection["line0"] = {
                "text": candidate.get("line0") or "",
                "source_variant": name,
                "qualified": True,
            }
        if not selection["line1"]["qualified"] and candidate.get("line1_qualifies"):
            selection["line1"] = {
                "text": candidate.get("line1") or "",
                "source_variant": name,
                "qualified": True,
            }
        if selection["line0"]["qualified"] and selection["line1"]["qualified"]:
            break
    return selection
