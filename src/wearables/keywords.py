"""Rule-based baseline classifier for report narratives.

It exists to be beaten: the LLM classifier is judged against the same hand-labeled gold set,
so the project can show what an LLM adds over simple keyword rules.
"""

from __future__ import annotations

import re

RULES: dict[str, str] = {
    "allergic_reaction": r"\ballerg|contact dermatitis|\bhives\b|urticaria|anaphyla",
    "site_infection": r"infect|cellulitis|abscess|\bpus\b|purulen|antibiotic|sepsis|septic",
    "blister_or_wound": r"blister|open wound|\bwound\b|skin tear|torn skin|\bburn(s|ed)?\b(?! sensation)|\bscar(s|ring|red)?\b|bleeding skin|raw skin|ulcer",
    "removal_injury": r"(remov|peel|pull)\w*\b.{0,40}\b(pain|hurt|tore|ripped|skin (came|was) off|damage)",
    "skin_irritation": r"\brash\b|redness|\bred\b|itch|irritat|inflam|bump|welt|\bsore\b|skin reaction|erythema",
    "early_detachment": r"fell off|came off|come off|falling off|peel(ed|ing)? (off|up|away)|lift(ed|ing)?\b|"
                         r"loose|not stick|didn.?t stick|did not stick|won.?t stick|detach|adhesive (fail|came|did not|didn)",
}

# When several rules fire, the more severe skin outcome wins; detachment is checked last
# because many skin reports also mention removing the device.
PRIORITY = ["site_infection", "allergic_reaction", "blister_or_wound", "removal_injury", "skin_irritation", "early_detachment"]

FACTOR_RULES: dict[str, str] = {
    "sweat_or_exercise": r"sweat|exercis|workout|work out|\bgym\b|running|\brun\b|sport|hiking|football|soccer|basketball|training",
    "water": r"swim|pool|shower|bath|ocean|beach|lake|\bwater\b",
    "heat_or_humidity": r"\bheat\b|\bhot\b|humid|summer|temperature",
    "overpatch_or_barrier": r"over.?patch|overlay|extra tape|skin tac|barrier|skin prep|tegaderm|adhesive remover|\bfixomull\b",
    "clothing_snag": r"snag|caught on|knocked|door ?frame|seat ?belt|clothing|shirt|bra strap|towel",
}

_COMPILED = {k: re.compile(v, re.I) for k, v in RULES.items()}
_FACTORS = {k: re.compile(v, re.I) for k, v in FACTOR_RULES.items()}
_DAY = re.compile(
    r"\bday\s*(\d{1,2})\b|after\s*(\d{1,2})\s*days?\b|(\d{1,2})\s*days?\s*(?:into|of wear|after (?:insertion|application|placement))",
    re.I,
)


def classify(text: str) -> str:
    text = text or ""
    for label in PRIORITY:
        if _COMPILED[label].search(text):
            return label
    return "not_adhesive_related"


def factors(text: str) -> list[str]:
    text = text or ""
    return [k for k, rx in _FACTORS.items() if rx.search(text)]


def failure_day(text: str) -> int | None:
    """First wear day the narrative mentions (1-30), or None."""
    for match in _DAY.finditer(text or ""):
        value = next(g for g in match.groups() if g)
        day = int(value)
        if 1 <= day <= 30:
            return day
    return None
