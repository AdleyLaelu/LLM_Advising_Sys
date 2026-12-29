import re
from typing import Literal

PROGRAM_KEYS = [
    r"prereq|prerequisite|core|area\s*[FGH]|elective|remaining|audit|requirements|ctw|plan next term",
]
COLLEGE_KEYS = [
    r"double[-\s]?count|transfer|bridge|cross[-\s]?program|from\s+BSCS\s+to|to\s+BBA|equivalen|count.*twice",
]

def route(query: str) -> Literal["PROGRAM","COLLEGE","UNKNOWN"]:
    q = query.lower()
    if any(re.search(p, q) for p in COLLEGE_KEYS):
        return "COLLEGE"
    if any(re.search(p, q) for p in PROGRAM_KEYS):
        return "PROGRAM"
    return "PROGRAM"  # default to Program Agent for safety
