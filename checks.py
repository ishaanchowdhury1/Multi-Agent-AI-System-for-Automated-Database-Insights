"""
Small pure functions that check what an agent produced. No model calls here, so they
are easy to test.
"""

import re
from typing import Dict, List

_ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*\u2022])\s+(.*\S)\s*$")
_LEADING_BOLD = re.compile(r"^\s*\*\*(?=\d)")
MIN_QUESTION_CHARS = 12


def extract_questions(text: str) -> List[str]:
    """
    Pull the questions out of the analyst's answer: numbered or bulleted lines.
    Duplicates and very short lines are dropped.
    """
    seen, questions = set(), []
    for line in (text or "").splitlines():
        line = _LEADING_BOLD.sub("", line).replace("**", "")
        match = _ITEM.match(line)
        if not match:
            continue
        item = match.group(1).strip().strip("_ ").strip()
        if len(item) < MIN_QUESTION_CHARS:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        questions.append(item)
    return questions


def findings_from_queries(queries: List[Dict], max_queries: int = 12, max_chars: int = 3000) -> str:
    """
    Build a plain-text summary of the successful SQL queries and their results. Used when
    the expert agent fails to write a final answer, so the work it did is not thrown away.
    """
    ok = [q for q in queries if q.get("ok")][:max_queries]
    parts = []
    for number, q in enumerate(ok, 1):
        result_lines = q.get("text", "").splitlines()[:8]
        parts.append(f"Query {number}: {q.get('sql', '')}\nResult:\n" + "\n".join(result_lines))
    text = "\n\n".join(parts)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def recent_errors(queries: List[Dict], limit: int = 3) -> List[str]:
    """The last few distinct SQL error messages, for telling the expert what went wrong."""
    errors = []
    for q in reversed(queries):
        if not q.get("ok") and q.get("error") and q["error"] not in errors:
            errors.append(q["error"])
        if len(errors) == limit:
            break
    return errors
