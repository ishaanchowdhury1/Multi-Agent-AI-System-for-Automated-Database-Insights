from checks import extract_questions, findings_from_queries, recent_errors


def test_extracts_numbered_questions():
    text = "Here you go:\n1. Which channel has the most orders?\n2) How many customers never ordered?\nThanks!"
    assert extract_questions(text) == ["Which channel has the most orders?", "How many customers never ordered?"]


def test_extracts_bulleted_and_bold_questions():
    text = "- What is the average order value per month?\n* Which products sell the most units?\n**1. Which city has most customers?**"
    assert len(extract_questions(text)) == 3


def test_ignores_short_lines_headers_and_duplicates():
    text = "# Questions\n1. Why?\n2. Which channel has the most orders?\n3. Which channel has the most orders?"
    assert extract_questions(text) == ["Which channel has the most orders?"]


def test_empty_or_none_gives_no_questions():
    assert extract_questions("") == [] and extract_questions(None) == []


def test_findings_use_only_successful_queries_and_are_capped():
    queries = [{"ok": True, "sql": "SELECT 1", "text": "a\n1"},
               {"ok": False, "sql": "SELECT x", "text": "Error: no such column", "error": "no such column"},
               {"ok": True, "sql": "SELECT 2", "text": "b\n2"}]
    text = findings_from_queries(queries)
    assert "SELECT 1" in text and "SELECT 2" in text and "SELECT x" not in text
    assert len(findings_from_queries([{"ok": True, "sql": "S", "text": "row\n" * 5000}], max_chars=200)) <= 200


def test_recent_errors_are_distinct_and_newest_first():
    queries = [{"ok": False, "error": "e1"}, {"ok": True}, {"ok": False, "error": "e2"}, {"ok": False, "error": "e2"}]
    assert recent_errors(queries) == ["e2", "e1"]
