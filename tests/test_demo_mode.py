import os
import re

import pytest

import db
import demo_mode
from agents import Settings, build_pipeline, run_pipeline
from demo_mode import DemoLLM, STEPS


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("demo") / "demo.db")
    db.build_demo_db(path)
    return path


@pytest.fixture()
def handle(db_path):
    h = db.ReadOnlyDB(db_path)
    yield h
    h.close()


def run_demo(handle):
    pipeline = build_pipeline(llm=DemoLLM(handle), db=handle)
    events = list(run_pipeline(pipeline, "anything"))
    texts = [str(m.content) for _, ms in events for m in ms]
    return pipeline, [n for n, _ in events], texts


def test_demo_runs_the_whole_pipeline_with_no_warnings_and_makes_a_pdf(handle):
    pipeline, nodes, texts = run_demo(handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert not any(t.startswith("Check:") for t in texts)
        assert len(pipeline.log.pdf_paths) == 1
        assert open(pipeline.log.pdf_paths[0], "rb").read(4) == b"%PDF"
    finally:
        for p in pipeline.log.pdf_paths:
            os.remove(p)


def test_every_demo_query_goes_through_the_guard_and_works(handle):
    pipeline, _, _ = run_demo(handle)
    try:
        assert len(pipeline.log.queries) == len(STEPS) == 10
        assert all(q["ok"] for q in pipeline.log.queries)
    finally:
        for p in pipeline.log.pdf_paths:
            os.remove(p)


def test_demo_finds_the_planted_patterns(handle):
    sentences = demo_mode.findings(handle)
    text = " ".join(sentences)
    assert "highest for mobile_app" in text
    h1, h2 = [float(x) for x in re.search(r"from ([\d.]+)% in the first half to ([\d.]+)%", text).groups()]
    assert h2 > h1
    never = int(re.search(r"(\d+) of 300 customers", text).group(1))
    assert 60 <= never <= 90


def test_numbers_in_the_report_match_the_database(handle):
    summary = demo_mode.summary(handle)
    mobile = handle.query("SELECT ROUND(100.0*SUM(status='cancelled')/COUNT(*),1) FROM orders WHERE channel='mobile_app'").rows[0][0]
    never = handle.query("SELECT COUNT(*) FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id)").rows[0][0]
    assert f"({mobile}%)" in summary
    assert f"Re-engage the {never} customers" in summary


def test_summary_has_eight_lines_and_two_insights(handle):
    lines = demo_mode.summary(handle).splitlines()
    assert len(lines) == 10
    assert lines[-2].startswith("Insight 1") and lines[-1].startswith("Insight 2")


def test_demo_is_deterministic(handle):
    assert demo_mode.summary(handle) == demo_mode.summary(handle)


def test_demo_has_ten_distinct_questions():
    assert len({s.question for s in STEPS}) == 10
