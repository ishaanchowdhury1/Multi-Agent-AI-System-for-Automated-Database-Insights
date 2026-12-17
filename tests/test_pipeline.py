import hashlib
import os

import pytest

import agents
import db
from agents import Settings, build_pipeline, run_pipeline
from fake_llm import GOOD_SQL, SUMMARY, ScriptedLLM, call, happy_scripts, questions, say


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("pipe") / "demo.db")
    db.build_demo_db(path)
    return path


@pytest.fixture()
def handle(db_path):
    h = db.ReadOnlyDB(db_path)
    yield h
    h.close()


def run(llm, handle, **settings):
    pipeline = build_pipeline(llm=llm, db=handle, settings=Settings(**settings))
    events = list(run_pipeline(pipeline, "Summarise my shop data."))
    messages = [m for _, ms in events for m in ms]
    return pipeline, [node for node, _ in events], [str(m.content) for m in messages]


def cleanup(pipeline):
    for path in pipeline.log.pdf_paths:
        if os.path.exists(path):
            os.remove(path)


def test_happy_path_runs_three_agents_in_order_and_makes_a_pdf(handle):
    llm = ScriptedLLM(happy_scripts())
    pipeline, nodes, texts = run(llm, handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert len(pipeline.log.pdf_paths) == 1 and os.path.exists(pipeline.log.pdf_paths[0])
        assert open(pipeline.log.pdf_paths[0], "rb").read(4) == b"%PDF"
        assert sum(1 for q in pipeline.log.queries if q["ok"]) == 3
        assert not any(t.startswith("Check:") for t in texts)
        assert any(t.endswith(".pdf") and "/tmp/" in t for t in texts)
    finally:
        cleanup(pipeline)


def test_no_language_model_decides_the_routing(handle):
    # The fake has no with_structured_output, so any supervisor call would raise.
    assert not hasattr(ScriptedLLM({}), "with_structured_output")
    llm = ScriptedLLM(happy_scripts())
    pipeline, nodes, _ = run(llm, handle)
    cleanup(pipeline)
    assert llm.calls["analyst"] == 2 and llm.calls["expert"] == 4 and llm.calls["reviewer"] == 2


def test_analyst_with_too_few_questions_is_asked_again(handle):
    scripts = happy_scripts()
    scripts["analyst"] = [say(questions(4)), say(questions(11))]
    llm = ScriptedLLM(scripts)
    pipeline, nodes, texts = run(llm, handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert llm.calls["analyst"] == 2
        assert any("gave 4 questions" in t and "Asking again" in t for t in texts)
        assert any("at least 10" in part for part in llm.inputs["analyst"][1])
    finally:
        cleanup(pipeline)


def test_analyst_that_never_gives_enough_continues_with_a_warning(handle):
    scripts = happy_scripts()
    scripts["analyst"] = [say(questions(5))]
    pipeline, nodes, texts = run(ScriptedLLM(scripts), handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert any("Continued with 5 questions" in t for t in texts)
    finally:
        cleanup(pipeline)


def test_analyst_with_no_questions_stops_the_run_cleanly(handle):
    scripts = happy_scripts()
    scripts["analyst"] = [say("I cannot think of any questions.")]
    llm = ScriptedLLM(scripts)
    pipeline, nodes, texts = run(llm, handle)
    assert nodes == ["analyst"]
    assert llm.calls["expert"] == 0 and llm.calls["reviewer"] == 0
    assert any("run was stopped" in t for t in texts)
    assert pipeline.log.pdf_paths == []


def test_expert_recovers_from_a_sql_error(handle):
    scripts = happy_scripts()
    scripts["expert"] = [call("execute_sql", query="SELECT nonexistent FROM orders"),
                         call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                         call("execute_sql", query=GOOD_SQL[2]), say("1. Done.")]
    pipeline, nodes, _ = run(ScriptedLLM(scripts), handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        outcomes = [q["ok"] for q in pipeline.log.queries]
        assert outcomes == [False, True, True, True]
        assert "no such column" in pipeline.log.queries[0]["error"]
    finally:
        cleanup(pipeline)


def test_expert_is_asked_again_with_the_sql_errors(handle):
    scripts = happy_scripts()
    scripts["expert"] = [call("execute_sql", query="SELECT oops FROM orders"), say("I could not do it."),
                         call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                         call("execute_sql", query=GOOD_SQL[2]), say("1. Done.")]
    llm = ScriptedLLM(scripts)
    pipeline, nodes, texts = run(llm, handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert any("Asking again" in t for t in texts)
        retry_prompt = " ".join(llm.inputs["expert"][2])
        assert "Recent SQL errors" in retry_prompt and "oops" in retry_prompt
    finally:
        cleanup(pipeline)


def test_expert_that_never_runs_a_good_query_stops_the_run(handle):
    scripts = happy_scripts()
    scripts["expert"] = [call("execute_sql", query="SELECT oops FROM orders"), say("Sorry.")]
    llm = ScriptedLLM(scripts)
    pipeline, nodes, texts = run(llm, handle)
    assert nodes == ["analyst", "expert"]
    assert llm.calls["reviewer"] == 0
    assert any("none of the expert's SQL queries worked" in t for t in texts)


def test_destructive_sql_from_the_model_is_refused_and_the_database_is_unchanged(db_path):
    before = hashlib.sha256(open(db_path, "rb").read()).hexdigest()
    scripts = happy_scripts()
    scripts["expert"] = [call("execute_sql", query="DROP TABLE orders"),
                         call("execute_sql", query="DELETE FROM customers"),
                         call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                         call("execute_sql", query=GOOD_SQL[2]), say("1. Done.")]
    handle = db.ReadOnlyDB(db_path)
    pipeline, nodes, texts = run(ScriptedLLM(scripts), handle)
    try:
        assert [q["ok"] for q in pipeline.log.queries][:2] == [False, False]
        assert any("Only read-only SELECT" in t for t in texts)
        assert hashlib.sha256(open(db_path, "rb").read()).hexdigest() == before
        assert handle.query("SELECT COUNT(*) FROM orders").rows == [(1500,)]
    finally:
        handle.close()
        cleanup(pipeline)


def test_sql_budget_stops_a_looping_expert_and_the_run_continues(handle):
    scripts = happy_scripts()
    scripts["expert"] = [call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                         call("execute_sql", query=GOOD_SQL[2]), call("execute_sql", query=GOOD_SQL[3]),
                         call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                         say("1. Done.")]
    pipeline, nodes, texts = run(ScriptedLLM(scripts), handle, sql_budget=4)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert len(pipeline.log.queries) == 4
        assert any("query limit" in t for t in texts)
    finally:
        cleanup(pipeline)


def test_expert_that_runs_out_of_steps_still_passes_on_its_sql_results(handle):
    scripts = happy_scripts()
    scripts["expert"] = [call("execute_sql", query=GOOD_SQL[0]), call("execute_sql", query=GOOD_SQL[1]),
                         call("execute_sql", query=GOOD_SQL[2]), call("execute_sql", query=GOOD_SQL[3])]  # never answers
    llm = ScriptedLLM(scripts)
    pipeline, nodes, texts = run(llm, handle, expert_steps=7, expert_attempts=1)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert any("raw SQL results were passed on" in t for t in texts)
        assert any("Query 1: SELECT channel" in part for part in llm.inputs["reviewer"][0])
    finally:
        cleanup(pipeline)


def test_reviewer_that_skips_the_pdf_tool_gets_a_fallback_pdf(handle):
    scripts = happy_scripts()
    scripts["reviewer"] = [say(SUMMARY)]
    llm = ScriptedLLM(scripts)
    pipeline, nodes, texts = run(llm, handle)
    try:
        assert nodes == ["analyst", "expert", "reviewer"]
        assert llm.calls["reviewer"] == 2
        assert len(pipeline.log.pdf_paths) == 1 and os.path.exists(pipeline.log.pdf_paths[0])
        assert any("built directly" in t for t in texts)
        assert any(t.endswith(".pdf") for t in texts)
    finally:
        cleanup(pipeline)


def test_each_run_gets_its_own_pdf_and_log(handle):
    p1, _, _ = run(ScriptedLLM(happy_scripts()), handle)
    p2, _, _ = run(ScriptedLLM(happy_scripts()), handle)
    try:
        assert p1.log is not p2.log
        assert p1.log.pdf_paths[0] != p2.log.pdf_paths[0]
        assert os.path.exists(p1.log.pdf_paths[0]) and os.path.exists(p2.log.pdf_paths[0])
    finally:
        cleanup(p1)
        cleanup(p2)


def test_api_errors_are_not_swallowed(handle):
    class AuthenticationError(Exception):
        pass

    def boom(messages):
        raise AuthenticationError("bad key")

    scripts = happy_scripts()
    scripts["analyst"] = [boom]
    with pytest.raises(AuthenticationError):
        run(ScriptedLLM(scripts), handle)


def test_missing_database_is_a_clear_error():
    agents.set_connection(None)
    with pytest.raises(ValueError, match="No database"):
        build_pipeline(llm=ScriptedLLM(happy_scripts()))


def test_real_model_object_is_built_with_timeout_and_retries():
    pipeline = build_pipeline(openai_api_key="sk-test-not-real", db=db.ReadOnlyDB(db.ensure_demo_db(
        os.path.join(os.path.dirname(db.DEFAULT_DB_PATH), "pipeline_check.db"))))
    assert pipeline.settings.request_timeout == 60 and pipeline.settings.model_retries == 2


def test_whole_app_runs_end_to_end_with_the_fake_model(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    llm = ScriptedLLM(happy_scripts())
    monkeypatch.setattr(agents, "ChatOpenAI", lambda **kwargs: llm)
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Live (your OpenAI key, GPT-4o-mini)").run()
    at.sidebar.text_input[0].set_value("sk-fake").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("PDF report generated" in s.value for s in at.success)
    assert llm.calls["analyst"] == 2
