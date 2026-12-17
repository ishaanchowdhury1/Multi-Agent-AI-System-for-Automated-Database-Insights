from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts_and_lists_the_new_tables():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    sidebar_text = " ".join(m.value for m in at.sidebar.markdown)
    for table in ("customers", "products", "orders", "order_items"):
        assert table in sidebar_text
    assert "15 sample" not in sidebar_text


def live(at):
    at.sidebar.radio[0].set_value("Live (your OpenAI key, GPT-4o-mini)").run()
    return at


def test_live_mode_without_a_key_shows_a_message():
    at = live(AppTest.from_file(APP, default_timeout=60).run())
    at.button[0].click().run()
    assert not at.exception
    assert any("API key" in e.value for e in at.error)


def test_sidebar_no_longer_says_supervisor():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "Supervisor" not in " ".join(c.value for c in at.sidebar.code)
    assert any("Controller" in c.value for c in at.sidebar.code)


def test_demo_mode_runs_without_a_key_and_shows_the_audit_trail():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.sidebar.text_input
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any("PDF report generated" in s.value for s in at.success)
    assert any("Scripted demo" in i.value for i in at.info)
    assert any("SQL audit trail: 10 queries run, 10 worked" in e.label for e in at.expander)
