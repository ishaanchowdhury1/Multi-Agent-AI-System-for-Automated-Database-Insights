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


def test_run_without_a_key_shows_a_message():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("API key" in e.value for e in at.error)
