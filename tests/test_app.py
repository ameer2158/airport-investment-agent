from pathlib import Path

import pytest

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "snapshot" / "manifest.json"
pytestmark = pytest.mark.skipif(not SNAPSHOT.exists(), reason="snapshot not built")


def test_example_question_answers_in_the_chat(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=90)
    app.run()
    assert not app.exception
    app.button(key="example_0").click().run()
    assert not app.exception
    text = " ".join(block.value for block in app.markdown)
    assert "score" in text.lower() or "eligible" in text.lower() or "screen" in text.lower()
    assert "profit" in text.lower() or "relative screening" in text.lower()
    app.chat_input[0].set_value("How do delays at Los Angeles and John Wayne compare?").run()
    assert not app.exception
    followed = " ".join(block.value for block in app.markdown)
    assert "LAX" in followed and "SNA" in followed
    app.chat_input[0].set_value("What if we target 120% utilization at SFO?").run()
    assert not app.exception
    rejected = " ".join(block.value for block in app.markdown)
    assert "120" in rejected and "cannot be used" in rejected
