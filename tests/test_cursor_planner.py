import pytest

from airport_agent.agent import answer_question
from airport_agent.config import Settings
from airport_agent.cursor_planner import choose_grok_model
from airport_agent.errors import ModelError
from airport_agent.planner import plan_question
from airport_agent.session import SessionMemory
from tests.support import build_store
from pathlib import Path


def _settings(**overrides) -> Settings:
    values = dict(
        base_url="https://example.invalid/v1",
        model="grok-4.7",
        api_key="xai-test",
        snapshot_dir=Path("."),
        provider="cursor",
        cursor_api_key="cursor-test",
        cursor_model="",
    )
    values.update(overrides)
    return Settings(**values)


def test_choose_grok_model_prefers_the_standard_catalog_id():
    assert choose_grok_model(["composer-2.5", "grok-4.5", "grok-4.7", "grok-4.7-fast"]) == "grok-4.7"


def test_choose_grok_model_honors_an_available_grok_override():
    assert choose_grok_model(["grok-4.6", "grok-4.7"], "grok-4.6") == "grok-4.6"


def test_choose_grok_model_does_not_substitute_another_family():
    with pytest.raises(ModelError):
        choose_grok_model(["grok-4.7", "composer-2.5"], "composer-2.5")


def test_cursor_runner_action_is_executed_by_python(monkeypatch):
    monkeypatch.delenv("AIRPORT_AGENT_OFFLINE", raising=False)
    store = build_store()

    def runner(question, memory, store, settings):
        return '{"intent":"long_haul_share","airports":["ANC"],"long_haul_miles":2500}'

    answer = answer_question(
        "Of the flights that left Anchorage, what share covered at least 2,500 miles?",
        SessionMemory(),
        store,
        _settings(),
        cursor_runner=runner,
    )
    assert answer.planner_source == "llm"
    assert answer.provider == "cursor"
    assert answer.used_fallback is False
    assert answer.validated_intent == "long_haul_share"
    assert answer.facts["qualifying"] == 8
    assert answer.facts["eligible"] == 10


def test_cursor_null_content_falls_back_visibly(monkeypatch):
    monkeypatch.delenv("AIRPORT_AGENT_OFFLINE", raising=False)
    store = build_store()

    def runner(*args):
        return None

    answer = answer_question(
        "Of the flights that left Anchorage, what share covered at least 2,500 miles?",
        SessionMemory(),
        store,
        _settings(),
        cursor_runner=runner,
    )
    assert answer.planner_source == "fallback"
    assert answer.used_fallback is True
    assert answer.provider == "cursor"
    assert "deterministic demo" in (answer.model_note or "").lower()
    assert answer.facts["code"] == "ANC"


def test_cursor_timeout_falls_back_without_calling_xai(monkeypatch):
    monkeypatch.delenv("AIRPORT_AGENT_OFFLINE", raising=False)
    store = build_store()

    class Exploding:
        def post(self, *args, **kwargs):
            raise AssertionError("xAI was called from Cursor mode")

        def close(self):
            return None

    def runner(*args):
        raise TimeoutError("timed out")

    answer = answer_question(
        "Of the flights that left Anchorage, what share covered at least 2,500 miles?",
        SessionMemory(),
        store,
        _settings(),
        client=Exploding(),
        cursor_runner=runner,
    )
    assert answer.used_fallback is True
    assert "timed out" in (answer.model_note or "").lower()


def test_missing_cursor_key_stays_on_the_demo():
    plan = plan_question(
        "What about Seattle?",
        SessionMemory(),
        build_store(),
        _settings(cursor_api_key=""),
        cursor_runner=lambda *args: (_ for _ in ()).throw(AssertionError("runner called")),
    )
    assert plan.source == "fallback"
    assert plan.used_fallback is True
    assert "no API key" in (plan.model_note or "")


def test_offline_mode_does_not_call_the_cursor_runner(monkeypatch):
    monkeypatch.setenv("AIRPORT_AGENT_OFFLINE", "1")
    plan = plan_question(
        "What about Seattle?",
        SessionMemory(),
        build_store(),
        _settings(),
        cursor_runner=lambda *args: (_ for _ in ()).throw(AssertionError("runner called")),
    )
    assert plan.used_fallback is True
    assert "disabled" in (plan.model_note or "").lower()


def test_missing_sdk_is_a_labeled_fallback(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "cursor_sdk" or name.startswith("cursor_sdk."):
            raise ImportError("no sdk")
        return real_import(name, *args, **kwargs)

    monkeypatch.delenv("AIRPORT_AGENT_OFFLINE", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked)
    plan = plan_question(
        "What about Seattle?",
        SessionMemory(),
        build_store(),
        _settings(cursor_model="grok-4.7"),
    )
    assert plan.source == "fallback"
    assert "not installed" in (plan.model_note or "").lower()


def test_xai_non_text_content_still_plans():
    store = build_store()

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "reasoning", "text": "skip me as a figure 99"},
                                {
                                    "type": "text",
                                    "text": '{"intent":"rank_airports","region":"new_england"}',
                                },
                            ]
                        }
                    }
                ]
            }

    class Client:
        def post(self, *args, **kwargs):
            return Response()

        def close(self):
            return None

    answer = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        SessionMemory(),
        store,
        _settings(provider="", api_key="xai-test", cursor_api_key=""),
        client=Client(),
    )
    assert answer.provider == "xai"
    assert answer.planner_source == "llm"
    assert answer.facts["rows"][0]["code"] == "PWM"
    assert "99" not in answer.lead


def test_xai_null_content_falls_back():
    class Response:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": None}}]}

    class Client:
        def post(self, *args, **kwargs):
            return Response()

        def close(self):
            return None

    answer = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        SessionMemory(),
        store := build_store(),
        _settings(provider="", api_key="xai-test", cursor_api_key=""),
        client=Client(),
    )
    assert answer.planner_source == "fallback"
    assert answer.used_fallback is True
    assert answer.facts["rows"][0]["code"] == "PWM"


def test_month_specific_flight_source_link():
    store = build_store()
    answer = answer_question(
        "Compare LA and Santa Ana airport congestion levels.",
        SessionMemory(),
        store,
        _settings(provider="", api_key="", cursor_api_key=""),
    )
    urls = [url for _, url in answer.sources]
    assert any(url.endswith("2025_1.zip") for url in urls)
    assert all("{" not in url for url in urls)


def test_sdk_error_at_catalog_lookup_is_sanitized(monkeypatch):
    """Exercise the SDK boundary even in a base installation without cursor-sdk."""
    import sys
    from types import SimpleNamespace

    class Rejected(Exception):
        pass

    def denied(api_key):
        raise Rejected("sensitive provider details")

    sdk = SimpleNamespace(
        Cursor=SimpleNamespace(models=SimpleNamespace(list=denied)),
        APITimeoutError=TimeoutError,
        AuthenticationError=Rejected,
    )
    monkeypatch.setitem(sys.modules, "cursor_sdk", sdk)
    monkeypatch.delenv("AIRPORT_AGENT_OFFLINE", raising=False)
    answer = answer_question("What share of ANC flights are long haul?", SessionMemory(), build_store(), _settings())
    assert answer.used_fallback and answer.provider == "cursor"
    assert "rejected" in answer.model_note and "sensitive" not in answer.model_note
    assert answer.topic == "long_haul"
