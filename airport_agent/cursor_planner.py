"""Optional Cursor SDK planner. Imported only when Cursor mode actually runs."""

from __future__ import annotations

import json
import tempfile
from typing import Any

from airport_agent.errors import ModelError

PLANNER_SECONDS = 150


def choose_grok_model(model_ids: list[str], override: str = "") -> str:
    """Use a catalog Grok id. Never replace a Grok request with another family."""
    grok_ids = [model_id for model_id in model_ids if "grok" in model_id.lower()]
    requested = override.strip()
    if requested:
        if requested not in model_ids or "grok" not in requested.lower():
            raise ModelError(
                "CURSOR_MODEL is not an available Grok model. "
                "Another model family was not substituted."
            )
        return requested
    if "grok-4.7" in grok_ids:
        return "grok-4.7"
    standard = [model_id for model_id in grok_ids if "fast" not in model_id.lower()]
    if not standard:
        raise ModelError("No standard Grok model is available on this Cursor account.")
    return sorted(standard)[-1]


ACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["intent"],
    "properties": {
        "intent": {
            "type": "string",
            "enum": [
                "rank_airports",
                "compare_congestion",
                "long_haul_share",
                "assess_demand_pressure",
                "explain_result",
                "clarify",
            ],
        },
        "airports": {"type": "array", "items": {"type": "string"}},
        "region": {"type": ["string", "null"]},
        "current_year": {"type": ["integer", "null"]},
        "prior_year": {"type": ["integer", "null"]},
        "flight_year": {"type": ["integer", "null"]},
        "months": {"type": ["array", "null"], "items": {"type": "integer"}},
        "min_prior_passengers": {"type": ["integer", "null"]},
        "long_haul_miles": {"type": ["number", "null"]},
        "target_utilization": {"type": ["number", "null"]},
        "seats_per_flight": {"type": ["integer", "null"]},
        "weights": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "properties": {
                "growth": {"type": "number"},
                "utilization": {"type": "number"},
                "volume": {"type": "number"},
            },
        },
        "explain_mode": {
            "type": ["string", "null"],
            "enum": ["why_first", "equal_weights", "why", "compare_top_two", None],
        },
        "focus": {
            "type": ["string", "null"],
            "enum": ["cancellations", "delay", "taxi", "scenario", None],
        },
        "clarification": {"type": ["string", "null"]},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
}


def request_plan(prompt: str, api_key: str, override: str) -> tuple[str, str]:
    """Normalize SDK errors from both catalog lookup and inference without exposing raw responses."""
    try:
        import cursor_sdk as sdk
    except ImportError as exc:
        raise ModelError("The Cursor SDK is not installed.") from exc
    try:
        model_id = choose_grok_model(list_model_ids(api_key), override)
        return model_id, cursor_plan_text(prompt, api_key, model_id)
    except sdk.APITimeoutError:
        raise TimeoutError("Cursor request timed out.") from None
    except sdk.AuthenticationError:
        raise ModelError("Cursor rejected the API key.") from None
    except sdk.PermissionDeniedError:
        raise ModelError("Cursor denied permission.") from None
    except sdk.RateLimitError:
        raise ModelError("Cursor rate limit reached.") from None
    except sdk.CursorAgentError as exc:
        raise ModelError(f"Cursor request failed (status {exc.status}).") from None
    except OSError as exc:
        if isinstance(exc, TimeoutError):
            raise
        raise ModelError("Cursor runtime unavailable.") from None


def cursor_plan_text(prompt: str, api_key: str, model_id: str) -> str:
    """One local Cursor run with no tools, MCP, subagents, or project context."""
    try:
        from cursor_sdk import (
            Agent,
            AgentOptions,
            CursorClient,
            LocalAgentOptions,
            SendOptions,
            close_default_client,
        )
    except ImportError as exc:
        raise ModelError("The Cursor SDK is not installed.") from exc
    try:
        with tempfile.TemporaryDirectory(prefix="airport-planner-") as workspace:
            local = LocalAgentOptions(
                cwd=workspace,
                setting_sources=[],
                custom_tools={},
            )
            with CursorClient.launch_bridge(
                workspace=workspace,
                timeout=30,
                client_timeout=PLANNER_SECONDS,
                max_retries=0,
                local=local,
                allow_api_key_env_fallback=False,
            ) as client:
                with Agent.create(
                    AgentOptions(
                        api_key=api_key,
                        model=model_id,
                        tools=[],
                        disallowed_tools=["mcp", "task", "shell"],
                        mcp_servers={},
                        agents={},
                        local=local,
                    ),
                    client=client,
                ) as agent:
                    result = agent.send(
                        prompt,
                        SendOptions(output_schema=ACTION_SCHEMA),
                    ).wait()
        structured = getattr(result, "structured_output", None)
        if isinstance(structured, dict):
            return json.dumps(structured)
        text = getattr(result, "result", None)
        if isinstance(text, str) and "{" in text:
            return text
        raise ModelError("The Cursor planner returned no action.")
    finally:
        try:
            from cursor_sdk import close_default_client

            close_default_client()
        except Exception:
            pass


def list_model_ids(api_key: str) -> list[str]:
    try:
        from cursor_sdk import Cursor
    except ImportError as exc:
        raise ModelError("The Cursor SDK is not installed.") from exc
    models: list[Any] = Cursor.models.list(api_key=api_key)
    return [str(model.id) for model in models]


def planner_prompt(instructions: str, payload: dict) -> str:
    return instructions + "\n\n" + json.dumps(payload, ensure_ascii=True)
