"""One planning step, then deterministic execution. Session state stays on the caller."""

from __future__ import annotations

import httpx

from airport_agent.config import Settings, load_settings
from airport_agent.errors import AnalystError
from airport_agent.models import check_action
from airport_agent.planner import Plan, fallback_plan, plan_question
from airport_agent.render import Answer, render_result
from airport_agent.session import SessionMemory
from airport_agent.snapshot import DataStore
from airport_agent.tools import ToolResult, cohort_rows, execute

PRIMARY_KINDS = {"ranking", "congestion", "long_haul", "demand"}


def answer_question(
    question: str,
    memory: SessionMemory,
    store: DataStore,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    cursor_runner=None,
) -> Answer:
    settings = settings or load_settings()
    plan = plan_question(question, memory, store, settings, client, cursor_runner)
    try:
        return _execute_plan(plan, memory, store)
    except AnalystError as exc:
        if plan.source != "llm":
            return _render(plan, _clarify(str(exc)))
        fallback = fallback_plan(question, memory, store)
        note = plan.model_note or (
            f"The model plan was rejected ({exc}), so this answer uses the deterministic demo on the same data."
        )
        failed = Plan(
            fallback,
            "fallback",
            note,
            provider=plan.provider,
            model_id=plan.model_id,
            elapsed_seconds=plan.elapsed_seconds,
            used_fallback=True,
        )
        try:
            return _execute_plan(failed, memory, store)
        except AnalystError as second:
            return _render(failed, _clarify(str(second)))


def _execute_plan(plan, memory: SessionMemory, store: DataStore) -> Answer:
    known = store.directory_codes | store.commercial_codes
    check_action(plan.action, known)
    if plan.action.intent == "clarify":
        result = _clarify(plan.action.clarification or "")
        result.assumptions = list(plan.action.assumptions)
        return _render(plan, result)
    result = execute(plan.action, store, memory)
    result.assumptions = list(plan.action.assumptions)
    _remember(memory, plan.action, result)
    return _render(plan, result)


def _render(plan: Plan, result: ToolResult) -> Answer:
    return render_result(
        result,
        plan.source,
        plan.model_note,
        provider=plan.provider,
        model_id=plan.model_id,
        elapsed_seconds=plan.elapsed_seconds,
        used_fallback=plan.used_fallback,
        validated_intent=plan.action.intent,
    )


def _remember(memory: SessionMemory, action, result: ToolResult) -> None:
    if result.kind not in PRIMARY_KINDS:
        return
    memory.action = action
    memory.topic = result.kind
    memory.payload = result.facts
    memory.result_ids = list(result.result_ids)
    if result.kind == "ranking":
        memory.remember_ranking(
            cohort_rows(result.facts),
            action.weights.as_tuple(),
            result.result_ids,
        )


def _clarify(message: str) -> ToolResult:
    return ToolResult("clarify", {"message": message})
