"""Turn a question into a typed action.

The live model only chooses an action. Python calculates. With no key, a timeout,
or malformed output, the same deterministic reader is used and the switch is visible.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import httpx

from airport_agent.config import live_calls_allowed
from airport_agent.errors import ModelError
from airport_agent.models import Action, Weights
from airport_agent.session import SessionMemory
from airport_agent.snapshot import DataStore
from airport_agent.config import Settings
from airport_agent.sources import NEW_ENGLAND_STATES

ROI_RE = re.compile(
    r"\b(roi|irr|npv|payback|profit|profitable|profitability|return on investment|financial return)\b",
    re.I,
)
EQUAL_RE = re.compile(
    r"equal weights?|equally weighted|weight(?:ed|s|ing)? equally|same weights?",
    re.I,
)
FOLLOW_RE = re.compile(
    r"\b(instead|what about|how about|what if|which had more|per 1,?000|per thousand)\b",
    re.I,
)
MILES_RE = re.compile(
    r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:statute\s+)?miles\b",
    re.I,
)
PERCENT_RE = re.compile(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.I)
UTIL_RE = re.compile(r"(?:utilization|target)\s+(?:of\s+)?(-?0?\.\d+)\b", re.I)
CUTOFF_RE = re.compile(
    r"(?:cutoff|threshold|at least|minimum of|more than)\s+"
    r"(\d{1,3}(?:,\d{3})+|\d+)\s+(?:prior[- ]year\s+)?(?:departing\s+)?passengers",
    re.I,
)
SEATS_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*[- ]?seats?\b", re.I)
WEIGHT_TRIPLE = re.compile(
    r"(?<![\w./-])(-?\d{1,3})\s*/\s*(-?\d{1,3})\s*/\s*(-?\d{1,3})(?![\w/]|\.\d)"
)
WEIGHT_HINT = (
    "Give growth, seat use and volume weights as three nonnegative percentages "
    "adding to 100, for example 'weights 40/35/25', or ask for equal weights."
)
YEAR_RE = re.compile(r"\b(20\d{2})\b")
TOP_RE = re.compile(r"\btop two\b|\btop 2\b|\bfirst two\b", re.I)
WHY_FIRST_RE = re.compile(
    r"why did the first|first beat|ahead of the (second|runner)|why is the (leader|first)",
    re.I,
)
MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
STATE_NAMES = {
    "connecticut": "CT", "maine": "ME", "massachusetts": "MA",
    "new hampshire": "NH", "rhode island": "RI", "vermont": "VT",
}
STOPWORDS = {
    "the", "and", "for", "out", "of", "per", "why", "had", "more", "use", "top",
    "two", "how", "what", "which", "are", "was", "not", "from", "this", "that",
    "with", "instead", "about", "target", "miles", "mile", "seat", "seats",
    "new", "long", "haul", "flights", "flight", "airport", "airports", "compare",
    "congestion", "levels", "level", "demand", "unmet", "terminal", "expansion",
    "strong", "candidates", "candidate", "percentage", "scheduled", "cancellations",
    "cancellation", "delay", "delays", "taxi", "equal", "weights", "weight",
    "first", "second", "beat", "change", "winner", "would", "did", "los", "santa",
    "ana", "john", "wayne", "than", "then", "into", "over", "under", "vs", "versus",
    "between", "their", "them", "its", "you", "your", "our", "can", "could",
    "should", "most", "worth", "study", "look", "like", "show", "tell", "please",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    *{code.lower() for code in NEW_ENGLAND_STATES},
}
MANUAL_PHRASES = (
    ("los angeles", "LAX", "LA is read as LAX, Los Angeles International."),
    ("santa ana", "SNA", "Santa Ana is read as SNA, John Wayne Airport."),
    ("john wayne", "SNA", "John Wayne is read as SNA, in Santa Ana."),
    ("orange county", "SNA", "Orange County is read as SNA, John Wayne Airport."),
    ("seattle tacoma", "SEA", "Seattle-Tacoma is read as SEA."),
    ("sea tac", "SEA", "Sea-Tac is read as SEA."),
    ("seatac", "SEA", "Sea-Tac is read as SEA."),
    ("ted stevens", "ANC", "Ted Stevens is read as ANC, Anchorage."),
    ("tf green", "PVD", "T.F. Green is read as PVD."),
    ("tweed", "HVN", "Tweed is read as HVN, New Haven."),
    ("logan", "BOS", "Logan is read as BOS."),
    ("la", "LAX", "LA is read as LAX, Los Angeles International, not every Los Angeles-area field."),
)
# State names are not airport names. "Portland, Maine" must not also select
# the airport whose name happens to contain "Maine".
NAME_STOPWORDS = {
    "international", "regional", "municipal", "airport", "field", "county", "state",
    "general", "memorial", "island", "north", "south", "east", "west", "force",
    "base", "army", "navy", "coast", "guard", "heliport", "hospital", "medical",
    "center", "point", "springs", "beach", "heights", "falls", "lake", "lakes",
    "port", "city", "town", "village", "new", "air", "the", "and",
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
    "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi",
    "missouri", "montana", "nebraska", "nevada", "hampshire", "jersey", "mexico",
    "york", "carolina", "dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
    "rhode", "tennessee", "texas", "utah", "vermont", "virginia", "washington",
    "wisconsin", "wyoming", "columbia",
}
SAFE_CLARIFY = (
    "I need a clearer question before I calculate. I can screen a region, compare "
    "departure congestion, measure a long-haul share, or run the spare-capacity scenario."
)
ROI_MESSAGE = (
    "I can't estimate profit, return, or ROI. That would require project cost, "
    "incremental revenue, and evidence that new capacity is feasible. Nothing in the "
    "T-100 or on-time files supports a return figure. I can still screen relative "
    "pressure, and that screen is not a profit ranking."
)
SYSTEM_PROMPT = """You translate one analyst question into a single JSON object for a fixed airport tool.
Do not calculate. Do not include scores, rates, passenger counts, dollar figures, or ROI.
Use only airport codes from the catalog. New England means CT, ME, MA, NH, RI, and VT.
When the user means Los Angeles International, use LAX. When they mean John Wayne or Santa Ana, use SNA. Put that reading in assumptions.
intent is one of rank_airports, compare_congestion, long_haul_share, assess_demand_pressure, explain_result, clarify.
explain_mode is why_first, equal_weights, why, compare_top_two, or null.
focus is cancellations, delay, taxi, scenario, or null.
If the user asks for profit, ROI, IRR, NPV, or payback, set intent to clarify and write a clarification with no numbers.
Follow-ups keep session airports, dates, months, thresholds, aircraft size, weights, and ranked ids unless the user changes them.
A mile cutoff on a long-haul topic changes long_haul_miles and keeps the airport. "What about" another city keeps the threshold and changes the airport.
A new full question replaces the topic. A request for which airports in a region deserve a terminal, expansion, or feasibility study is rank_airports for that region, not explain_result.
Equal weights uses explain_result and explain_mode equal_weights on the existing ranked cohort.
Reply with one JSON object and no other text.
Do not describe files, tools, or steps.
Omit weights unless the user asks to change them.
Return JSON only, with these keys: intent, airports, region, current_year, prior_year, flight_year, months, min_prior_passengers, long_haul_miles, target_utilization, seats_per_flight, weights, explain_mode, focus, clarification, assumptions.
weights is an object with growth, utilization, and volume summing to 1.
target_utilization is a fraction, so 80% is 0.8. Pass through an invalid value such as 1.2 rather than correcting it.
"""


@dataclass
class Plan:
    action: Action
    source: str
    model_note: str | None = None
    provider: str = "demo"
    model_id: str = ""
    elapsed_seconds: float | None = None
    used_fallback: bool = False


def plan_question(
    question: str,
    memory: SessionMemory,
    store: DataStore,
    settings: Settings,
    client: httpx.Client | None = None,
    cursor_runner=None,
) -> Plan:
    invalid = _invalid_request_message(question, memory)
    if invalid:
        provider = "cursor" if settings.provider == "cursor" else ("xai" if settings.api_key else "demo")
        return Plan(Action(intent="clarify", clarification=invalid), "fallback", None, provider=provider)
    fallback = fallback_plan(question, memory, store)
    if settings.provider == "cursor":
        return _plan_with_cursor(question, memory, store, settings, fallback, cursor_runner)
    if not settings.api_key or (client is None and not live_calls_allowed()):
        return Plan(fallback, "fallback", None, provider="demo")
    started = time.perf_counter()
    try:
        raw = _call_model(question, memory, store, settings, client)
        action = _validated_model_action(raw)
        return _accept_model_plan(
            question,
            action,
            memory,
            store,
            fallback,
            provider="xai",
            model_id=settings.model,
            elapsed=time.perf_counter() - started,
        )
    except (ModelError, httpx.TimeoutException, httpx.TransportError, ValueError) as exc:
        note = "The configured model did not return a usable plan, so this answer uses the deterministic demo on the same data."
        if isinstance(exc, httpx.TimeoutException):
            note = "The model timed out, so this answer uses the deterministic demo on the same data."
        return Plan(
            fallback,
            "fallback",
            note,
            provider="xai",
            model_id=settings.model,
            elapsed_seconds=time.perf_counter() - started,
            used_fallback=True,
        )


def _plan_with_cursor(question, memory, store, settings: Settings, fallback: Action, cursor_runner) -> Plan:
    if not settings.cursor_api_key:
        return Plan(
            fallback,
            "fallback",
            "Cursor mode has no API key, so this answer uses the deterministic demo.",
            provider="cursor",
            used_fallback=True,
        )
    if not live_calls_allowed():
        return Plan(
            fallback,
            "fallback",
            "Live planning is disabled for this run, so this answer uses the deterministic demo.",
            provider="cursor",
            model_id=settings.cursor_model,
            used_fallback=True,
        )
    started = time.perf_counter()
    try:
        if cursor_runner is not None:
            text = cursor_runner(question, memory, store, settings)
            model_id = settings.cursor_model or "grok-4.7"
        else:
            from airport_agent.cursor_planner import planner_prompt, request_plan

            model_id, text = request_plan(
                planner_prompt(SYSTEM_PROMPT, _planner_payload(question, memory, store)),
                settings.cursor_api_key,
                settings.cursor_model,
            )
        if text is None:
            raise ModelError("The Cursor planner returned no text.")
        action = _validated_model_action(_extract_json(_coerce_text(text)))
        return _accept_model_plan(
            question,
            action,
            memory,
            store,
            fallback,
            provider="cursor",
            model_id=model_id,
            elapsed=time.perf_counter() - started,
        )
    except (ModelError, TimeoutError, ValueError) as exc:
        return Plan(
            fallback,
            "fallback",
            _cursor_failure_note(exc),
            provider="cursor",
            model_id=settings.cursor_model,
            elapsed_seconds=time.perf_counter() - started,
            used_fallback=True,
        )


def _cursor_failure_note(exc: Exception) -> str:
    if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
        return "The Cursor planner timed out, so this answer uses the deterministic demo."
    message = str(exc).lower()
    if "not installed" in message:
        return "The Cursor SDK is not installed, so this answer uses the deterministic demo."
    if "not an available grok" in message or "was not substituted" in message:
        return "The requested Cursor model is not an available Grok model, so this answer uses the deterministic demo."
    if "no standard grok" in message:
        return "No Grok model is available on this Cursor account, so this answer uses the deterministic demo."
    if "unauthenticated" in message or "api key" in message or "401" in message:
        return "Cursor rejected the API key, so this answer uses the deterministic demo."
    if "permission" in message or "403" in message:
        return "Cursor refused the planner request, so this answer uses the deterministic demo."
    if "rate limit" in message or "429" in message:
        return "Cursor reached its rate limit, so this answer uses the deterministic demo."
    if any(word in message for word in ("billing", "quota", "payment", "402")):
        return "Cursor billing or quota blocked the planner, so this answer uses the deterministic demo."
    return "The Cursor planner did not return a usable action, so this answer uses the deterministic demo."


def _accept_model_plan(
    question: str,
    action: Action,
    memory: SessionMemory,
    store: DataStore,
    fallback: Action,
    *,
    provider: str,
    model_id: str,
    elapsed: float,
) -> Plan:
    """Keep a model plan only when it does not contradict the question."""
    text = _normalize(question)
    named, _ = _find_airports(text, store)
    reason = None
    if fallback.intent == "clarify" and action.intent == "rank_airports" and "weight" in text:
        reason = "The requested weights need clarification."
    elif action.intent != "clarify" and named and set(named) != set(action.airports):
        reason = "The model selected a different airport from the question."
    elif action.intent == fallback.intent:
        # The planner selects a tool. Explicit numbers, session values and
        # documented defaults come from the same rules as in no-key mode.
        inputs = {
            "long_haul_share": ("long_haul_miles",),
            "assess_demand_pressure": ("target_utilization", "seats_per_flight"),
            "rank_airports": ("weights",),
        }
        for field in inputs.get(action.intent, ()):
            expected = getattr(fallback, field)
            if field in action.model_fields_set and getattr(action, field) != expected:
                reason = "The model changed an analysis setting."
                break
            setattr(action, field, expected)
        if not named and fallback.airports:
            action.airports = list(fallback.airports)
        if action.intent == "rank_airports" and fallback.region:
            action.region, action.airports = fallback.region, []
        if action.intent == "compare_congestion" and fallback.focus:
            action.focus = fallback.focus
    elif memory.action is not None and memory.action.intent == action.intent:
        # A model can understand wording the offline rules cannot parse.
        # Omitted arguments still inherit the last valid analysis.
        for field in ("airports", "months", "long_haul_miles", "target_utilization", "seats_per_flight", "weights"):
            if field not in action.model_fields_set:
                setattr(action, field, getattr(memory.action, field))
    if reason:
        return Plan(
            fallback,
            "fallback",
            reason + " This answer uses the deterministic demo.",
            provider=provider,
            model_id=model_id,
            elapsed_seconds=elapsed,
            used_fallback=True,
        )
    return Plan(action, "llm", None, provider=provider, model_id=model_id, elapsed_seconds=elapsed)


def _validated_model_action(raw: dict) -> Action:
    action = _action_from_model(raw)
    if action.intent == "clarify":
        action.clarification = _safe_model_text(action.clarification)
    return action


def fallback_plan(question: str, memory: SessionMemory, store: DataStore) -> Action:
    text = _normalize(question)
    if ROI_RE.search(text):
        return Action(intent="clarify", clarification=ROI_MESSAGE)
    weights = None
    triple = WEIGHT_TRIPLE.search(question.replace("−", "-").replace("–", "-"))
    weight_request = re.search(r"\bweights?\b", text) or (
        memory.topic == "ranking" and (triple or text.count("%") == 3)
    )
    if weight_request and not EQUAL_RE.search(text):
        weights = _parse_weights(text, triple)
        if weights is None:
            return Action(intent="clarify", clarification=WEIGHT_HINT)
    elif _asks_for_unspecified_weights(text):
        return Action(intent="clarify", clarification=WEIGHT_HINT)
    unknown_code = _unknown_uppercase(question, store)
    if unknown_code:
        return _unknown_action(unknown_code)

    airports, assumptions = _find_airports(text, store)
    if memory.topic == "demand" and not airports and re.search(r"\b(another|different) airport\b", text):
        return Action(
            intent="clarify",
            clarification="Which airport should I use? I will keep the last scenario assumptions.",
        )
    if re.search(r"\bwhat about\b|\bhow about\b", text) and not airports and weights is None:
        tail = re.sub(r"^.*\b(?:what|how) about\b", "", text).strip(" ?.")
        if tail and not re.search(r"delay|cancel|mile|percent|weight|utilization|demand|congestion|taxi", tail):
            return _unknown_action(tail)

    region = _find_region(text, question)
    explain_mode = _explain_mode(text, memory)
    if re.search(r"\btaxi\b", text):
        focus = "taxi"
    elif re.search(r"cancel", text):
        focus = "cancellations"
    elif "delay" in text:
        focus = "delay"
    else:
        focus = None
    intent = _intent(text, airports, region, memory, explain_mode)
    mileage_update = (
        memory.topic == "long_haul"
        and intent == "long_haul_share"
        and not airports
        and MILES_RE.search(text) is not None
        and re.search(r"\b(cutoff|threshold|limit|instead|try)\b", text) is not None
    )
    follow = mileage_update or explain_mode is not None or bool(FOLLOW_RE.search(text)) or _same_analysis_follow(text, memory)

    if weights is not None:
        intent = "rank_airports"
        follow = memory.topic == "ranking" and not region and not airports
    if memory.topic == "demand" and len(airports) == 1 and text.rstrip(".") == airports[0].lower():
        intent, follow = "assess_demand_pressure", True

    if explain_mode == "compare_top_two" and re.search(r"congest|delay|taxi|cancel", text):
        if len(memory.leaderboard) < 2:
            return Action(
                intent="clarify",
                clarification="Rank a cohort first so I know which two airports you mean.",
            )
        intent = "compare_congestion"
        explain_mode = None
        airports = list(memory.leaderboard[:2])
        follow = True

    if explain_mode in {"why_first", "equal_weights", "compare_top_two"} and not memory.cohort:
        return Action(
            intent="clarify",
            clarification="Rank a cohort first. I don't have an eligible set to revisit.",
        )
    if explain_mode == "why" and memory.topic is None:
        return Action(
            intent="clarify",
            clarification="Ask a screening, congestion, long-haul, or demand question first.",
        )
    if follow and memory.action is None and intent is None and explain_mode is None:
        return Action(
            intent="clarify",
            clarification="Ask a full question first so I know the airport and the metric.",
        )

    if intent is None and follow and memory.action is not None:
        intent = memory.action.intent
    if intent is None:
        return Action(
            intent="clarify",
            clarification=SAFE_CLARIFY,
        )

    if follow and memory.action is not None and intent == memory.action.intent:
        action = memory.action.model_copy(deep=True)
    elif follow and memory.action is not None and explain_mode:
        action = memory.action.model_copy(deep=True)
    else:
        action = Action(intent=intent)

    action.intent = intent
    action.explain_mode = explain_mode
    if intent != "rank_airports":
        action.region = None
    if region and intent == "rank_airports" and not follow:
        action.region = region
        action.airports = []
    elif region and intent == "rank_airports" and not airports:
        action.region = region
        action.airports = []
    if airports:
        action.airports = airports
    elif (
        follow
        and memory.action is not None
        and not airports
        and intent in {"compare_congestion", "long_haul_share", "assess_demand_pressure"}
    ):
        action.airports = list(memory.action.airports)
    if explain_mode == "compare_top_two":
        action.airports = list(memory.leaderboard[:2])

    _apply_extracted(action, text, memory, follow)
    if weights is not None:
        action.weights = weights
    if intent == "compare_congestion" and focus:
        action.focus = focus
    action.assumptions = _merge_assumptions(action.assumptions, assumptions)
    if EQUAL_RE.search(text) and explain_mode == "equal_weights":
        action.weights = Weights(growth=1 / 3, utilization=1 / 3, volume=1 / 3)
    return action


def _apply_extracted(action: Action, text: str, memory: SessionMemory, follow: bool) -> None:
    miles = _first_number(MILES_RE, text)
    if miles is not None:
        action.long_haul_miles = miles
    util_match = UTIL_RE.search(text)
    percent_match = PERCENT_RE.search(text)
    if util_match and not percent_match:
        action.target_utilization = float(util_match.group(1))
    elif percent_match and not re.search(r"\bweights?\b", text):
        if action.intent == "assess_demand_pressure" or (follow and memory.topic == "demand"):
            action.target_utilization = float(percent_match.group(1)) / 100
        elif re.search(r"target|utilization|load factor", text):
            action.target_utilization = float(percent_match.group(1)) / 100
    cutoff = _first_number(CUTOFF_RE, text)
    if cutoff is not None:
        action.min_prior_passengers = int(cutoff)
    seats = SEATS_RE.search(text)
    if seats and action.intent == "assess_demand_pressure":
        action.seats_per_flight = int(float(seats.group(1)))
    if EQUAL_RE.search(text) and action.intent == "rank_airports":
        action.weights = Weights(growth=1 / 3, utilization=1 / 3, volume=1 / 3)
    years = _years_outside_mileage(text)
    months = _months(text)
    if months:
        action.months = months
    if len(years) >= 2 and action.intent == "rank_airports":
        action.prior_year = min(years)
        action.current_year = max(years)
        action.flight_year = max(years)
    elif len(years) == 1:
        if action.intent == "rank_airports":
            action.current_year = years[0]
            action.prior_year = years[0] - 1
        else:
            action.flight_year = years[0]
            action.current_year = years[0]


def _intent(text: str, airports: list[str], region: str | None, memory: SessionMemory, explain_mode: str | None) -> str | None:
    if explain_mode:
        return "explain_result"
    if re.search(r"unmet|would have booked|spare capacity|capacity pressure|load factor", text) or (
        "demand" in text and "airport" in text
    ) or (
        re.search(r"\btarget\b|\butilization\b", text)
        and (airports or memory.topic == "demand")
    ):
        return "assess_demand_pressure"
    if re.search(r"long[- ]haul|long[- ]distance", text) or (
        "miles" in text and re.search(r"percent|share|fraction|how many", text)
    ):
        return "long_haul_share"
    if re.search(r"congest|on[- ]?time|taxi[- ]?out|cancellation|delay", text):
        return "compare_congestion"
    if re.search(r"\brank\b|candidate|terminal|expansion|renovat|which airports|feasib|strongest", text):
        return "rank_airports"
    if region and not airports:
        return "rank_airports"
    if len(airports) == 2 and re.search(r"\bcompare\b|\bvs\b|\bversus\b", text):
        return "compare_congestion"
    if len(airports) == 1 and memory.action is not None and re.search(r"\bwhat about\b|\bhow about\b", text):
        return memory.action.intent
    if "miles" in text and memory.topic == "long_haul":
        return "long_haul_share"
    if memory.topic == "demand" and SEATS_RE.search(text):
        return "assess_demand_pressure"
    return None


def _explain_mode(text: str, memory: SessionMemory) -> str | None:
    if EQUAL_RE.search(text) and (memory.topic == "ranking" or re.search(r"winner|change|instead", text)):
        return "equal_weights"
    if WHY_FIRST_RE.search(text):
        return "why_first"
    if TOP_RE.search(text):
        return "compare_top_two"
    if re.search(r"\bwhy\b", text) and memory.topic == "long_haul" and re.search(
        r"low|zero|percent|percentage|that", text
    ):
        return "why"
    if re.fullmatch(r"why\??", text.strip()) or re.fullmatch(r"why is that\??", text.strip()):
        return "why" if memory.topic else "why"
    return None


def _find_region(text: str, original: str) -> str | None:
    if "new england" in text:
        return "new_england"
    found = []
    for name, code in STATE_NAMES.items():
        if re.search(rf"\b{name}\b", text):
            found.append(code)
    for code in NEW_ENGLAND_STATES:
        token = code.lower()
        # Only treat "me" as Maine with positive geographic evidence.
        if code == "ME" and not (re.search(r"\bME\b", original) or re.search(r"\b(in|across|within) me\b", text)):
            continue
        if re.search(rf"\b{token}\b", text):
            found.append(code)
    unique = list(dict.fromkeys(found))
    if len(unique) >= 2:
        return "new_england"
    if len(unique) == 1:
        return unique[0]
    return None


def _unknown_action(label: str) -> Action:
    return Action(
        intent="clarify",
        clarification=(
            f"I don't have {label} in this snapshot, so I will not estimate it. "
            "Coverage is New England airports with T-100 origin traffic, plus LAX, "
            "SNA, ANC, SEA, and SFO."
        ),
    )


def _unknown_uppercase(original: str, store: DataStore) -> str | None:
    for match in re.finditer(r"\b[A-Z][A-Z0-9]{2,3}\b", original):
        code = match.group(0)
        if code in NEW_ENGLAND_STATES or code in {"ROI", "IRR", "NPV"}:
            continue
        if code not in store.directory_codes and code not in store.commercial_codes:
            return code
    return None


def _find_airports(text: str, store: DataStore) -> tuple[list[str], list[str]]:
    catalog = _commercial_records(store)
    phrases = _phrases(catalog)
    occupied = [False] * (len(text) + 1)
    found: list[tuple[int, str, str]] = []
    for phrase, code, assumption in sorted(phrases, key=lambda item: len(item[0]), reverse=True):
        start = 0
        while True:
            index = text.find(phrase, start)
            if index < 0:
                break
            end = index + len(phrase)
            if _bounded(text, index, end) and not any(occupied[index:end]):
                for position in range(index, end):
                    occupied[position] = True
                found.append((index, code, assumption))
            start = index + max(len(phrase), 1)
    for match in re.finditer(r"\b[a-z0-9]{3,4}\b", text):
        token = match.group(0)
        if any(occupied[match.start() : match.end()]):
            continue
        if token in STOPWORDS or token in {code.lower() for code in NEW_ENGLAND_STATES}:
            continue
        code = token.upper()
        if code in store.directory_codes or code in store.commercial_codes:
            found.append((match.start(), code, ""))
    found.sort(key=lambda item: item[0])
    airports: list[str] = []
    assumptions: list[str] = []
    for _, code, assumption in found:
        if code not in airports:
            airports.append(code)
        if assumption and assumption not in assumptions:
            assumptions.append(assumption)
    return airports, assumptions


def _commercial_records(store: DataStore) -> list[tuple[str, str, str, str]]:
    records = []
    codes = store.commercial_codes or store.directory_codes
    for code in sorted(codes):
        row = store.by_code.get(code)
        if row is None:
            records.append((code, code, "", ""))
            continue
        records.append((code, str(row.name), str(row.city), str(row.state)))
    return records


def _phrases(records: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str]]:
    codes = {code for code, _, _, _ in records}
    phrases: list[tuple[str, str, str]] = []
    for phrase, code, assumption in MANUAL_PHRASES:
        if code in codes:
            phrases.append((phrase, code, assumption))
    cities: dict[str, list[str]] = {}
    for code, _name, city, _state in records:
        key = _normalize(city)
        if key:
            cities.setdefault(key, []).append(code)
    for city, city_codes in cities.items():
        if len(city_codes) == 1 and city not in STOPWORDS and len(city) >= 4:
            code = city_codes[0]
            phrases.append((city, code, f"{city.title()} is read as {code}."))
    tokens: dict[str, set[str]] = {}
    for code, name, _city, _state in records:
        for token in _normalize(name).split():
            if len(token) < 5 or token in NAME_STOPWORDS:
                continue
            tokens.setdefault(token, set()).add(code)
    for token, token_codes in tokens.items():
        if len(token_codes) == 1:
            code = next(iter(token_codes))
            phrases.append((token, code, f"{token.title()} is read as {code}."))
    return phrases


def _months(text: str) -> list[int] | None:
    named_quarter = re.search(r"\b(first|second|third|fourth) quarter\b", text)
    if named_quarter:
        start = {"first": 1, "second": 4, "third": 7, "fourth": 10}[named_quarter.group(1)]
        return [start, start + 1, start + 2]
    quarter = re.search(r"\bq([1-4])\b", text)
    if quarter:
        start = (int(quarter.group(1)) - 1) * 3 + 1
        return [start, start + 1, start + 2]
    found = []
    for match in re.finditer(r"\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b", text):
        found.append((match.start(), MONTHS[match.group(1)]))
    if len(found) >= 2 and re.search(r"\b(to|through)\b", text[found[0][0] : found[-1][0]]):
        start, end = found[0][1], found[-1][1]
        if start <= end:
            return list(range(start, end + 1))
    if found:
        return sorted({month for _, month in found})
    return None


def _first_number(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def _normalize(text: str) -> str:
    text = text.lower().replace("&", " and ")
    text = text.replace("\u2212", "-").replace("\u2013", "-")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    # Keep a minus that signs a number. "taxi-out" and "180-seat" stay readable.
    text = re.sub(r"(?<=[a-z0-9])-(?=[a-z])", " ", text)
    text = re.sub(r"[^a-z0-9%.\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _years_outside_mileage(text: str) -> list[int]:
    masked = re.sub(r"-?\d+(?:\.\d+)?\s*(?:statute\s+)?miles\b", " ", text, flags=re.I)
    return [int(value) for value in YEAR_RE.findall(masked)]


def _invalid_request_message(question: str, memory: SessionMemory) -> str | None:
    """Reject a signed or zero request before a model can replace it with a positive number."""
    text = _normalize(question)
    miles = _first_number(MILES_RE, text)
    if miles is not None and not 0 < miles <= 12000:
        return (
            f"A long-haul threshold of {miles:g} miles is outside "
            "the range this snapshot can support (above 0 and at most 12,000). "
            "No new share was calculated."
        )
    seats = _first_number(SEATS_RE, text)
    if seats is not None and not (seats.is_integer() and 1 <= seats <= 600):
        return "Use a whole number of seats between 1 and 600. No scenario was calculated."
    demand = memory.topic == "demand" or re.search(r"target|utilization|load factor", text)
    if demand and not re.search(r"\bweights?\b", text):
        percent = _first_number(PERCENT_RE, text)
        fraction = _first_number(UTIL_RE, text)
        if percent is None and fraction is not None:
            percent = 100 * fraction
        if percent is not None and (percent <= 0 or percent > 100):
            return (
                f"A target utilization of {percent:.0f}% cannot be used. "
                "Seat use is passengers divided by seats, so the target has to be "
                "above 0% and at most 100%. No scenario was calculated."
            )
    return None


def _parse_weights(text: str, triple: re.Match | None) -> Weights | None:
    """Accept a growth/seat use/volume split or three labelled percentages."""
    if triple:
        values = [int(x) for x in triple.groups()]
    else:
        labels = ("(?:passenger )?growth", "seat use|utilization", "(?:passenger )?volume|scale")
        values = []
        for label in labels:
            matches = re.findall(rf"(?<![\d.])(-?\d{{1,3}})\s*%\s*(?:for )?(?:{label})\b", text)
            if len(matches) != 1:
                return None
            values.append(int(matches[0]))
    if min(values) < 0 or sum(values) != 100:
        return None
    growth, utilization, volume = values
    return Weights(growth=growth / 100, utilization=utilization / 100, volume=volume / 100)


def _asks_for_unspecified_weights(text: str) -> bool:
    if EQUAL_RE.search(text):
        return False
    return bool(
        re.search(r"less important|more important", text)
        and re.search(r"growth|weight|utilization|volume|passenger", text)
    )


def _same_analysis_follow(text: str, memory: SessionMemory) -> bool:
    if memory.action is None:
        return False
    if memory.topic == "congestion" and (
        re.search(r"which one|same airports|\btaxi\b|cancellations?", text) or _months(text)
    ):
        return True
    if memory.topic == "long_haul" and ("miles" in text or "quarter" in text or _months(text)):
        return True
    if memory.topic == "demand" and (SEATS_RE.search(text) or re.search(r"target|utilization|%", text)):
        return True
    return False


def _bounded(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return not before.isalnum() and not after.isalnum()


def _merge_assumptions(existing: list[str], extra: list[str]) -> list[str]:
    merged = list(existing)
    for item in extra:
        if item and item not in merged:
            merged.append(item)
    return merged


def _call_model(question: str, memory: SessionMemory, store: DataStore, settings: Settings, client: httpx.Client | None) -> dict:
    payload = {
        "model": settings.model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    _planner_payload(question, memory, store),
                    ensure_ascii=True,
                ),
            },
        ],
    }
    headers = {"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"}
    url = settings.base_url + "/chat/completions"
    own_client = client is None
    http = client or httpx.Client()
    try:
        response = http.post(url, json=payload, headers=headers, timeout=httpx.Timeout(20.0, connect=10.0))
        if response.status_code >= 400:
            raise ModelError(f"Model request failed with status {response.status_code}.")
        body = response.json()
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ModelError("Model response did not include a message.") from exc
    finally:
        if own_client:
            http.close()
    return _extract_json(_coerce_text(content))


def _planner_payload(question: str, memory: SessionMemory, store: DataStore) -> dict:
    action = memory.action
    return {
        "question": question,
        "session": {
            "topic": memory.topic,
            "airports": list(action.airports) if action else [],
            "region": action.region if action else None,
            "result_ids": list(memory.result_ids),
            "leaderboard": list(memory.leaderboard),
            "current_year": action.current_year if action else None,
            "prior_year": action.prior_year if action else None,
            "flight_year": action.flight_year if action else None,
            "months": list(action.months) if action and action.months else None,
            "long_haul_miles": action.long_haul_miles if action else None,
            "target_utilization": action.target_utilization if action else None,
            "seats_per_flight": action.seats_per_flight if action else None,
            "min_prior_passengers": action.min_prior_passengers if action else None,
            "weights": action.weights.model_dump() if action else None,
            "explain_mode": action.explain_mode if action else None,
        },
        "catalog": [
            {
                "code": code,
                "name": store.name_of(code),
                "city": str(store.by_code[code].city) if code in store.by_code else "",
                "state": store.state_of(code),
            }
            for code in sorted(store.commercial_codes)
        ],
    }


def _coerce_text(content: object) -> str:
    if content is None:
        raise ModelError("Model response had no text.")
    if isinstance(content, str):
        if not content.strip():
            raise ModelError("Model response had no text.")
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
        joined = "".join(parts).strip()
        if not joined:
            raise ModelError("Model response had no text.")
        return joined
    raise ModelError("Model response was not text.")


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ModelError("Model response was not JSON.")
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ModelError("Model response was not JSON.") from exc
    if not isinstance(payload, dict):
        raise ModelError("Model response was not a JSON object.")
    return payload


def _action_from_model(raw: dict) -> Action:
    if isinstance(raw.get("weights"), list) and len(raw["weights"]) == 3:
        raw = dict(raw)
        raw["weights"] = {
            "growth": raw["weights"][0],
            "utilization": raw["weights"][1],
            "volume": raw["weights"][2],
        }
    allowed = set(Action.model_fields)
    trimmed = {key: value for key, value in raw.items() if key in allowed and value is not None}
    return Action.model_validate(trimmed)


def _safe_model_text(text: str | None) -> str:
    if not text or re.search(r"\d", text) or len(text) > 400:
        return SAFE_CLARIFY
    return text
