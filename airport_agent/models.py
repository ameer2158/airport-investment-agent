"""Typed actions the planner is allowed to request."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from airport_agent.errors import AnalystError
from airport_agent.sources import (
    DEFAULT_WEIGHTS,
    LONG_HAUL_MILES,
    MIN_PRIOR_PASSENGERS,
    SEATS_PER_FLIGHT,
    TARGET_UTILIZATION,
)

Intent = Literal[
    "rank_airports",
    "compare_congestion",
    "long_haul_share",
    "assess_demand_pressure",
    "explain_result",
    "clarify",
]
ExplainMode = Literal["why_first", "equal_weights", "why", "compare_top_two"]
Focus = Literal["cancellations", "delay", "taxi", "scenario"]


class Weights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    growth: float = DEFAULT_WEIGHTS[0]
    utilization: float = DEFAULT_WEIGHTS[1]
    volume: float = DEFAULT_WEIGHTS[2]

    @field_validator("growth", "utilization", "volume")
    @classmethod
    def non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("Weights cannot be negative.")
        return float(value)

    def as_tuple(self) -> tuple[float, float, float]:
        total = self.growth + self.utilization + self.volume
        if abs(total - 1) > 1e-6:
            raise ValueError("Weights must sum to 1.")
        return (self.growth, self.utilization, self.volume)


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    airports: list[str] = Field(default_factory=list)
    region: str | None = None
    current_year: int | None = None
    prior_year: int | None = None
    flight_year: int | None = None
    months: list[int] | None = None
    min_prior_passengers: int = MIN_PRIOR_PASSENGERS
    long_haul_miles: float = LONG_HAUL_MILES
    target_utilization: float = TARGET_UTILIZATION
    seats_per_flight: int = SEATS_PER_FLIGHT
    weights: Weights = Field(default_factory=Weights)
    explain_mode: ExplainMode | None = None
    focus: Focus | None = None
    clarification: str | None = None
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("airports")
    @classmethod
    def clean_airports(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for code in value:
            text = str(code).strip().upper()
            if not re.fullmatch(r"[A-Z0-9]{3,4}", text):
                raise ValueError(f"Invalid airport code: {code}")
            if text not in cleaned:
                cleaned.append(text)
        return cleaned

    @field_validator("region")
    @classmethod
    def clean_region(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        text = str(value).strip().lower().replace(" ", "_")
        if text == "new_england":
            return text
        if re.fullmatch(r"[a-z]{2}", text):
            return text.upper()
        raise ValueError(f"Unknown region: {value}")

    @field_validator("months")
    @classmethod
    def clean_months(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        months = sorted({int(month) for month in value})
        if any(month < 1 or month > 12 for month in months):
            raise ValueError("Months must be between 1 and 12.")
        return months


def check_action(action: Action, known_codes: set[str]) -> None:
    """Reject parameters that would manufacture a result. Clarify instead."""
    if action.intent == "clarify":
        return
    if action.target_utilization <= 0 or action.target_utilization > 1:
        percent = action.target_utilization * 100
        raise AnalystError(
            f"A target utilization of {percent:.0f}% cannot be used. "
            "Seat use is passengers divided by seats, so the target has to be "
            "above 0% and at most 100%. No scenario was calculated."
        )
    if action.long_haul_miles <= 0 or action.long_haul_miles > 12000:
        raise AnalystError(
            f"A long-haul threshold of {action.long_haul_miles:g} miles is outside "
            "the range this snapshot can support (above 0 and at most 12,000)."
        )
    if action.seats_per_flight < 1 or action.seats_per_flight > 600:
        raise AnalystError(
            "The illustrative aircraft size has to be between 1 and 600 seats. "
            "The scenario was not recalculated."
        )
    if action.min_prior_passengers < 0:
        raise AnalystError("The passenger screen cannot be negative.")
    try:
        action.weights.as_tuple()
    except ValueError as exc:
        raise AnalystError(str(exc)) from exc
    unknown = [code for code in action.airports if code not in known_codes]
    if unknown:
        listed = ", ".join(unknown)
        raise AnalystError(
            f"I don't have {listed} in this snapshot, so I will not estimate it. "
            "Coverage is New England airports with T-100 origin traffic, plus LAX, "
            "SNA, ANC, SEA, and SFO."
        )
    if action.intent == "compare_congestion" and len(action.airports) != 2:
        raise AnalystError(
            "Name two airports to compare. For example, LAX and SNA. "
            "I will not fill in a missing airport."
        )
    if action.intent in {"long_haul_share", "assess_demand_pressure"} and len(action.airports) != 1:
        raise AnalystError("Name one airport for that calculation.")
    if action.intent == "rank_airports" and action.region is None and len(action.airports) < 1:
        raise AnalystError("Say which region or airports to screen.")
