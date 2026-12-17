"""Per-session parameters and ordered result ids. Instances do not share state."""

from __future__ import annotations

from dataclasses import dataclass, field

from airport_agent.models import Action


@dataclass
class SessionMemory:
    action: Action | None = None
    topic: str | None = None
    result_ids: list[str] = field(default_factory=list)
    payload: dict | None = None
    cohort: list[dict] = field(default_factory=list)
    weights: tuple[float, float, float] | None = None
    leaderboard: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.action = None
        self.topic = None
        self.result_ids = []
        self.payload = None
        self.cohort = []
        self.weights = None
        self.leaderboard = []

    def remember_ranking(self, cohort: list[dict], weights: tuple[float, float, float], order: list[str]) -> None:
        self.cohort = [dict(row) for row in cohort]
        self.weights = weights
        self.leaderboard = list(order)
