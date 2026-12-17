"""Opt-in Cursor check against the bundled snapshot. Up to five turns, no retries."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

from airport_agent.config import live_calls_allowed, load_settings
from airport_agent.render import Answer

QUESTIONS = (
    "Of the flights that left Anchorage, what share covered at least 2,500 miles?",
    "Raise the cutoff to 3,000 miles.",
    "What about Seattle?",
    "Which New England airports deserve a terminal expansion study?",
    "Would equal weights change the winner?",
)
DISTANCE_CASES = {
    1: ("ANC", 2500, 3446, 18650),
    2: ("ANC", 3000, 914, 18650),
    3: ("SEA", 3000, 0, 163487),
}


def check_turn(turn: int, answer: Answer, requested_model: str = "") -> bool:
    """Verify the latest structured answer independently of the UI transcript."""
    if (
        answer.planner_source != "llm" or answer.provider != "cursor" or answer.used_fallback
        or "grok" not in answer.model_id.lower()
        or (requested_model and answer.model_id != requested_model)
    ):
        return False
    f = answer.facts
    if turn in DISTANCE_CASES:
        return (
            answer.validated_intent == "long_haul_share"
            and f.get("year") == 2025 and f.get("months") == list(range(1, 13))
            and (f.get("code"), f.get("threshold"), f.get("qualifying"), f.get("eligible"))
            == DISTANCE_CASES[turn]
        )
    rows = f.get("rows", [])
    if len(rows) != 10 or f.get("eligible_count") != 10:
        return False
    if turn == 4:
        return (
            answer.validated_intent == "rank_airports" and f.get("region") == "new_england"
            and (f.get("prior_year"), f.get("current_year")) == (2024, 2025)
            and [(r["code"], round(r["score"], 1)) for r in rows[:2]] == [("PWM", 69.4), ("BOS", 65.0)]
        )
    return (
        turn == 5 and answer.validated_intent == "explain_result"
        and f.get("mode") == "equal_weights" and set(f.get("winners", [])) == {"BOS", "PWM"}
        and all(round(row["score"], 2) == 70.37 for row in rows[:2])
    )


def main(args: list[str]) -> int:
    settings = load_settings()
    if not live_calls_allowed() or settings.provider != "cursor" or not settings.cursor_api_key:
        print("Live check skipped. Enable live calls and configure the Cursor provider and key.")
        return 2
    if len(args) > 5 or any(x not in {"1", "2", "3", "4", "5"} for x in args):
        print("Choose up to five turn numbers from 1 to 5.")
        return 2
    turns = list(map(int, args)) if args else range(1, 6)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    if app.exception:
        print("Streamlit failed to start.")
        return 1
    for turn in turns:
        before = len(app.session_state["messages"])
        try:
            app.chat_input[0].set_value(QUESTIONS[turn - 1]).run()
        except RuntimeError:
            print(f"Turn {turn} did not complete within the test window.")
            return 1
        messages = app.session_state["messages"]
        if app.exception or len(messages) != before + 2 or "answer" not in messages[-1]:
            print(f"Turn {turn} did not produce a new answer.")
            return 1
        answer = messages[-1]["answer"]
        if not check_turn(turn, answer, settings.cursor_model):
            print(f"Turn {turn} failed.", answer.model_note or "Unexpected provider, action or result.")
            return 1
        print(f"Turn {turn} passed | Cursor {answer.model_id} | {answer.validated_intent} | no fallback")
        print(answer.lead)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
