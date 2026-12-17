"""Ask one question from the command line, using the local snapshot."""

from __future__ import annotations

import sys

from airport_agent.agent import answer_question
from airport_agent.config import load_settings
from airport_agent.session import SessionMemory
from airport_agent.snapshot import load_store


def main(argv: list[str] | None = None) -> int:
    question = " ".join(argv if argv is not None else sys.argv[1:]).strip()
    if not question:
        print("Usage: python -m airport_agent.ask \"Which airports in New England are strong candidates for terminal expansion?\"")
        return 2
    settings = load_settings()
    store = load_store(settings.snapshot_dir)
    answer = answer_question(question, SessionMemory(), store, settings)
    if answer.model_note:
        print(answer.model_note)
        print()
    print(answer.lead)
    print()
    print(f"Caveat: {answer.caveat}")
    if answer.body:
        print()
        print(answer.body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
