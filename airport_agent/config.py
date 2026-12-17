"""Runtime configuration. The coding assistant's model is not this app's model."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    api_key: str
    snapshot_dir: Path
    provider: str = ""
    cursor_api_key: str = ""
    cursor_model: str = ""

    @property
    def live_model(self) -> bool:
        if self.provider == "cursor":
            return bool(self.cursor_api_key)
        return bool(self.api_key)


def live_calls_allowed() -> bool:
    """Tests set AIRPORT_AGENT_OFFLINE so a local .env cannot place live calls."""
    flag = os.environ.get("AIRPORT_AGENT_OFFLINE", "").strip().lower()
    return flag not in {"1", "true", "yes"}


def load_settings(snapshot_dir: Path | None = None) -> Settings:
    _load_env_file(ROOT / ".env")
    configured = os.environ.get("SNAPSHOT_DIR", "").strip()
    if snapshot_dir is not None:
        folder = snapshot_dir
    elif configured:
        folder = Path(configured)
        if not folder.is_absolute():
            folder = ROOT / folder
    else:
        folder = ROOT / "data" / "snapshot"
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    return Settings(
        base_url=os.environ.get("LLM_BASE_URL", "https://api.x.ai/v1").strip().rstrip("/"),
        model=os.environ.get("LLM_MODEL", "grok-4.7").strip() or "grok-4.7",
        api_key=os.environ.get("LLM_API_KEY", "").strip(),
        snapshot_dir=folder,
        provider=provider,
        cursor_api_key=os.environ.get("CURSOR_API_KEY", "").strip(),
        cursor_model=os.environ.get("CURSOR_MODEL", "").strip(),
    )
