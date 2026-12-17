"""Keep pytest from using a developer's .env to call Cursor or xAI."""

from __future__ import annotations

import os

os.environ["AIRPORT_AGENT_OFFLINE"] = "1"
