# Airport Investment Intelligence Agent

Use this Streamlit chat to shortlist US airports for a terminal study, compare departure performance and test capacity assumptions. The bundled snapshot supports all four examples without an API key or a data refresh. An optional language model interprets questions. Python calculates the results.

[System design and worked score](DESIGN.md) · [Architecture diagram](docs/architecture.png) · [Data manifest](data/snapshot/manifest.json)

## Quick start

The reference environment is Python 3.14.8 on macOS. From the repository root, run these commands in Bash or Zsh. The initial package installation requires internet access.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python -m streamlit run app.py
```

Open the URL printed in the terminal, usually [http://localhost:8501](http://localhost:8501). With no keys configured, look for **Deterministic demo (no API key)**, four example buttons and a data window of January 2024 through December 2025. Press Ctrl+C in the terminal to stop the server.

To try one question without starting Streamlit, use the same activated environment.

```bash
python -m airport_agent.ask "Which airports in New England are strong candidates for terminal expansion?"
```

## Try the four examples

| Choose an example | Expected result | Follow-up |
| --- | --- | --- |
| New England terminal study | Portland (PWM) leads Boston (BOS) 69.4 to 65.0 among ten eligible airports. | “Would equal weights change the winner?” Both score 70.37. |
| LA and Santa Ana congestion | SNA has a higher delay rate, 19.2% versus 18.1% at LAX. Taxi-out takes longer at LAX. | “Which had more cancellations per 1,000 scheduled flights?” SNA had 10.5 and LAX had 6.9. |
| Anchorage long-haul share | 3,446 of 18,650 covered departures reached 2,500 miles (18.5%). | “Raise the cutoff to 3,000 miles.” Anchorage falls to 4.9%. |
| San Francisco unmet demand | Unsuccessful bookings are unknown. An 85% seat-use scenario implies 987 hypothetical 150-seat departures. | “What if we target 80% instead?” The scenario rises to 6,902. |

Continue the Anchorage conversation with **“What about Seattle?”** The agent keeps the 3,000-mile cutoff. None of the 163,487 covered Seattle departures qualified. The longest scheduled stage was 2,724 miles.

Open **Calculations, coverage, and sources** under an answer to check the arithmetic and the data used. **Reset conversation** clears the transcript and previous parameters.

## Architecture

![Chat planning, validation and Python analytics above a separate public-data refresh pipeline.](docs/architecture.png)

Streamlit keeps the current request and ranking cohort in session state. The planner selects an action. Python validates its inputs, reads the snapshot and renders a sourced answer. A failed model call triggers a visible fallback to the same calculations. See the [design note](DESIGN.md) and [editable diagram](docs/architecture.excalidraw).

## Configuration

| Mode | Install | Local settings |
| --- | --- | --- |
| Deterministic demo | Base requirements | Leave `LLM_PROVIDER` unset and both keys empty. |
| Cursor SDK | Base and Cursor requirements | Set `LLM_PROVIDER=cursor` and `CURSOR_API_KEY`. |
| xAI chat completions | Base requirements | Leave `LLM_PROVIDER` unset and set `LLM_API_KEY`. |

For the optional Cursor SDK, run the following inside the activated environment.

```bash
python -m pip install -r requirements-cursor.txt
```

Store secrets in environment variables or a local `.env` file. The command below creates the file only if it is absent. Edit it locally, then restart the app. Existing environment variables take precedence over the file.

```bash
test -e .env || cp .env.example .env
```

| Optional setting | Default and behavior |
| --- | --- |
| `CURSOR_MODEL` | When empty, prefer `grok-4.7` if available. Overrides must name an available Grok model. |
| `LLM_MODEL` | `grok-4.7` for the xAI client. |
| `LLM_BASE_URL` | `https://api.x.ai/v1` for the xAI client. |
| `SNAPSHOT_DIR` | `data/snapshot`. Relative paths resolve from the repository root. |
| `AIRPORT_AGENT_OFFLINE` | Unset by default. Set to `1`, `true` or `yes` to block live planning. |

Cursor mode uses a separate credential and never falls through to xAI. Leave real keys out of Git, screenshots and prompts.

## Testing

`python -m pytest` disables live calls and covers scoring, follow-ups, missing data, provider failures and Streamlit interactions. The base suite works without the Cursor SDK.

**Optional live Cursor check.** This command can incur model charges. It requires the SDK, Cursor configuration, live planning enabled and the bundled snapshot. It checks five turns and stops at the first failure.

```bash
python scripts/live_cursor_check.py
```

## Data sources and refresh

The [manifest](data/snapshot/manifest.json) records the 17 December 2026 extract and all monthly source URLs.

| Source | Coverage and purpose |
| --- | --- |
| [BTS T-100](https://data.bts.gov/resource/r495-tyji.json) | 987 origin-months across 66 airports in 2024–25. Passenger, seat and departure totals include international segments. |
| [BTS on-time field guide](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ) · [January 2025 ZIP](https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_1.zip) | 776,955 records from 18 origins in 2025, aggregated by month and distance. The sample covers domestic reporting carriers. |
| [NTAD aviation facilities](https://services.arcgis.com/xOi1kZaI0eWDREZv/ArcGIS/rest/services/NTAD_Aviation_Facilities/FeatureServer/0/query) | 791 facilities covering the six New England states and five additional focus airports. |

To rebuild the snapshot, run `python -m airport_agent.refresh`. This downloads public files and replaces the snapshot after validation. To reuse monthly files, place them in `data/raw/` with unpadded month numbers such as `ontime_2025_1.zip`.

```bash
# Reuse the ZIPs and fetch NTAD and T-100 from their APIs
python -m airport_agent.refresh --skip-download

# Reuse the ZIPs and saved API responses for an offline refresh
python -m airport_agent.refresh --skip-download --facilities-json facilities.json --traffic-json traffic.json
```

## Project structure

`app.py` runs the chat. `airport_agent/` contains the planner, validation, analytics, rendering and refresh code. `data/snapshot/` holds the four CSVs and manifest. `tests/` contains the offline suite. `docs/` holds the diagrams.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing Python, Streamlit or pytest | Check `python3.14 --version`, activate the virtual environment and reinstall the base requirements. |
| Port already in use | Run `python -m streamlit run app.py --server.port 8502`. |
| Unexpected demo mode | Check the provider, local key, offline flag and optional SDK. Read the fallback message before retrying. |
| Missing snapshot | Check `SNAPSHOT_DIR` and restore the bundled `data/snapshot/` directory. |

## Interpretation limits

A rank compares airports within the selected group. Establishing a terminal bottleneck requires operational evidence such as peak gate occupancy. The SFO scenario holds actual passengers fixed. Estimating unmet demand or financial return would require booking, fare and project cost data.
