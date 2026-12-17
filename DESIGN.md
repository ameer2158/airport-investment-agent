# Airport Investment Intelligence Agent

**Shortlist Portland, Maine (PWM) and Boston (BOS).** Portland leads the New England screen by 4.44 points. Equal weights produce a tie. Check peak-hour gate occupancy and turn times before funding a terminal study.

## Architecture and AI planning

![A Streamlit question becomes a validated action. Python reads a local snapshot built by a separate refresh.](docs/architecture.png)

[Editable diagram](docs/architecture.excalidraw) · [Snapshot manifest](data/snapshot/manifest.json)

### How a question becomes an answer

1. Streamlit passes the question and session state to `agent.py`. With live planning enabled, `planner.py` sends the question, selected session fields and an airport directory to Grok through Cursor or xAI. Passenger totals and flight records stay local. The Cursor SDK runs in an empty directory with tools disabled.
2. For Anchorage departures of at least 2,500 miles in 2025, the planner proposes one action.

   ```json
   {"intent":"long_haul_share","airports":["ANC"],"flight_year":2025,"long_haul_miles":2500}
   ```

3. `models.py` validates the action, airport and ranges with Pydantic and explicit checks. `tools.py` selects matching records, `analytics.py` computes the share and `render.py` presents the result with its scope and monthly sources.

“Raise the cutoff to 3,000 miles” keeps ANC. “What about Seattle?” keeps 3,000 miles and switches to SEA. Reset clears the session’s previous request and ranking cohort.

## Key design decisions and tradeoffs

| Decision | Benefit | Cost or risk |
| --- | --- | --- |
| One Streamlit process | One command starts the chat. | Conversation state is temporary. |
| Typed actions | The model interprets language. Python computes each result. | A valid action can misread intent. After a live plan, the chat shows the selected tool. The no-key demo does not. |
| Rule-based fallback | The same tools run without a key. A failed plan triggers a visible fallback. | Unfamiliar wording can require clarification. |
| Validated local snapshot | Chat works if a source is offline. | New data requires a separate refresh. |

## Scoring methodology

The default screen compares 2025 with 2024. Growth is the change in departing passengers relative to 2024. Airports need complete monthly coverage in both years, positive current seats and at least 100,000 prior-year departing passengers. The floor limits growth spikes from small bases. Ten New England airports qualify. Fewer than three eligible airports yield no score.

Rank each metric from low to high, assigning tied values their average rank. With `n` eligible airports, each normalized position lies between 0 and 1.

```text
R = (rank − 1) / (n − 1)
Score = 40 × R(growth) + 35 × R(seat use) + 25 × R(volume)
```

| Metric | Weight | Portland (PWM) | Boston (BOS) |
| --- | ---: | ---: | ---: |
| Passenger growth | 40% | +5.32% · rank 5 | −0.76% · rank 3 |
| Passengers ÷ seats | 35% | 82.37% · rank 10 | 81.60% · rank 9 |
| Departing passengers | 25% | 1,287,476 · rank 7 | 21,143,295 · rank 10 |
| **Score** | **100%** | **69.44** | **65.00** |

**Portland** earns `40 × 4/9 + 35 × 9/9 + 25 × 6/9 = 69.44`. Growth receives the largest weight to prioritize rising traffic. Seat use measures pressure on scheduled capacity. Volume rewards scale. Portland’s 8.89-point advantage in growth alone outweighs Boston’s 8.33-point advantage in volume.

**Equal weights change the result.** Giving each metric one third of the score across all ten airports ties Portland and Boston at 70.37. Portland’s seats grew 6.5% while passengers grew 5.3%, so airlines may already be absorbing the growth. Changing the eligible group can also change the rankings. With weights of 70/15/15, New Haven leads; at 15/15/70, Boston leads.

## Evidence and limits

`refresh.py` uses NTAD for geography and BTS T-100 for domestic and international origin traffic. It aggregates 776,955 BTS on-time records from domestic reporting carriers in 2025 into monthly operations and distance counts. The refresh checks duplicates, totals and denominators before replacing the snapshot. Missing months stay missing.

### Departure performance in 2025

| Airport | Delayed ≥15 min | Mean taxi-out | Cancellations per 1,000 flights |
| --- | ---: | ---: | ---: |
| Los Angeles (LAX) | 18.1% | 17.7 min | 6.9 |
| Santa Ana (SNA) | 19.2% | 16.1 min | 10.5 |

Delay rates use departures with a known delay value. Cancellations use scheduled flights. SNA has more delays per departure, while LAX has longer taxi-out times. Weather and airline operations can affect both measures.

**Long haul.** Of 18,650 Anchorage departures with valid scheduled distances, 3,446 reached 2,500 miles (18.5%) and 914 reached 3,000 (4.9%). Seattle had zero at 3,000 miles because its longest covered flight was 2,724 miles. The sample excludes international and most cargo flights.

**San Francisco.** Passengers used 82.25% of seats in 2025. Unsuccessful bookings remain unknown. Holding passengers fixed, calculate the monthly seat gap as `max(0, ceil(passengers / target) − seats)`. Divide by 150, round up each month and sum. That gives 987 hypothetical departures at 85% seat use or 6,902 at 80%. Estimating profit requires evidence of demand, feasible gate capacity, fares and costs.
