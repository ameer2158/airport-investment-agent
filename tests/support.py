"""Synthetic snapshot used only by tests. It is not a data source for the app."""

from __future__ import annotations

import pandas as pd

from airport_agent.snapshot import DataStore


def _spread(total: int, months: int = 12) -> list[int]:
    base, extra = divmod(total, months)
    return [base + (1 if index < extra else 0) for index in range(months)]


def build_store() -> DataStore:
    airports = pd.DataFrame(
        [
            ("BOS", "GENERAL EDWARD LAWRENCE LOGAN INTL", "BOSTON", "MA"),
            ("PWM", "PORTLAND INTL JETPORT", "PORTLAND", "ME"),
            ("BDL", "BRADLEY INTL", "WINDSOR LOCKS", "CT"),
            ("ORH", "WORCESTER RGNL", "WORCESTER", "MA"),
            ("RUT", "RUTLAND SOUTHERN VERMONT RGNL", "RUTLAND", "VT"),
            ("HYP", "HYPOTHETICAL FIELD", "AUGUSTA", "ME"),
            ("LAX", "LOS ANGELES INTL", "LOS ANGELES", "CA"),
            ("SNA", "JOHN WAYNE ORANGE COUNTY", "SANTA ANA", "CA"),
            ("ANC", "TED STEVENS ANCHORAGE INTL", "ANCHORAGE", "AK"),
            ("SEA", "SEATTLE TACOMA INTL", "SEATTLE", "WA"),
            ("SFO", "SAN FRANCISCO INTL", "SAN FRANCISCO", "CA"),
        ],
        columns=["code", "name", "city", "state"],
    )
    traffic_rows = []
    annual = {
        "BOS": {2024: (200_000, 300_000, 2_000), 2025: (210_000, 250_000, 1_900)},
        "PWM": {2024: (120_000, 200_000, 1_500), 2025: (180_000, 200_000, 1_500)},
        "BDL": {2024: (150_000, 220_000, 1_600), 2025: (165_000, 230_000, 1_700)},
        "ORH": {2024: (50_000, 80_000, 800), 2025: (80_000, 90_000, 900)},
        "RUT": {2024: (120_000, 160_000, 1_000), 2025: (130_000, 160_000, 1_000)},
    }
    for code, years in annual.items():
        for year, (passengers, seats, departures) in years.items():
            for month, (month_passengers, month_seats, month_departures) in enumerate(
                zip(_spread(passengers), _spread(seats), _spread(departures)),
                start=1,
            ):
                if code == "RUT" and year == 2024 and month == 12:
                    continue
                traffic_rows.append(
                    {
                        "code": code,
                        "year": year,
                        "month": month,
                        "passengers": month_passengers,
                        "seats": month_seats,
                        "departures": month_departures,
                        "origin_airport_id": "1",
                    }
                )
    for year, passengers, seats in ((2024, 1800, 2000), (2025, 2000, 2100)):
        for month in range(1, 13):
            traffic_rows.append(
                {
                    "code": "SFO",
                    "year": year,
                    "month": month,
                    "passengers": passengers,
                    "seats": seats,
                    "departures": 20,
                    "origin_airport_id": "1",
                }
            )
    traffic = pd.DataFrame(traffic_rows)
    ops = pd.DataFrame(
        [
            _ops("LAX", 1000, 20, 900, 180, 9000, 900),
            _ops("SNA", 500, 5, 400, 48, 4800, 400),
            _ops("ANC", 14, 4, 10, 2, 140, 10),
            _ops("SEA", 12, 2, 10, 1, 110, 10),
            _ops("SFO", 20, 1, 19, 2, 200, 19),
        ]
    )
    distances = pd.DataFrame(
        [
            ("ANC", 2025, 1, 2499, 2),
            ("ANC", 2025, 1, 2500, 3),
            ("ANC", 2025, 1, 3100, 5),
            ("SEA", 2025, 1, 1000, 6),
            ("SEA", 2025, 1, 4000, 4),
        ],
        columns=["code", "year", "month", "distance_miles", "departures"],
    )
    manifest = {
        "retrieved_at": "2026-12-17T00:00:00+00:00",
        "traffic_period": "January 2024–December 2025",
        "flight_period": "January–December 2025, domestic reporting carriers",
        "default_current_year": 2025,
        "default_prior_year": 2024,
        "default_flight_year": 2025,
        "traffic_months": {"2024": list(range(1, 13)), "2025": list(range(1, 13))},
        "flight_months": [{"year": 2025, "month": month} for month in range(1, 13)],
        "populations": {"traffic": "synthetic", "flights": "synthetic"},
    }
    return DataStore(manifest, airports, traffic, ops, distances)


def _ops(code: str, scheduled: int, cancelled: int, known: int, delayed: int, taxi_sum: float, taxi_n: int) -> dict:
    noncancelled = scheduled - cancelled
    return {
        "code": code,
        "year": 2025,
        "month": 1,
        "scheduled": scheduled,
        "cancelled": cancelled,
        "diverted": 0,
        "noncancelled": noncancelled,
        "depdelay_known": known,
        "delayed_15": delayed,
        "taxi_sum": taxi_sum,
        "taxi_n": taxi_n,
        "taxi_excluded": 0,
        "departed_valid_distance": noncancelled,
        "departed_missing_distance": 0,
        "departure_unconfirmed": 0,
    }
