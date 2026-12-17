"""Build a compact snapshot from BTS and NTAD. The app does not download on startup.

A failed refresh raises before the published snapshot is replaced.
Official files already on disk can be reused with --skip-download, or passed with
--facilities-json and --traffic-json. Those files go through the same checks.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import httpx
import pandas as pd

from airport_agent.analytics import long_haul_share
from airport_agent.config import ROOT
from airport_agent.errors import RefreshError
from airport_agent.flights import FlightAggregator, canonical_distance, interpret_flight, parse_number
from airport_agent.snapshot import commit_snapshot, write_frame, write_manifest
from airport_agent.sources import (
    FOCUS_AIRPORTS,
    NEW_ENGLAND_STATES,
    NTAD_FIELDS,
    NTAD_URL,
    ONTIME_COLUMNS,
    ONTIME_FIELDS_URL,
    ONTIME_ZIP_PATTERN,
    T100_FIELDS,
    T100_URL,
)

USER_AGENT = "Mozilla/5.0 (compatible; airport-investment-agent/1.0; research)"
TRAFFIC_YEARS = (2024, 2025)
FLIGHT_YEAR = 2025


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Refresh the airport snapshot from public sources.")
    parser.add_argument("--snapshot-dir", type=Path, default=ROOT / "data" / "snapshot")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--flight-year", type=int, default=FLIGHT_YEAR)
    parser.add_argument("--flight-months", default="1-12")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--facilities-json", type=Path)
    parser.add_argument("--traffic-json", type=Path)
    args = parser.parse_args(argv)
    months = _parse_month_span(args.flight_months)
    refresh(
        snapshot_dir=args.snapshot_dir,
        raw_dir=args.raw_dir,
        flight_year=args.flight_year,
        flight_months=months,
        skip_download=args.skip_download,
        facilities_json=args.facilities_json,
        traffic_json=args.traffic_json,
    )


def refresh(
    *,
    snapshot_dir: Path,
    raw_dir: Path,
    flight_year: int,
    flight_months: list[int],
    skip_download: bool = False,
    facilities_json: Path | None = None,
    traffic_json: Path | None = None,
    client: httpx.Client | None = None,
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging = snapshot_dir.with_name(snapshot_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    own_client = client is None
    http = client or httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, read=180.0),
    )
    try:
        retrieved = datetime.now(timezone.utc).isoformat()
        if facilities_json:
            facilities_raw = json.loads(facilities_json.read_text(encoding="utf-8"))
            facility_source = str(facilities_json)
        else:
            facilities_raw = fetch_facilities(http)
            facility_source = NTAD_URL
        airports, facility_notes = normalize_facilities(facilities_raw)
        codes = [row["code"] for row in airports]
        if traffic_json:
            traffic_raw = json.loads(traffic_json.read_text(encoding="utf-8"))
            traffic_source = str(traffic_json)
        else:
            traffic_raw = fetch_traffic(http, codes)
            traffic_source = T100_URL
        traffic_rows, traffic_notes = normalize_traffic(traffic_raw)
        traffic_codes = {row["code"] for row in traffic_rows}
        for code in sorted(traffic_codes - {row["code"] for row in airports}):
            airports.append(
                {
                    "code": code,
                    "name": code,
                    "city": "",
                    "state": "",
                    "ntad_matched": "false",
                }
            )
            traffic_notes.append(f"{code} was in T-100 but not in the facility list.")
        origins = traffic_codes | set(FOCUS_AIRPORTS)
        aggregator = FlightAggregator()
        scanned = 0
        flight_files = []
        for month in flight_months:
            zip_path = raw_dir / f"ontime_{flight_year}_{month}.zip"
            url = ONTIME_ZIP_PATTERN.format(year=flight_year, month=month)
            if not (skip_download and zip_is_ready(zip_path)):
                if skip_download:
                    raise RefreshError(f"On-time file is missing or unreadable: {zip_path}")
                download_zip(http, url, zip_path)
            if not zip_is_ready(zip_path):
                raise RefreshError(f"On-time file failed the ZIP check: {zip_path}")
            scanned += process_ontime_zip(zip_path, flight_year, month, origins, aggregator)
            flight_files.append({"year": flight_year, "month": month, "path": zip_path.name, "url": url})
            print(f"Processed {flight_year}-{month:02d}; kept {aggregator.kept_rows:,} origin rows so far", flush=True)
        audit = {}
        january = raw_dir / f"ontime_{flight_year}_1.zip"
        if january.exists() and 1 in flight_months:
            audit = audit_anchorage(january, flight_year, aggregator)
        state_conflicts = state_conflict_rows(aggregator, airports)
        manifest = {
            "retrieved_at": retrieved,
            "traffic_period": "January 2024–December 2025",
            "flight_period": _flight_period_label(flight_year, flight_months),
            "default_current_year": 2025,
            "default_prior_year": 2024,
            "default_flight_year": flight_year,
            "traffic_months": {
                str(year): sorted({row["month"] for row in traffic_rows if row["year"] == year})
                for year in TRAFFIC_YEARS
            },
            "flight_months": [{"year": item["year"], "month": item["month"]} for item in flight_files],
            "populations": {
                "traffic": (
                    "BTS T-100 segment summary by origin airport. total_passengers, total_seats, "
                    "and total_departures include international segments. They are not the "
                    "domestic reporting-carrier population."
                ),
                "flights": (
                    "BTS reporting-carrier on-time performance for domestic flights. "
                    "International, non-reporting, and most cargo operations are excluded. "
                    "Long-haul uses scheduled distance for flights that actually departed. "
                    "Cancelled flights are excluded. Diverted flights that departed stay in, "
                    "at the scheduled distance."
                ),
            },
            "sources": {
                "traffic": {
                    "url": traffic_source,
                    "fields": list(T100_FIELDS),
                    "filters": (
                        "origin codes from NTAD New England facilities plus "
                        + ", ".join(FOCUS_AIRPORTS)
                        + "; reporting_month from 2024-01 through 2025-12"
                    ),
                    "rows": len(traffic_rows),
                },
                "facilities": {
                    "url": facility_source,
                    "fields": list(NTAD_FIELDS),
                    "filters": "STATE_CODE in CT, ME, MA, NH, RI, VT, plus LAX, SNA, ANC, SEA, SFO",
                    "rows": len(airports),
                },
                "flights": {
                    "url_pattern": ONTIME_ZIP_PATTERN,
                    "field_guide": ONTIME_FIELDS_URL,
                    "columns": list(ONTIME_COLUMNS),
                    "rows_scanned": scanned,
                    "rows_kept": aggregator.kept_rows,
                    "bad_rows": aggregator.bad_rows,
                    "files": flight_files,
                },
            },
            "notes": facility_notes + traffic_notes,
            "state_conflicts": state_conflicts,
            "audit": audit,
            "coverage": {
                "traffic_airports": len(traffic_codes),
                "flight_airports": len({key[0] for key in aggregator.ops}),
                "new_england_states": list(NEW_ENGLAND_STATES),
                "focus_airports": list(FOCUS_AIRPORTS),
            },
        }
        _require_complete_traffic_years(manifest)
        write_outputs(staging, airports, traffic_rows, aggregator, manifest)
        commit_snapshot(staging, snapshot_dir)
        print(f"Published snapshot to {snapshot_dir}", flush=True)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if own_client:
            http.close()


def fetch_facilities(client: httpx.Client) -> list[dict]:
    rows = _pages_of_facilities(
        client,
        "STATE_CODE IN ('CT','ME','MA','NH','RI','VT')",
    )
    quoted = ",".join(f"'{code}'" for code in FOCUS_AIRPORTS)
    rows.extend(_pages_of_facilities(client, f"ARPT_ID IN ({quoted})"))
    return rows


def _pages_of_facilities(client: httpx.Client, where: str) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        payload = request_json(
            client,
            NTAD_URL,
            {
                "where": where,
                "outFields": ",".join(NTAD_FIELDS),
                "returnGeometry": "false",
                "f": "json",
                "resultOffset": offset,
                "resultRecordCount": 2000,
            },
        )
        if isinstance(payload, dict) and payload.get("error"):
            raise RefreshError(f"NTAD query failed: {payload['error']}")
        features = payload.get("features") or []
        rows.extend(feature.get("attributes") or {} for feature in features)
        if not features or (not payload.get("exceededTransferLimit") and len(features) < 2000):
            break
        offset += len(features)
    return rows


def fetch_traffic(client: httpx.Client, codes: list[str]) -> list[dict]:
    rows: list[dict] = []
    usable = [code for code in codes if _safe_code(code)]
    for batch in _chunks(usable, 60):
        quoted = ",".join(f"'{code}'" for code in batch)
        where = (
            f"origin_airport_code in ({quoted}) AND "
            "reporting_month >= '2024-01-01T00:00:00' AND "
            "reporting_month < '2026-01-01T00:00:00'"
        )
        offset = 0
        while True:
            page = request_json(
                client,
                T100_URL,
                {
                    "$select": ",".join(T100_FIELDS),
                    "$where": where,
                    "$order": "origin_airport_code,reporting_month",
                    "$limit": 50000,
                    "$offset": offset,
                },
            )
            if not isinstance(page, list):
                raise RefreshError("T-100 response was not a row list.")
            rows.extend(page)
            if len(page) < 50000:
                break
            offset += 50000
    return rows


def normalize_facilities(raw_rows: list[dict]) -> tuple[list[dict], list[str]]:
    chosen: dict[str, dict] = {}
    notes: list[str] = []
    for raw in raw_rows:
        attributes = raw.get("attributes", raw)
        code = str(attributes.get("ARPT_ID") or "").strip().upper()
        if not _safe_code(code):
            continue
        record = {
            "code": code,
            "name": str(attributes.get("ARPT_NAME") or "").strip(),
            "city": str(attributes.get("CITY") or "").strip(),
            "state": str(attributes.get("STATE_CODE") or "").strip().upper(),
            "ntad_matched": "true",
        }
        prior = chosen.get(code)
        if prior is None:
            chosen[code] = record
            continue
        if (prior["state"], prior["name"], prior["city"]) != (record["state"], record["name"], record["city"]):
            notes.append(
                f"Duplicate facility id {code}: kept {prior['name']} / {prior['state']} "
                f"and did not join the second record ({record['name']} / {record['state']})."
            )
            if prior["state"] != record["state"]:
                prior["state"] = ""
                notes.append(f"{code} has conflicting states, so it is excluded from state screens.")
    return [chosen[code] for code in sorted(chosen)], notes


def normalize_traffic(raw_rows: list[dict]) -> tuple[list[dict], list[str]]:
    notes: list[str] = []
    grouped: dict[tuple[str, int, int], dict] = {}
    for raw in raw_rows:
        code = str(raw.get("origin_airport_code") or "").strip().upper()
        if not _safe_code(code):
            notes.append("Dropped a T-100 row with an unusable airport code.")
            continue
        stamp = str(raw.get("reporting_month") or "")
        if len(stamp) < 7:
            notes.append(f"Dropped {code} because reporting_month was missing.")
            continue
        year = int(stamp[:4])
        month = int(stamp[5:7])
        if year not in TRAFFIC_YEARS or month < 1 or month > 12:
            continue
        passengers = _parse_count(raw.get("total_passengers"))
        seats = _parse_count(raw.get("total_seats"))
        departures = _parse_count(raw.get("total_departures"))
        if passengers is None or seats is None or departures is None:
            notes.append(
                f"Dropped {code} {year}-{month:02d} because a total was missing rather than zero."
            )
            continue
        key = (code, year, month)
        record = {
            "code": code,
            "year": year,
            "month": month,
            "passengers": passengers,
            "seats": seats,
            "departures": departures,
            "origin_airport_id": str(raw.get("origin_airport_id") or ""),
        }
        prior = grouped.get(key)
        if prior is None:
            grouped[key] = record
            continue
        if prior != record:
            notes.append(f"Conflicting T-100 rows for {code} {year}-{month:02d}; both were dropped.")
            grouped.pop(key)
    rows = [grouped[key] for key in sorted(grouped)]
    return rows, notes


def process_ontime_zip(
    path: Path,
    year: int,
    month: int,
    origins: set[str],
    aggregator: FlightAggregator,
) -> int:
    member = _csv_member(path)
    temporary = path.with_suffix(".csv.tmp")
    with zipfile.ZipFile(path) as archive, archive.open(member) as source, temporary.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    scanned = 0
    try:
        reader = pd.read_csv(
            temporary,
            usecols=list(ONTIME_COLUMNS),
            dtype=str,
            chunksize=400_000,
            keep_default_na=False,
        )
        checked = False
        for chunk in reader:
            scanned += len(chunk)
            if not checked:
                _check_file_period(chunk, year, month, path)
                checked = True
            subset = chunk.loc[chunk["Origin"].isin(origins)]
            for row in subset.itertuples(index=False):
                row_year = parse_number(row.Year)
                row_month = parse_number(row.Month)
                if row_year != year or row_month != month:
                    aggregator.bad_rows += 1
                    continue
                flight = interpret_flight(
                    cancelled=row.Cancelled,
                    diverted=row.Diverted,
                    dep_delay=row.DepDelay,
                    dep_time=row.DepTime,
                    taxi_out=row.TaxiOut,
                    distance=row.Distance,
                )
                state = str(row.OriginState or "").strip().upper() or None
                aggregator.add(str(row.Origin), year, month, flight, state)
    finally:
        temporary.unlink(missing_ok=True)
    return scanned


def audit_anchorage(path: Path, year: int, aggregator: FlightAggregator) -> dict:
    """Second pass over January, with its own reader, for ANC distance counts."""
    independent = _independent_anc_counts(path, year, 1)
    pairs = [
        (distance, count)
        for (code, row_year, row_month, distance), count in aggregator.distances.items()
        if code == "ANC" and row_year == year and row_month == 1
    ]
    tool_2500 = long_haul_share(pairs, 2500)
    tool_3000 = long_haul_share(pairs, 3000)
    raw_2500 = _threshold_count(independent, 2500)
    raw_3000 = _threshold_count(independent, 3000)
    if tool_2500 != raw_2500 or tool_3000 != raw_3000:
        raise RefreshError(
            f"ANC January audit failed. Aggregated {tool_2500} / {tool_3000}; "
            f"independent recount {raw_2500} / {raw_3000}."
        )
    return {
        "airport": "ANC",
        "month": f"{year}-01",
        "eligible_departures": raw_2500[1],
        "at_least_2500": raw_2500[0],
        "at_least_3000": raw_3000[0],
        "rule": (
            "Departed, non-cancelled reporting-carrier flights with scheduled distance "
            "above 0 and at most 12,000 miles. Cancelled flights are ignored."
        ),
    }


def _independent_anc_counts(path: Path, year: int, month: int) -> list[tuple[float, int]]:
    counts: Counter[float] = Counter()
    with zipfile.ZipFile(path) as archive:
        member = _csv_member(path)
        text = io.TextIOWrapper(archive.open(member), encoding="utf-8", newline="")
        reader = csv.DictReader(text)
        for row in reader:
            if (row.get("Origin") or "").strip() != "ANC":
                continue
            if _int_text(row.get("Year")) != year or _int_text(row.get("Month")) != month:
                continue
            if _flag(row.get("Cancelled")):
                continue
            delay = _blank_number(row.get("DepDelay"))
            departure = _blank_number(row.get("DepTime"))
            if delay is None and departure is None:
                continue
            miles = _blank_number(row.get("Distance"))
            if miles is None or miles <= 0 or miles > 12000:
                continue
            counts[canonical_distance(miles)] += 1
    return list(counts.items())


def _threshold_count(pairs: list[tuple[float, int]], threshold: float) -> tuple[int, int]:
    return long_haul_share(pairs, threshold)


def state_conflict_rows(aggregator: FlightAggregator, airports: list[dict]) -> list[dict]:
    by_code = {row["code"]: row for row in airports}
    conflicts = []
    for code, counter in sorted(aggregator.states.items()):
        facility = by_code.get(code)
        if not facility or not facility["state"]:
            continue
        state, count = counter.most_common(1)[0]
        total = sum(counter.values())
        if total == 0 or count / total < 0.9:
            continue
        if state != facility["state"]:
            conflicts.append(
                {
                    "code": code,
                    "facility_state": facility["state"],
                    "flight_state": state,
                    "flight_state_share": round(count / total, 4),
                }
            )
    return conflicts


def write_outputs(folder: Path, airports: list[dict], traffic_rows: list[dict], aggregator: FlightAggregator, manifest: dict) -> None:
    write_frame(pd.DataFrame(airports), folder / "airports.csv")
    traffic_columns = ["code", "year", "month", "passengers", "seats", "departures", "origin_airport_id"]
    write_frame(pd.DataFrame(traffic_rows, columns=traffic_columns), folder / "traffic.csv")
    ops_rows = []
    for (code, year, month), bucket in sorted(aggregator.ops.items()):
        ops_rows.append({"code": code, "year": year, "month": month, **bucket})
    ops_columns = [
        "code", "year", "month", "scheduled", "cancelled", "diverted", "noncancelled",
        "depdelay_known", "delayed_15", "taxi_sum", "taxi_n", "taxi_excluded",
        "departed_valid_distance", "departed_missing_distance", "departure_unconfirmed",
    ]
    write_frame(pd.DataFrame(ops_rows, columns=ops_columns), folder / "flight_ops.csv")
    distance_rows = [
        {
            "code": code,
            "year": year,
            "month": month,
            "distance_miles": distance,
            "departures": count,
        }
        for (code, year, month, distance), count in sorted(aggregator.distances.items())
    ]
    write_frame(
        pd.DataFrame(distance_rows, columns=["code", "year", "month", "distance_miles", "departures"]),
        folder / "flight_distances.csv",
    )
    write_manifest(manifest, folder / "manifest.json")


def download_zip(client: httpx.Client, url: str, dest: Path) -> None:
    partial = dest.with_suffix(dest.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes(1024 * 256):
                        handle.write(chunk)
            if not zip_is_ready(partial):
                raise RefreshError(f"Downloaded file is not a readable ZIP: {url}")
            partial.replace(dest)
            return
        except (httpx.HTTPError, RefreshError, zipfile.BadZipFile) as exc:
            last_error = exc
            if partial.exists():
                partial.unlink()
            time.sleep(1.5 * (attempt + 1))
    raise RefreshError(f"Could not download {url}") from last_error


def request_json(client: httpx.Client, url: str, params: dict) -> dict | list:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = client.get(url, params=params)
            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = RefreshError(f"{response.status_code} from {url}")
                time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RefreshError(f"Request failed: {url}") from last_error


def zip_is_ready(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not names:
                return False
            if archive.getinfo(names[0]).file_size < 1_000_000:
                return False
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def _csv_member(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if not names:
        raise RefreshError(f"No CSV inside {path}")
    return names[0]


def _check_file_period(chunk: pd.DataFrame, year: int, month: int, path: Path) -> None:
    sample = chunk.head(2000)
    years = sample["Year"].map(_int_text)
    months = sample["Month"].map(_int_text)
    if not (years == year).all() or not (months == month).all():
        raise RefreshError(f"{path.name} does not contain {year}-{month:02d} flights.")


def _require_complete_traffic_years(manifest: dict) -> None:
    for year in TRAFFIC_YEARS:
        months = manifest["traffic_months"].get(str(year)) or []
        if months != list(range(1, 13)):
            raise RefreshError(
                f"T-100 {year} is not a complete January–December extract. "
                f"Months present: {months}. The snapshot was not published."
            )


def _flight_period_label(year: int, months: list[int]) -> str:
    if months == list(range(1, 13)):
        return f"January–December {year}, domestic reporting carriers"
    return f"{year} months {', '.join(str(month) for month in months)}, domestic reporting carriers"


def _parse_count(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "null", "none", "nan"}:
        return None
    number = Decimal(text)
    if number < 0:
        return None
    return int(number.to_integral_value(rounding=ROUND_HALF_UP))


def _parse_month_span(text: str) -> list[int]:
    if "-" in text:
        start, end = text.split("-", 1)
        months = list(range(int(start), int(end) + 1))
    else:
        months = [int(part) for part in text.split(",") if part]
    if not months or any(month < 1 or month > 12 for month in months):
        raise RefreshError(f"Unusable month list: {text}")
    return months


def _safe_code(code: str) -> bool:
    return bool(code) and code.isalnum() and 3 <= len(code) <= 4


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _int_text(value: object) -> int | None:
    number = parse_number(value)
    if number is None:
        return None
    return int(number)


def _blank_number(value: object) -> float | None:
    return parse_number(value)


def _flag(value: object) -> bool:
    number = parse_number(value)
    return bool(number is not None and number >= 0.5)


if __name__ == "__main__":
    main()
