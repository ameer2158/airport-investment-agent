"""Load and atomically publish the dated snapshot."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from airport_agent.errors import RefreshError


OPS_COUNT_COLUMNS = (
    "scheduled",
    "cancelled",
    "diverted",
    "noncancelled",
    "depdelay_known",
    "delayed_15",
    "taxi_n",
    "taxi_excluded",
    "departed_valid_distance",
    "departed_missing_distance",
    "departure_unconfirmed",
)


@dataclass
class DataStore:
    manifest: dict
    airports: pd.DataFrame
    traffic: pd.DataFrame
    ops: pd.DataFrame
    distances: pd.DataFrame

    def __post_init__(self) -> None:
        self.by_code = {
            str(row.code): row for row in self.airports.itertuples(index=False)
        }
        self.directory_codes = set(self.by_code)
        traffic_codes = set(self.traffic["code"].astype(str)) if len(self.traffic) else set()
        ops_codes = set(self.ops["code"].astype(str)) if len(self.ops) else set()
        self.commercial_codes = traffic_codes | ops_codes

    def name_of(self, code: str) -> str:
        row = self.by_code.get(code)
        if row is None:
            return code
        name = str(row.name or "").strip()
        if not name or name.upper() == code:
            return code
        return name.title()

    def state_of(self, code: str) -> str:
        row = self.by_code.get(code)
        if row is None:
            return ""
        return str(row.state or "")

    def traffic_months(self, year: int) -> list[int]:
        listed = (self.manifest.get("traffic_months") or {}).get(str(year))
        if listed:
            return [int(month) for month in listed]
        subset = self.traffic.loc[self.traffic["year"] == year, "month"]
        return sorted({int(month) for month in subset})

    def flight_month_numbers(self, year: int) -> list[int]:
        listed = self.manifest.get("flight_months") or []
        months = [int(item["month"]) for item in listed if int(item["year"]) == year]
        if months:
            return sorted(set(months))
        subset = self.ops.loc[self.ops["year"] == year, "month"]
        return sorted({int(month) for month in subset})


def load_store(folder: Path) -> DataStore:
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No snapshot at {folder}. Run python -m airport_agent.refresh"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    airports = pd.read_csv(folder / "airports.csv", dtype=str).fillna("")
    traffic = _read_traffic(folder / "traffic.csv")
    ops = _read_ops(folder / "flight_ops.csv")
    distances = _read_distances(folder / "flight_distances.csv")
    return DataStore(manifest, airports, traffic, ops, distances)


def _read_traffic(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"code": str, "origin_airport_id": str})
    for column in ("year", "month", "passengers", "seats", "departures"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    frame["code"] = frame["code"].astype(str)
    return frame


def _read_ops(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"code": str})
    frame["code"] = frame["code"].astype(str)
    for column in ("year", "month", *OPS_COUNT_COLUMNS):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    frame["taxi_sum"] = pd.to_numeric(frame["taxi_sum"], errors="raise")
    return frame


def _read_distances(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"code": str})
    if frame.empty:
        return frame
    frame["code"] = frame["code"].astype(str)
    for column in ("year", "month", "departures"):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    frame["distance_miles"] = pd.to_numeric(frame["distance_miles"], errors="raise")
    return frame


def validate_snapshot_dir(folder: Path) -> None:
    store = load_store(folder)
    _validate_store(store)


def _validate_store(store: DataStore) -> None:
    traffic = store.traffic
    if traffic.duplicated(["code", "year", "month"]).any():
        raise RefreshError("Traffic snapshot has duplicate airport-months.")
    if (traffic[["passengers", "seats", "departures"]] < 0).any().any():
        raise RefreshError("Traffic snapshot has negative counts.")
    ops = store.ops
    if ops.duplicated(["code", "year", "month"]).any():
        raise RefreshError("Flight snapshot has duplicate airport-months.")
    if not ops.empty:
        if not (ops["cancelled"] + ops["noncancelled"] == ops["scheduled"]).all():
            raise RefreshError("Cancelled and non-cancelled flights do not add up.")
        if not (ops["delayed_15"] <= ops["depdelay_known"]).all():
            raise RefreshError("Delayed flights exceed the known-delay denominator.")
        if not (ops["depdelay_known"] <= ops["noncancelled"]).all():
            raise RefreshError("Delay observations exceed non-cancelled flights.")
        if not (ops["taxi_n"] <= ops["noncancelled"]).all():
            raise RefreshError("Taxi observations exceed non-cancelled flights.")
        departed = (
            ops["departed_valid_distance"]
            + ops["departed_missing_distance"]
            + ops["departure_unconfirmed"]
        )
        if not (departed == ops["noncancelled"]).all():
            raise RefreshError("Departure status counts do not match non-cancelled flights.")
        if (ops[list(OPS_COUNT_COLUMNS)] < 0).any().any():
            raise RefreshError("Flight snapshot has negative counts.")
    distances = store.distances
    if not distances.empty:
        if (distances["departures"] < 0).any() or (distances["distance_miles"] <= 0).any():
            raise RefreshError("Distance snapshot has invalid rows.")
        grouped = distances.groupby(["code", "year", "month"], as_index=False)["departures"].sum()
        merged = ops.merge(grouped, on=["code", "year", "month"], how="left")
        merged["departures"] = merged["departures"].fillna(0)
        if not (merged["departures"] == merged["departed_valid_distance"]).all():
            raise RefreshError("Distance counts do not match departed flights.")


def publish_directory(staged: Path, dest: Path) -> None:
    """Replace dest only after staged exists. A failure here restores the previous snapshot."""
    if not staged.is_dir():
        raise RefreshError(f"Staged snapshot is missing: {staged}")
    backup = dest.with_name(dest.name + ".bak")
    if backup.exists():
        shutil.rmtree(backup)
    moved = False
    if dest.exists():
        dest.rename(backup)
        moved = True
    try:
        staged.rename(dest)
    except Exception:
        if moved and backup.exists() and not dest.exists():
            backup.rename(dest)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def commit_snapshot(staged: Path, dest: Path) -> None:
    validate_snapshot_dir(staged)
    publish_directory(staged, dest)


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def write_manifest(manifest: dict, path: Path) -> None:
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
