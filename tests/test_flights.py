from airport_agent.analytics import long_haul_share
from airport_agent.flights import FlightAggregator, interpret_flight


def _flight(distance: str, cancelled: bool = False, diverted: bool = False, delay: str = "0.00", taxi: str = "10") -> object:
    return interpret_flight(
        cancelled="1.00" if cancelled else "0.00",
        diverted="1.00" if diverted else "0.00",
        dep_delay="" if cancelled else delay,
        dep_time="" if cancelled else "1200",
        taxi_out="" if cancelled else taxi,
        distance=distance,
    )


def test_long_haul_thresholds_ignore_a_cancelled_flight():
    aggregator = FlightAggregator()
    for distance, cancelled in (("2499", False), ("2500", False), ("3100", False), ("5000", True)):
        aggregator.add("ANC", 2025, 1, _flight(distance, cancelled=cancelled), "AK")
    pairs = aggregator.distance_pairs("ANC", 2025, 1)
    assert long_haul_share(pairs, 2500) == (2, 3)
    assert long_haul_share(pairs, 3000) == (1, 3)
    assert aggregator.ops[("ANC", 2025, 1)]["cancelled"] == 1


def test_diverted_flight_keeps_scheduled_distance():
    flight = _flight("3000", diverted=True, delay="20.00")
    assert flight.departed is True
    assert flight.diverted is True
    assert flight.distance_miles == 3000
    assert flight.delayed_15 is True


def test_implausible_taxi_is_excluded_from_the_mean():
    flight = _flight("500", taxi="2000")
    assert flight.taxi_invalid is True
    assert flight.taxi_minutes is None


def test_missing_departure_time_is_not_a_departed_flight():
    flight = interpret_flight(
        cancelled="0.00",
        diverted="0.00",
        dep_delay="",
        dep_time="",
        taxi_out="",
        distance="2500",
    )
    aggregator = FlightAggregator()
    aggregator.add("ANC", 2025, 1, flight, "AK")
    assert aggregator.distance_pairs("ANC", 2025, 1) == []
    assert aggregator.ops[("ANC", 2025, 1)]["departure_unconfirmed"] == 1
