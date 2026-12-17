"""Public source URLs. The refresh command is the only network path."""

T100_URL = "https://data.bts.gov/resource/r495-tyji.json"
NTAD_URL = (
    "https://services.arcgis.com/xOi1kZaI0eWDREZv/ArcGIS/rest/services/"
    "NTAD_Aviation_Facilities/FeatureServer/0/query"
)
ONTIME_FIELDS_URL = "https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ"
ONTIME_ZIP_PATTERN = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)

NEW_ENGLAND_STATES = ("CT", "ME", "MA", "NH", "RI", "VT")
FOCUS_AIRPORTS = ("LAX", "SNA", "ANC", "SEA", "SFO")

T100_FIELDS = (
    "reporting_month",
    "origin_airport_code",
    "origin_airport_id",
    "total_passengers",
    "total_seats",
    "total_departures",
)
NTAD_FIELDS = ("ARPT_ID", "ARPT_NAME", "CITY", "STATE_CODE")
ONTIME_COLUMNS = (
    "Year",
    "Month",
    "Origin",
    "OriginState",
    "DepTime",
    "DepDelay",
    "TaxiOut",
    "Cancelled",
    "Diverted",
    "Distance",
)

DEFAULT_WEIGHTS = (0.40, 0.35, 0.25)
MIN_PRIOR_PASSENGERS = 100_000
LONG_HAUL_MILES = 2500.0
TARGET_UTILIZATION = 0.85
SEATS_PER_FLIGHT = 150
DELAY_THRESHOLD_MINUTES = 15.0
SCORE_LEAD_GAP = 5.0
