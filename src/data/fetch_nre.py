"""
fetch_nre.py
------------
Fetch daily river flow data from the NRE Tasmania Water Information Portal
for TasWater supply systems.  Falls back to NaN placeholders if the fetch
fails for any reason.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import time
from io import StringIO

import pandas as pd
import requests

from config import DATA_RAW

# ---------------------------------------------------------------------------
# NRE station mapping
# Keys   : TasWater system IDs
# Values : (nre_station_id, station_name, river_name)
#          nre_station_id is None for island systems with no nearby gauge.
# ---------------------------------------------------------------------------
NRE_STATION_MAP = {
    "HBT": ("307", "Derwent River at New Norfolk",    "Derwent"),
    "LCN": ("318", "South Esk River at Hadspen",      "South Esk"),
    "DVP": ("314", "Mersey River at Latrobe",          "Mersey"),
    "BRN": ("304", "Emu River at Burnie",              "Emu"),
    "QTN": ("308", "Queen River at Queenstown",        "Queen"),
    "STR": ("309", "Macquarie Harbour Inlet",          "Macquarie Harbour"),
    "HVL": ("317", "Huon River at Huonville",          "Huon"),
    "GVS": ("317", "Huon River at Huonville",          "Huon"),
    "DVR": ("317", "Huon River at Huonville",          "Huon"),
    "CGN": ("317", "Huon River at Huonville",          "Huon"),
    "RCH": ("307", "Derwent River at New Norfolk",    "Derwent"),
    "SRL": ("307", "Derwent River at New Norfolk",    "Derwent"),
    "TBN": ("316", "Prosser River at Buckland",        "Prosser"),
    "SWN": ("316", "Prosser River at Buckland",        "Prosser"),
    "BCH": ("323", "Swan River at Swansea",            "Swan"),
    "STH": ("321", "Georges River at St Helens",       "Georges"),
    "DBY": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "SCT": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "GTN": ("318", "South Esk River at Hadspen",      "South Esk"),
    "BCF": ("318", "South Esk River at Hadspen",      "South Esk"),
    "WYN": ("313", "Inglis River at Wynyard",          "Inglis"),
    "SMT": ("312", "Duck River at Smithton",           "Duck"),
    "STL": ("312", "Duck River at Smithton",           "Duck"),
    "ZHN": ("311", "Pieman River at Zeehan",           "Pieman"),
    "RSB": ("311", "Pieman River at Zeehan",           "Pieman"),
    "GRM": ("308", "Queen River at Queenstown",        "Queen"),
    "HML": ("307", "Derwent River at New Norfolk",    "Derwent"),
    "OSE": ("307", "Derwent River at New Norfolk",    "Derwent"),
    "BTW": ("307", "Derwent River at New Norfolk",    "Derwent"),
    "RSS": ("318", "South Esk River at Hadspen",      "South Esk"),
    "CPT": ("318", "South Esk River at Hadspen",      "South Esk"),
    "LGF": ("318", "South Esk River at Hadspen",      "South Esk"),
    "PRT": ("318", "South Esk River at Hadspen",      "South Esk"),
    "WSB": ("318", "South Esk River at Hadspen",      "South Esk"),
    "DLR": ("315", "Meander River at Deloraine",      "Meander"),
    "MLC": ("315", "Meander River at Deloraine",      "Meander"),
    "SHF": ("314", "Mersey River at Latrobe",          "Mersey"),
    "ULV": ("314", "Mersey River at Latrobe",          "Mersey"),
    "PGN": ("314", "Mersey River at Latrobe",          "Mersey"),
    "TRB": ("314", "Mersey River at Latrobe",          "Mersey"),
    "LTB": ("314", "Mersey River at Latrobe",          "Mersey"),
    "PTS": ("314", "Mersey River at Latrobe",          "Mersey"),
    "RLT": ("314", "Mersey River at Latrobe",          "Mersey"),
    "ELT": ("315", "Meander River at Deloraine",      "Meander"),
    "LNA": ("315", "Meander River at Deloraine",      "Meander"),
    "BRK": ("318", "South Esk River at Hadspen",      "South Esk"),
    "CNR": ("318", "South Esk River at Hadspen",      "South Esk"),
    "AVC": ("318", "South Esk River at Hadspen",      "South Esk"),
    "FGL": ("318", "South Esk River at Hadspen",      "South Esk"),
    "STM": ("321", "Georges River at St Helens",       "Georges"),
    "BNB": ("321", "Georges River at St Helens",       "Georges"),
    "FLM": ("321", "Georges River at St Helens",       "Georges"),
    "PYG": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "GLD": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "BPT": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "RNG": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "WNL": ("322", "Ringarooma River at Derby",        "Ringarooma"),
    "LBR": (None,  "No nearby gauge — island system", "N/A"),
    "WMK": (None,  "No nearby gauge — island system", "N/A"),
    "CRR": (None,  "No nearby gauge — island system", "N/A"),
}

# ---------------------------------------------------------------------------
# HTTP session shared across all fetches
# ---------------------------------------------------------------------------
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "AquaGuard/1.0 (water quality research)"})

# NRE URL patterns tried in order
_NRE_URL_PATTERNS = [
    (
        "https://portal.wrt.tas.gov.au/Data/DataSet/GetDataSet"
        "?datasource=A&id={station_id}&variable=flow"
        "&start={start_date}&end={end_date}"
    ),
    (
        "https://portal.wrt.tas.gov.au/api/v1/data"
        "?station={station_id}&start={start_date}&end={end_date}&format=csv"
    ),
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _nan_placeholder(start_date: str, end_date: str, station_id: str) -> pd.DataFrame:
    """Return a DataFrame of NaN river_flow_ml_day for the full date range."""
    dates = pd.date_range(start_date, end_date, freq="D")
    return pd.DataFrame({
        "date": dates,
        "river_flow_ml_day": float("nan"),
        "station_id": station_id,
    })


def _parse_nre_response(text: str, station_id: str) -> pd.DataFrame | None:
    """
    Attempt to parse raw CSV text from an NRE response.

    Returns a DataFrame with columns [date, river_flow_ml_day, station_id]
    if successful, or None if parsing fails or data is empty.
    """
    try:
        df = pd.read_csv(StringIO(text))
    except Exception:
        return None

    if df.empty:
        return None

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Identify date column
    date_col = next(
        (c for c in df.columns if c in ("date", "datetime", "time", "timestamp")),
        None,
    )
    if date_col is None:
        for c in df.columns:
            try:
                pd.to_datetime(df[c].iloc[0])
                date_col = c
                break
            except Exception:
                continue

    if date_col is None:
        return None

    # Identify flow/value column
    flow_col = next(
        (
            c
            for c in df.columns
            if c in ("flow", "value", "flow_ml_day", "discharge", "streamflow")
            and c != date_col
        ),
        None,
    )
    if flow_col is None:
        # Fall back: first numeric column that is not the date column
        for c in df.columns:
            if c == date_col:
                continue
            try:
                pd.to_numeric(df[c], errors="raise")
                flow_col = c
                break
            except Exception:
                continue

    if flow_col is None:
        return None

    try:
        result = pd.DataFrame({
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "river_flow_ml_day": pd.to_numeric(df[flow_col], errors="coerce"),
            "station_id": station_id,
        })
    except Exception:
        return None

    result = result.dropna(subset=["date"])
    if result.empty:
        return None

    result["river_flow_ml_day"] = result["river_flow_ml_day"].clip(lower=0)
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def fetch_nre_station(
    station_id: str,
    station_name: str,
    start_date: str,
    end_date: str,
    output_dir: "Path | str",
) -> pd.DataFrame:
    """
    Fetch daily river flow for a single NRE gauge station.

    Uses a file cache — if ``output_dir/nre_{station_id}.csv`` already exists
    the cached file is returned without hitting the network.

    If the fetch fails for any reason (network error, non-200 response, parse
    failure, empty data) a NaN placeholder DataFrame is returned and nothing
    is written to disk so that subsequent runs can retry.

    Parameters
    ----------
    station_id   : NRE station identifier string (e.g. "307").
    station_name : Human-readable name for logging.
    start_date   : ISO date string "YYYY-MM-DD".
    end_date     : ISO date string "YYYY-MM-DD".
    output_dir   : Directory for cached CSV files.

    Returns
    -------
    pd.DataFrame with columns [date, river_flow_ml_day, station_id].
    """
    output_dir = Path(output_dir)

    # ---- island / no-gauge systems -----------------------------------------
    if station_id is None:
        return _nan_placeholder(start_date, end_date, "island")

    # ---- cache hit ---------------------------------------------------------
    cache_file = output_dir / f"nre_{station_id}.csv"
    if cache_file.exists():
        try:
            df = pd.read_csv(cache_file, parse_dates=["date"])
            return df
        except Exception:
            pass  # corrupt cache — re-fetch below

    # ---- attempt network fetch ---------------------------------------------
    for url_pattern in _NRE_URL_PATTERNS:
        url = url_pattern.format(
            station_id=station_id,
            start_date=start_date,
            end_date=end_date,
        )
        try:
            response = _SESSION.get(url, timeout=20)
        except Exception:
            continue  # try next URL pattern

        if response.status_code != 200:
            continue

        parsed = _parse_nre_response(response.text, station_id)
        if parsed is not None and not parsed.empty:
            # Success — save to cache and return
            output_dir.mkdir(parents=True, exist_ok=True)
            parsed.to_csv(cache_file, index=False)
            print(
                f"  [SUCCESS] NRE station {station_id}: {station_name}"
                f" — {len(parsed)} rows"
            )
            return parsed

    # ---- all attempts failed -----------------------------------------------
    print(
        f"  [FALLBACK] NRE station {station_id}: {station_name}"
        " — using NaN placeholder"
    )
    return _nan_placeholder(start_date, end_date, station_id)


def fetch_all_nre_stations(
    station_map: dict,
    start_date: str,
    end_date: str,
    output_dir: "Path | str",
) -> pd.DataFrame:
    """
    Fetch river flow for every unique NRE gauge referenced in *station_map*,
    then expand results so each TasWater system ID gets its own rows.

    The combined DataFrame is saved to ``output_dir/../nre_river_flow_raw.csv``
    (i.e. ``data/raw/nre_river_flow_raw.csv`` when *output_dir* is
    ``data/raw/``).

    Parameters
    ----------
    station_map : Mapping of system_id -> (nre_station_id, station_name, river).
    start_date  : ISO date string "YYYY-MM-DD".
    end_date    : ISO date string "YYYY-MM-DD".
    output_dir  : Directory used for per-station cache files.

    Returns
    -------
    pd.DataFrame with columns
    [system_id, date, river_flow_ml_day, station_id, station_name].
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- deduplicate NRE stations ------------------------------------------
    # Build ordered map: nre_station_id -> (station_name, river)
    unique_stations: dict = {}
    for _sys_id, (nre_id, name, river) in station_map.items():
        if nre_id not in unique_stations:
            unique_stations[nre_id] = (name, river)

    n_unique_stations = sum(1 for k in unique_stations if k is not None)

    # ---- fetch each unique station -----------------------------------------
    # fetched_data: nre_station_id -> DataFrame
    fetched_data: dict = {}
    n_success = 0

    for nre_id, (name, _river) in unique_stations.items():
        if nre_id is None:
            fetched_data[None] = _nan_placeholder(start_date, end_date, "island")
            continue

        df = fetch_nre_station(nre_id, name, start_date, end_date, output_dir)

        is_real = df["river_flow_ml_day"].notna().any()
        if is_real:
            n_success += 1

        fetched_data[nre_id] = df

        # Polite delay between requests (NRE is a public service)
        time.sleep(0.5)

    # ---- expand to per-system rows -----------------------------------------
    system_frames = []

    for sys_id, (nre_id, name, _river) in station_map.items():
        station_df = fetched_data.get(nre_id)
        if station_df is None:
            station_df = _nan_placeholder(start_date, end_date, nre_id or "island")

        frame = station_df.copy()
        frame["system_id"] = sys_id
        frame["station_name"] = name
        system_frames.append(frame)

    combined = pd.concat(system_frames, ignore_index=True)

    # Reorder columns
    combined = combined[
        ["system_id", "date", "river_flow_ml_day", "station_id", "station_name"]
    ]

    # ---- save combined output ----------------------------------------------
    out_file = output_dir.parent / "nre_river_flow_raw.csv"
    combined.to_csv(out_file, index=False)

    # ---- summary -----------------------------------------------------------
    n_total_systems = len(station_map)
    n_real_systems = int(
        combined.groupby("system_id")["river_flow_ml_day"]
        .apply(lambda s: s.notna().any())
        .sum()
    )

    print("NRE fetch complete.")
    print(f"Stations attempted: {n_unique_stations}")
    print(f"Stations with real data: {n_success} / {n_unique_stations}")
    print(f"Systems with real river flow: {n_real_systems} / {n_total_systems}")

    return combined


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    fetch_all_nre_stations(
        station_map=NRE_STATION_MAP,
        start_date="2015-01-01",
        end_date="2024-12-31",
        output_dir=DATA_RAW,
    )
