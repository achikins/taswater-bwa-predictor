import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import io
import time
import warnings
from typing import Dict, List, Optional

import pandas as pd
import requests

from config import DATA_RAW

# ---------------------------------------------------------------------------
# TasWater supply system coordinates (lat/lon) for SILO DataDrill API
# ---------------------------------------------------------------------------
SYSTEM_COORDS: Dict[str, Dict[str, float]] = {
    "HBT": {"lat": -42.88, "lon": 147.32},
    "LCN": {"lat": -41.44, "lon": 147.14},
    "DVP": {"lat": -41.18, "lon": 146.36},
    "BRN": {"lat": -41.05, "lon": 145.91},
    "QTN": {"lat": -42.08, "lon": 145.55},
    "STR": {"lat": -42.15, "lon": 145.33},
    "HVL": {"lat": -43.03, "lon": 147.00},
    "GVS": {"lat": -43.18, "lon": 146.93},
    "DVR": {"lat": -43.31, "lon": 147.01},
    "CGN": {"lat": -43.15, "lon": 147.07},
    "RCH": {"lat": -42.73, "lon": 147.43},
    "SRL": {"lat": -42.78, "lon": 147.56},
    "TBN": {"lat": -42.51, "lon": 147.92},
    "SWN": {"lat": -42.12, "lon": 148.07},
    "BCH": {"lat": -41.87, "lon": 148.30},
    "STH": {"lat": -41.33, "lon": 148.24},
    "DBY": {"lat": -41.15, "lon": 147.81},
    "SCT": {"lat": -41.16, "lon": 147.52},
    "GTN": {"lat": -41.10, "lon": 146.85},
    "BCF": {"lat": -41.19, "lon": 146.81},
    "WYN": {"lat": -40.99, "lon": 145.72},
    "SMT": {"lat": -40.84, "lon": 145.12},
    "STL": {"lat": -40.77, "lon": 145.29},
    "ZHN": {"lat": -41.88, "lon": 145.33},
    "RSB": {"lat": -41.78, "lon": 145.53},
    "GRM": {"lat": -42.07, "lon": 145.57},
    "HML": {"lat": -42.56, "lon": 146.83},
    "OSE": {"lat": -42.48, "lon": 146.71},
    "BTW": {"lat": -42.38, "lon": 147.01},
    "RSS": {"lat": -42.02, "lon": 147.49},
    "CPT": {"lat": -41.93, "lon": 147.49},
    "LGF": {"lat": -41.60, "lon": 147.13},
    "PRT": {"lat": -41.57, "lon": 147.18},
    "WSB": {"lat": -41.54, "lon": 146.86},
    "DLR": {"lat": -41.52, "lon": 146.65},
    "MLC": {"lat": -41.58, "lon": 146.40},
    "SHF": {"lat": -41.39, "lon": 146.33},
    "ULV": {"lat": -41.16, "lon": 146.17},
    "PGN": {"lat": -41.12, "lon": 146.07},
    "TRB": {"lat": -41.13, "lon": 146.14},
    "LTB": {"lat": -41.23, "lon": 146.42},
    "PTS": {"lat": -41.17, "lon": 146.57},
    "RLT": {"lat": -41.35, "lon": 146.48},
    "ELT": {"lat": -41.46, "lon": 146.53},
    "LNA": {"lat": -41.55, "lon": 146.32},
    "BRK": {"lat": -41.78, "lon": 147.28},
    "CNR": {"lat": -41.80, "lon": 147.43},
    "AVC": {"lat": -41.77, "lon": 147.72},
    "FGL": {"lat": -41.64, "lon": 147.98},
    "STM": {"lat": -41.58, "lon": 148.18},
    "BNB": {"lat": -41.25, "lon": 148.31},
    "FLM": {"lat": -41.40, "lon": 148.29},
    "PYG": {"lat": -41.28, "lon": 148.03},
    "GLD": {"lat": -40.99, "lon": 147.98},
    "BPT": {"lat": -41.06, "lon": 147.38},
    "RNG": {"lat": -41.22, "lon": 147.74},
    "WNL": {"lat": -41.09, "lon": 147.81},
    "LBR": {"lat": -40.05, "lon": 148.23},
    "WMK": {"lat": -39.95, "lon": 147.98},
    "CRR": {"lat": -39.93, "lon": 143.86},
}

# SILO DataDrill API endpoint
_SILO_URL = "https://www.longpaddock.qld.gov.au/cgi-bin/silo/DataDrillDataset.php"

# Columns to keep from SILO response and their renamed equivalents
_SILO_COLUMNS = {
    "rain": "rainfall_mm",
    "t.max": "max_temp_c",
    "t.min": "min_temp_c",
    "vp": "vapour_pressure_hpa",
    "evap": "evaporation_mm",
    "radn": "radiation_mj_m2",
}


def parse_silo_response(raw_text: str) -> pd.DataFrame:
    """Parse raw SILO DataDrill alldata text into a cleaned DataFrame.

    The alldata format has quoted comment/header lines followed by space-delimited
    data rows starting with an 8-digit date (YYYYMMDD).  Skips the dummy first
    line (19970526) and all quoted comment lines.  Finds the unquoted header
    line immediately before the first real data row.

    Returns an empty DataFrame if parsing fails.
    """
    try:
        all_lines = raw_text.splitlines()

        # Data lines: unquoted lines whose first token is an 8-digit number > 20000000
        data_lines = []
        header_line = None
        for i, line in enumerate(all_lines):
            stripped = line.strip()
            if not stripped or stripped.startswith('"'):
                continue
            tokens = stripped.split()
            if tokens and tokens[0].isdigit() and len(tokens[0]) == 8 and int(tokens[0]) > 20000000:
                # This is a real data row; capture header from prior unquoted lines
                if header_line is None:
                    # Search backward for unquoted lines; skip the units row (starts with '(')
                    for j in range(i - 1, -1, -1):
                        candidate = all_lines[j].strip()
                        if candidate and not candidate.startswith('"') and not candidate.startswith('('):
                            header_line = candidate
                            break
                data_lines.append(stripped)

        if not data_lines:
            warnings.warn("SILO response contained no data lines.")
            return pd.DataFrame()

        if header_line is None:
            warnings.warn("SILO response: could not find header line.")
            return pd.DataFrame()

        csv_text = header_line + "\n" + "\n".join(data_lines)
        df = pd.read_csv(
            io.StringIO(csv_text),
            sep=r"\s+",
            engine="python",
        )

        # Normalise column names to lower-case for case-insensitive matching
        df.columns = [c.strip().lower() for c in df.columns]

        # Parse date column (YYYYMMDD integer)
        date_col = next((c for c in df.columns if c.lower() == "date"), None)
        if date_col is None:
            warnings.warn("SILO response missing 'Date' column.")
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df[date_col].astype(str), format="%Y%m%d", errors="coerce")

        # Build output DataFrame keeping only desired columns
        result_cols = {"date": df["date"]}
        for silo_col, new_name in _SILO_COLUMNS.items():
            matched = next(
                (c for c in df.columns if c.lower() == silo_col.lower()), None
            )
            if matched is not None:
                result_cols[new_name] = pd.to_numeric(df[matched], errors="coerce")
            else:
                warnings.warn(f"SILO column '{silo_col}' not found in response; filling with NaN.")
                result_cols[new_name] = float("nan")

        return pd.DataFrame(result_cols)

    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Failed to parse SILO response: {exc}")
        return pd.DataFrame()


def fetch_silo_for_system(
    system_id: str,
    lat: float,
    lon: float,
    start: str,
    end: str,
    email: str,
    output_dir: Path,
    delay_seconds: float = 1.5,
) -> pd.DataFrame:
    """Fetch daily SILO weather data for a single supply system.

    Checks for a cached CSV file at output_dir/silo_{system_id}.csv before
    calling the API.  Retries up to 3 times with exponential backoff on
    failure.  Saves the parsed result to disk and returns it as a DataFrame.
    """
    output_dir = Path(output_dir)
    cache_path = output_dir / f"silo_{system_id}.csv"

    # --- Cache hit ---
    if cache_path.exists():
        df = pd.read_csv(cache_path, parse_dates=["date"])
        return df

    print(f"  Fetching SILO [{system_id}] lat={lat} lon={lon}...")

    params = {
        "lat": lat,
        "lon": lon,
        "start": start,
        "finish": end,
        "format": "alldata",
        "username": email,
        "password": "apirequest",
        "comment": "aquaguard",
    }

    df = pd.DataFrame()
    max_retries = 3

    for attempt in range(max_retries):
        try:
            response = requests.get(_SILO_URL, params=params, timeout=30)
            response.raise_for_status()
            df = parse_silo_response(response.text)
            break
        except Exception as exc:  # noqa: BLE001
            wait = 2 ** (attempt + 1)  # 2, 4, 8 seconds
            if attempt < max_retries - 1:
                print(
                    f"    WARNING: attempt {attempt + 1}/{max_retries} failed for "
                    f"[{system_id}]: {exc}. Retrying in {wait}s..."
                )
                time.sleep(wait)
            else:
                print(
                    f"    WARNING: all {max_retries} attempts failed for [{system_id}]: {exc}. "
                    "Returning empty DataFrame."
                )
                return pd.DataFrame()

    if df.empty:
        print(f"    WARNING: No data returned for [{system_id}].")
        return df

    df["system_id"] = system_id

    # Reorder so system_id is first
    cols = ["system_id"] + [c for c in df.columns if c != "system_id"]
    df = df[cols]

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)

    time.sleep(delay_seconds)
    return df


def fetch_all_systems(
    systems: List[Dict[str, str]],
    coords: Dict[str, Dict[str, float]],
    start: str,
    end: str,
    email: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Fetch SILO weather data for all supply systems and save a combined CSV.

    Parameters
    ----------
    systems:
        List of dicts with 'id' and 'name' keys (typically read from
        synthetic_taswater_systems.csv).
    coords:
        Mapping of system_id -> {'lat': float, 'lon': float}.
    start / end:
        Date range in YYYYMMDD format.
    email:
        Email address used as SILO API username.
    output_dir:
        Directory where per-system CSV files are cached.  The combined output
        is written one level up at output_dir/../silo_weather_raw.csv.
    """
    output_dir = Path(output_dir)
    n_total = len(systems)
    frames: List[pd.DataFrame] = []
    n_success = 0

    for i, system in enumerate(systems):
        system_id = system["id"]
        name = system.get("name", system_id)

        print(f"Fetching SILO for system {i + 1}/{n_total}: {name} ({system_id})...")

        if system_id not in coords:
            print(f"  WARNING: No coordinates found for system '{system_id}'. Skipping.")
            continue

        lat = coords[system_id]["lat"]
        lon = coords[system_id]["lon"]

        df = fetch_silo_for_system(
            system_id=system_id,
            lat=lat,
            lon=lon,
            start=start,
            end=end,
            email=email,
            output_dir=output_dir,
            delay_seconds=1.5,
        )

        if not df.empty:
            frames.append(df)
            n_success += 1

    if frames:
        combined = pd.concat(frames, ignore_index=True)
    else:
        combined = pd.DataFrame()

    combined_path = output_dir.parent / "silo_weather_raw.csv"
    combined.to_csv(combined_path, index=False)

    print(f"SILO fetch complete. {n_success}/{n_total} systems fetched successfully.")
    return combined


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()

    # Load system list
    systems_csv = DATA_RAW / "synthetic_taswater_systems.csv"
    systems_df = pd.read_csv(systems_csv)
    systems = systems_df[["system_id", "name"]].rename(columns={"system_id": "id"}).to_dict("records")

    email = os.getenv("SILO_EMAIL", "aquaguard@project.com")

    fetch_all_systems(
        systems=systems,
        coords=SYSTEM_COORDS,
        start="20150101",
        end="20241231",
        email=email,
        output_dir=DATA_RAW,
    )
