"""
merge_real_data.py
------------------
AquaGuard Phase 1B — Merge real data sources into unified dataset.

Loads synthetic Phase 1 data and replaces/augments with:
  - Real SILO weather (rainfall, temperature, additional variables)
  - Real NRE river flow (where available)
  - Real TasWater BWA history from PDFs

Run from aquaguard/ directory:
    python src/data/merge_real_data.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from config import DATA_RAW, DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_synthetic(path: Path) -> pd.DataFrame:
    """Load Phase 1 synthetic daily dataset."""
    print(f"Loading synthetic data ({path})...")
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"  -> {len(df):,} rows, {df['system_id'].nunique()} systems")
    return df


def load_silo(path: Path) -> pd.DataFrame:
    """Load SILO real weather data."""
    if not path.exists():
        print(f"WARNING: SILO file not found at {path}. Weather will remain synthetic.")
        return pd.DataFrame()
    print(f"Loading SILO weather ({path})...")
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"  -> {len(df):,} rows, {df['system_id'].nunique()} systems")
    return df


def load_nre(path: Path) -> pd.DataFrame:
    """Load NRE river flow data."""
    if not path.exists():
        print(f"WARNING: NRE file not found at {path}. River flow will remain synthetic.")
        return pd.DataFrame()
    print(f"Loading NRE river flow ({path})...")
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"  -> {len(df):,} rows, {df['system_id'].nunique()} systems")
    return df


def load_bwa_history(path: Path) -> pd.DataFrame:
    """Load TasWater BWA history from extracted PDFs."""
    if not path.exists():
        print(f"WARNING: BWA history file not found at {path}. bwa_confirmed will be 0.")
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        print("WARNING: BWA history file is empty.")
        return df
    print(f"Loading BWA history ({path})...")
    print(f"  -> {len(df)} BWA events across {df['system_name'].nunique() if 'system_name' in df.columns else '?'} systems")
    return df

# ---------------------------------------------------------------------------
# Weather replacement
# ---------------------------------------------------------------------------

def replace_weather(synthetic: pd.DataFrame, silo: pd.DataFrame) -> pd.DataFrame:
    """
    Replace synthetic weather columns with real SILO values.
    Returns merged DataFrame with real_weather flag column.
    """
    if silo.empty:
        synthetic["real_weather"] = 0
        synthetic["vapour_pressure_hpa"] = np.nan
        synthetic["evaporation_mm"] = np.nan
        synthetic["radiation_mj_m2"] = np.nan
        return synthetic

    silo_cols = ["system_id", "date", "rainfall_mm", "max_temp_c", "min_temp_c",
                 "vapour_pressure_hpa", "evaporation_mm", "radiation_mj_m2"]
    available = [c for c in silo_cols if c in silo.columns]
    silo_sub = silo[available].copy()
    silo_sub["real_weather"] = 1

    # Drop synthetic weather columns that will be replaced
    replace_cols = ["rainfall_mm", "max_temp_c", "min_temp_c"]
    drop_cols = [c for c in replace_cols if c in synthetic.columns and c in available]
    merged = synthetic.drop(columns=drop_cols)

    merged = merged.merge(silo_sub, on=["system_id", "date"], how="left")
    merged["real_weather"] = merged["real_weather"].fillna(0).astype(int)

    # Fill any new columns that may be missing
    for col in ["vapour_pressure_hpa", "evaporation_mm", "radiation_mj_m2"]:
        if col not in merged.columns:
            merged[col] = np.nan

    n_real = merged["real_weather"].sum()
    pct = n_real / len(merged) * 100
    print(f"  Weather replacement: {n_real:,}/{len(merged):,} rows have real SILO data ({pct:.1f}%)")
    return merged


# ---------------------------------------------------------------------------
# River flow replacement
# ---------------------------------------------------------------------------

def replace_river_flow(df: pd.DataFrame, nre: pd.DataFrame) -> pd.DataFrame:
    """
    Replace synthetic river_flow_ml_day with real NRE values where available.
    Adds river_flow_source and real_river_flow columns.
    """
    if nre.empty:
        df["river_flow_source"] = "synthetic"
        df["real_river_flow"] = 0
        return df

    nre_sub = nre[["system_id", "date", "river_flow_ml_day"]].copy()
    nre_sub = nre_sub.rename(columns={"river_flow_ml_day": "nre_flow"})
    nre_sub["real_river_flow"] = nre_sub["nre_flow"].notna().astype(int)

    df = df.merge(nre_sub, on=["system_id", "date"], how="left")

    # Where real NRE data exists, use it; otherwise keep synthetic
    has_real = df["nre_flow"].notna() & (df["real_river_flow"] == 1)
    df.loc[has_real, "river_flow_ml_day"] = df.loc[has_real, "nre_flow"]
    df["river_flow_source"] = np.where(has_real, "real", "synthetic")
    df["real_river_flow"] = df["real_river_flow"].fillna(0).astype(int)
    df = df.drop(columns=["nre_flow"])

    n_real = has_real.sum()
    pct = n_real / len(df) * 100
    print(f"  River flow: {n_real:,}/{len(df):,} rows have real NRE data ({pct:.1f}%)")
    return df


# ---------------------------------------------------------------------------
# BWA confirmation
# ---------------------------------------------------------------------------

def _parse_date_flexible(val: str) -> pd.Timestamp | None:
    """Try to parse a date string flexibly."""
    if not isinstance(val, str) or not val.strip():
        return None
    for fmt in ["%d/%m/%Y", "%d %B %Y", "%B %d %Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y"]:
        try:
            return pd.to_datetime(val.strip(), format=fmt)
        except Exception:
            pass
    try:
        return pd.to_datetime(val.strip(), dayfirst=True)
    except Exception:
        return None


# Mapping from BWA history system names to system_ids (best-effort fuzzy map)
_NAME_TO_ID: dict[str, str] = {
    "hobart": "HBT", "launceston": "LCN", "devonport": "DVP", "burnie": "BRN",
    "queenstown": "QTN", "strahan": "STR", "huonville": "HVL", "geeveston": "GVS",
    "dover": "DVR", "cygnet": "CGN", "richmond": "RCH", "sorell": "SRL",
    "triabunna": "TBN", "swansea": "SWN", "bicheno": "BCH", "st helens": "STH",
    "derby": "DBY", "scottsdale": "SCT", "george town": "GTN", "beaconsfield": "BCF",
    "wynyard": "WYN", "smithton": "SMT", "stanley": "STL", "zeehan": "ZHN",
    "rosebery": "RSB", "gormanston": "GRM", "hamilton": "HML", "ouse": "OSE",
    "bothwell": "BTW", "ross": "RSS", "campbell town": "CPT", "longford": "LGF",
    "perth": "PRT", "westbury": "WSB", "deloraine": "DLR", "mole creek": "MLC",
    "sheffield": "SHF", "ulverstone": "ULV", "penguin": "PGN", "turners beach": "TRB",
    "latrobe": "LTB", "port sorell": "PTS", "railton": "RLT", "elizabeth town": "ELT",
    "liena": "LNA", "bracknell": "BRK", "conara": "CNR", "avoca": "AVC",
    "fingal": "FGL", "st marys": "STM", "binalong bay": "BNB", "falmouth": "FLM",
    "pyengana": "PYG", "gladstone": "GLD", "bridport": "BPT", "ringarooma": "RNG",
    "winnaleah": "WNL", "lady barron": "LBR", "whitemark": "WMK", "currie": "CRR",
}


def _name_to_system_id(name: str) -> str | None:
    if not isinstance(name, str):
        return None
    key = name.lower().strip()
    return _NAME_TO_ID.get(key)


def add_bwa_confirmed(df: pd.DataFrame, bwa_history: pd.DataFrame) -> pd.DataFrame:
    """
    Mark dates falling within a confirmed BWA period as bwa_confirmed=1.
    Uses start_date_raw and end_date_raw from the BWA history CSV.
    """
    df["bwa_confirmed"] = 0

    if bwa_history.empty or "system_name" not in bwa_history.columns:
        print("  BWA confirmation: no history available, bwa_confirmed=0 for all rows")
        return df

    confirmed = 0
    for _, row in bwa_history.iterrows():
        system_id = _name_to_system_id(str(row.get("system_name", "")))
        if system_id is None:
            continue
        start = _parse_date_flexible(str(row.get("start_date_raw", "")))
        end = _parse_date_flexible(str(row.get("end_date_raw", "")))
        if start is None:
            continue
        if end is None:
            end = start + pd.Timedelta(days=7)  # assume 1 week if no end date

        mask = (
            (df["system_id"] == system_id) &
            (df["date"] >= start) &
            (df["date"] <= end)
        )
        n = mask.sum()
        if n > 0:
            df.loc[mask, "bwa_confirmed"] = 1
            confirmed += n

    print(f"  BWA confirmation: {confirmed:,} system-days marked as bwa_confirmed=1")
    return df


# ---------------------------------------------------------------------------
# Rolling rainfall recalibration
# ---------------------------------------------------------------------------

def recalibrate_rolling_rainfall(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute rolling rainfall windows using real SILO rainfall values."""
    print("  Recalibrating rolling rainfall from real SILO data...")
    df = df.sort_values(["system_id", "date"]).copy()

    def rolling_sums(grp: pd.DataFrame) -> pd.DataFrame:
        r = grp["rainfall_mm"]
        grp["rainfall_3day_mm"]  = r.rolling(3,  min_periods=1).sum()
        grp["rainfall_7day_mm"]  = r.rolling(7,  min_periods=1).sum()
        grp["rainfall_14day_mm"] = r.rolling(14, min_periods=1).sum()
        grp["rainfall_30day_mm"] = r.rolling(30, min_periods=1).sum()
        return grp

    df = df.groupby("system_id", group_keys=False).apply(rolling_sums)
    return df


# ---------------------------------------------------------------------------
# Final column ordering
# ---------------------------------------------------------------------------

FINAL_COLUMNS = [
    "system_id", "system_name", "region", "date", "year", "month", "day_of_year",
    "season", "is_summer", "is_winter",
    "rainfall_mm", "max_temp_c", "min_temp_c",
    "vapour_pressure_hpa", "evaporation_mm", "radiation_mj_m2",
    "rainfall_3day_mm", "rainfall_7day_mm", "rainfall_14day_mm", "rainfall_30day_mm",
    "river_flow_ml_day", "river_flow_source",
    "turbidity_ntu", "chlorine_residual_mg_l", "ph_level", "ecoli_cfu_100ml",
    "population", "catchment_type", "system_age_years", "treatment_type",
    "infra_score",
    "bwa_next_7d", "bwa_confirmed",
    "real_weather", "real_river_flow",
    "risk_score_latent",
]


def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reorder columns to match the specified schema, adding any missing ones as NaN."""
    for col in FINAL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    extra = [c for c in df.columns if c not in FINAL_COLUMNS]
    if extra:
        print(f"  Dropping extra columns not in schema: {extra}")
    return df[FINAL_COLUMNS]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def merge_and_save() -> pd.DataFrame:
    """
    Merge all data sources and save to data/processed/aquaguard_merged.csv.
    Returns the merged DataFrame.
    """
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # Load all sources
    synthetic = load_synthetic(DATA_RAW / "synthetic_taswater_daily.csv")
    silo      = load_silo(DATA_RAW / "silo_weather_raw.csv")
    nre       = load_nre(DATA_RAW / "nre_river_flow_raw.csv")
    bwa       = load_bwa_history(DATA_RAW / "taswater_bwa_history.csv")

    print("\nMerging data sources...")

    # Step 1: replace weather
    merged = replace_weather(synthetic, silo)

    # Step 2: replace river flow
    merged = replace_river_flow(merged, nre)

    # Step 3: add BWA confirmation
    merged = add_bwa_confirmed(merged, bwa)

    # Step 4: recalibrate rolling rainfall with real data
    if not silo.empty and merged["real_weather"].sum() > 0:
        merged = recalibrate_rolling_rainfall(merged)
    else:
        print("  Skipping rolling rainfall recalibration (no real weather data)")

    # Step 5: reorder columns
    merged = reorder_columns(merged)
    merged = merged.sort_values(["system_id", "date"]).reset_index(drop=True)

    # Step 6: validate basic stats
    n_rows = len(merged)
    n_systems = merged["system_id"].nunique()
    real_wx_pct = merged["real_weather"].mean() * 100
    real_flow_pct = merged["real_river_flow"].mean() * 100
    confirmed_bwa = int(merged["bwa_confirmed"].sum())

    print(f"\nMerge complete:")
    print(f"  Total rows: {n_rows:,}")
    print(f"  Systems: {n_systems}")
    print(f"  Real weather coverage: {real_wx_pct:.1f}%")
    print(f"  Real river flow coverage: {real_flow_pct:.1f}%")
    print(f"  Confirmed BWA system-days: {confirmed_bwa:,}")

    # Save
    out_path = DATA_PROCESSED / "aquaguard_merged.csv"
    merged.to_csv(out_path, index=False)
    print(f"\nSaved merged dataset to: {out_path}")

    return merged


if __name__ == "__main__":
    merge_and_save()
