import requests
import pandas as pd
from pathlib import Path

# SMARD API base URL
BASE_URL = "https://www.smard.de/app/chart_data"

# Filter codes
TOTAL_LOAD = 410  # Stromverbrauch: Gesamt (Netzlast) — total grid load

REGION = "DE"
RESOLUTION = "hour"


def get_available_timestamps() -> list:
    """
    Fetch all available hourly timestamps from SMARD.
    Each timestamp marks the start of a data chunk.
    """
    url = f"{BASE_URL}/{TOTAL_LOAD}/{REGION}/index_{RESOLUTION}.json"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.json()["timestamps"]


def fetch_chunk(timestamp: int) -> pd.DataFrame:
    """
    Fetch one chunk of hourly load data starting at the given timestamp.
    SMARD returns data in weekly chunks.
    """
    url = (
        f"{BASE_URL}/{TOTAL_LOAD}/{REGION}/"
        f"{TOTAL_LOAD}_{REGION}_{RESOLUTION}_{timestamp}.json"
    )
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    series = response.json().get("series", [])
    if not series:
        return pd.DataFrame()

    df = pd.DataFrame(series, columns=["timestamp_ms", "load_mw"])
    df = df.dropna(subset=["load_mw"])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp_ms"])
    df = df.set_index("timestamp")
    return df


def fetch_historical_load(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch hourly actual load data for Germany between start_date and end_date.

    Args:
        start_date: "YYYY-MM-DD"
        end_date:   "YYYY-MM-DD"
    """
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts   = pd.Timestamp(end_date,   tz="UTC")

    print("Fetching available timestamps from SMARD...")
    all_timestamps = get_available_timestamps()

    # Filter to only timestamps within our range
    relevant = [
        ts for ts in all_timestamps
        if start_ts <= pd.to_datetime(ts, unit="ms", utc=True) <= end_ts
    ]

    print(f"Found {len(relevant)} chunks to fetch...")
    chunks = []
    for i, ts in enumerate(relevant):
        print(f"  Fetching chunk {i+1}/{len(relevant)}...", end="\r")
        chunk = fetch_chunk(ts)
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No data returned for the given date range.")

    df = pd.concat(chunks).sort_index()
    df = df[start_ts:end_ts]
    df = df[~df.index.duplicated(keep="first")]
    return df


if __name__ == "__main__":
    START_DATE = "2023-01-01"
    END_DATE   = "2024-12-31"

    print(f"Fetching SMARD load data {START_DATE} to {END_DATE}...")
    df = fetch_historical_load(START_DATE, END_DATE)

    out_path = Path("data/raw/entso_e")
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / "load_historical_2023_2024.parquet"
    df.to_parquet(out_file)

    print(f"\nSaved {len(df)} rows to {out_file}")
    print(f"Date range: {df.index.min()} → {df.index.max()}")
    print(f"\nPreview:")
    print(df.head(10))