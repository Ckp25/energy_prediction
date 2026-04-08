import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry

# Berlin coordinates — representative grid node for Germany
LATITUDE = 52.52
LONGITUDE = 13.41

# Setup client with cache + retry
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical weather actuals from Open-Meteo archive API.
    Use this for backfill and training data.
    
    Args:
        start_date: "YYYY-MM-DD"
        end_date:   "YYYY-MM-DD"
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "apparent_temperature",
            "wind_speed_10m",
            "direct_radiation",
            "cloud_cover",
            "relative_humidity_2m"
        ],
        "timezone": "UTC"
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    hourly_data = {
        "timestamp": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "temperature_2m":        hourly.Variables(0).ValuesAsNumpy(),
        "apparent_temperature":  hourly.Variables(1).ValuesAsNumpy(),
        "wind_speed_10m":        hourly.Variables(2).ValuesAsNumpy(),
        "solar_radiation":       hourly.Variables(3).ValuesAsNumpy(),
        "cloud_cover":           hourly.Variables(4).ValuesAsNumpy(),
        "relative_humidity_2m":  hourly.Variables(5).ValuesAsNumpy(),
    }

    df = pd.DataFrame(hourly_data)
    df = df.set_index("timestamp")
    return df


def fetch_weather_forecast() -> pd.DataFrame:
    """
    Fetch tomorrow's weather forecast from Open-Meteo forecast API.
    Use this at inference time — NOT for training.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": [
            "temperature_2m",
            "apparent_temperature",
            "wind_speed_10m",
            "direct_radiation",
            "cloud_cover",
            "relative_humidity_2m"
        ],
        "forecast_days": 2,  # today + tomorrow
        "timezone": "UTC"
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()

    hourly_data = {
        "timestamp": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "temperature_2m":        hourly.Variables(0).ValuesAsNumpy(),
        "apparent_temperature":  hourly.Variables(1).ValuesAsNumpy(),
        "wind_speed_10m":        hourly.Variables(2).ValuesAsNumpy(),
        "solar_radiation":       hourly.Variables(3).ValuesAsNumpy(),
        "cloud_cover":           hourly.Variables(4).ValuesAsNumpy(),
        "relative_humidity_2m":  hourly.Variables(5).ValuesAsNumpy(),
    }

    df = pd.DataFrame(hourly_data)
    df = df.set_index("timestamp")
    return df


if __name__ == "__main__":
    from pathlib import Path

    # 2 years of historical backfill
    START_DATE = "2023-01-01"
    END_DATE   = "2024-12-31"

    print(f"Fetching historical weather {START_DATE} to {END_DATE}...")
    df_historical = fetch_historical_weather(START_DATE, END_DATE)

    # Save to raw folder
    raw_path = Path("data/raw/weather")
    raw_path.mkdir(parents=True, exist_ok=True)

    out_path = raw_path / "weather_historical_2023_2024.parquet"
    df_historical.to_parquet(out_path)

    print(f"Saved {len(df_historical)} rows to {out_path}")
    print(f"Date range: {df_historical.index.min()} → {df_historical.index.max()}")
    print(f"\nPreview:")
    print(df_historical.head())