import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.db_helper import get_connection


def load_merged_data(start_date: str = None, end_date: str = None) -> pd.DataFrame:
    conn = get_connection()

    query_load = "SELECT datetime, load_mw FROM load_data"
    query_weather = "SELECT datetime, temp, humidity, precip, windspeed, cloudcover, solarradiation FROM weather_data"

    if start_date and end_date:
        query_load += f" WHERE datetime >= '{start_date}' AND datetime <= '{end_date}'"
        query_weather += f" WHERE datetime >= '{start_date}' AND datetime <= '{end_date}'"

    load_df = pd.read_sql_query(query_load, conn, parse_dates=["datetime"])
    weather_df = pd.read_sql_query(query_weather, conn, parse_dates=["datetime"])
    conn.close()

    df = pd.merge(load_df, weather_df, on="datetime", how="inner")
    df = df.sort_values("datetime").reset_index(drop=True)

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, target_col: str = "load_mw") -> pd.DataFrame:
    df = df.copy()
    df["load_lag_24h"] = df[target_col].shift(24)
    df["load_lag_168h"] = df[target_col].shift(168)
    df["load_rolling_24h"] = df[target_col].rolling(24, min_periods=1).mean()
    df["load_rolling_168h"] = df[target_col].rolling(168, min_periods=1).mean()
    df["temp_lag_24h"] = df["temp"].shift(24)
    return df


def prepare_features(start_date: str = None, end_date: str = None) -> pd.DataFrame:
    df = load_merged_data(start_date, end_date)

    if df.empty:
        raise ValueError("Nema podataka za zadati period. Prvo uvezite CSV fajlove.")

    df = add_calendar_features(df)
    df = add_lag_features(df)

    # 2018 weather CSV nema solarradiation kolonu -> sve NULL; 0.0 je fizicki ispravan default
    if "solarradiation" in df.columns:
        df["solarradiation"] = pd.to_numeric(df["solarradiation"], errors="coerce").fillna(0.0)

    weather_cols = ["temp", "humidity", "precip", "windspeed", "cloudcover", "temp_lag_24h"]
    for col in weather_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val if not pd.isna(median_val) else 0.0)

    # Prvih 168 redova ima NaN zbog shift(168) - uklanjamo ih
    df = df.dropna()
    df = df.set_index("datetime")

    feature_cols = [
        "temp", "humidity", "precip", "windspeed", "cloudcover", "solarradiation",
        "hour", "day_of_week", "month", "is_weekend",
        "load_lag_24h", "load_lag_168h", "load_rolling_24h", "load_rolling_168h",
        "temp_lag_24h",
        "load_mw"
    ]
    available = [c for c in feature_cols if c in df.columns]
    df = df[available]

    return df
