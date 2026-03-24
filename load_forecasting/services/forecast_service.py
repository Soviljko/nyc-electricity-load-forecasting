import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from services.training_service import load_model_and_preparer
from utils.db_helper import get_connection


def forecast(model_id: int, weather_df: pd.DataFrame, forecast_days: int = 7) -> pd.DataFrame:
    lstm, preparer, model_info = load_model_and_preparer(model_id)
    lookback = preparer.lookback
    feature_columns = preparer.feature_columns  # redosled mora biti isti kao pri treningu!

    # Ucitaj istorijske podatke (lookback + 200 sati za lag features)
    hist_needed = lookback + 200

    conn = get_connection()
    hist_load = pd.read_sql_query(
        f"SELECT datetime, load_mw FROM load_data ORDER BY datetime DESC LIMIT {hist_needed}",
        conn, parse_dates=["datetime"]
    ).sort_values("datetime").reset_index(drop=True)

    hist_weather = pd.read_sql_query(
        f"SELECT datetime, temp, humidity, precip, windspeed, cloudcover, solarradiation "
        f"FROM weather_data ORDER BY datetime DESC LIMIT {hist_needed}",
        conn, parse_dates=["datetime"]
    ).sort_values("datetime").reset_index(drop=True)
    conn.close()

    # Izgradi feature matrice za istorijske podatke
    hist_df = pd.merge(hist_load, hist_weather, on="datetime", how="inner").sort_values("datetime")

    hist_df["hour"] = hist_df["datetime"].dt.hour
    hist_df["day_of_week"] = hist_df["datetime"].dt.dayofweek
    hist_df["month"] = hist_df["datetime"].dt.month
    hist_df["is_weekend"] = (hist_df["day_of_week"] >= 5).astype(int)
    hist_df["load_lag_24h"] = hist_df["load_mw"].shift(24)
    hist_df["load_lag_168h"] = hist_df["load_mw"].shift(168)
    hist_df["load_rolling_24h"] = hist_df["load_mw"].rolling(24, min_periods=1).mean()
    hist_df["load_rolling_168h"] = hist_df["load_mw"].rolling(168, min_periods=1).mean()
    hist_df["temp_lag_24h"] = hist_df["temp"].shift(24)

    # 2018 nema solarradiation -> 0.0 je ispravan default
    if "solarradiation" in hist_df.columns:
        hist_df["solarradiation"] = hist_df["solarradiation"].fillna(0.0)

    for col in hist_df.columns:
        if col != "datetime" and hist_df[col].isna().any():
            median_val = hist_df[col].median()
            hist_df[col] = hist_df[col].fillna(median_val if not pd.isna(median_val) else 0.0)

    hist_features = hist_df[feature_columns].values
    hist_scaled = preparer.feature_scaler.transform(hist_features)

    # Inicijalizuj klizeci prozor poslednjim lookback casovima iz istorije
    feature_buffer = list(hist_scaled[-lookback:])

    # Pratimo load i temp vrednosti za lag features
    known_loads = list(hist_df["load_mw"].values)
    known_temps = list(hist_df["temp"].values)

    # Pripremi weather podatke za prognozni period
    weather_df = weather_df.copy()
    weather_df["datetime"] = pd.to_datetime(weather_df["datetime"])
    weather_df = weather_df.sort_values("datetime").head(forecast_days * 24).reset_index(drop=True)

    if "solarradiation" in weather_df.columns:
        weather_df["solarradiation"] = weather_df["solarradiation"].fillna(0.0)
    for col in ["temp", "humidity", "precip", "windspeed", "cloudcover"]:
        if col in weather_df.columns and weather_df[col].isna().any():
            weather_df[col] = weather_df[col].fillna(weather_df[col].median())

    # Rekurzivna prognoza sat po sat
    predictions = []
    datetimes = []

    for _, row in weather_df.iterrows():
        dt = row["datetime"]
        hour = dt.hour
        dow = dt.dayofweek
        month = dt.month
        is_weekend = int(dow >= 5)

        lag_24h = known_loads[-24] if len(known_loads) >= 24 else np.mean(known_loads)
        lag_168h = known_loads[-168] if len(known_loads) >= 168 else np.mean(known_loads)
        roll_24 = np.mean(known_loads[-24:]) if len(known_loads) >= 24 else np.mean(known_loads)
        roll_168 = np.mean(known_loads[-168:]) if len(known_loads) >= 168 else np.mean(known_loads)
        temp_lag = known_temps[-24] if len(known_temps) >= 24 else row.get("temp", 10)

        feature_dict = {
            "temp": row.get("temp", 10.0),
            "humidity": row.get("humidity", 60.0),
            "precip": row.get("precip", 0.0),
            "windspeed": row.get("windspeed", 10.0),
            "cloudcover": row.get("cloudcover", 50.0),
            "solarradiation": row.get("solarradiation", 0.0),
            "hour": hour,
            "day_of_week": dow,
            "month": month,
            "is_weekend": is_weekend,
            "load_lag_24h": lag_24h,
            "load_lag_168h": lag_168h,
            "load_rolling_24h": roll_24,
            "load_rolling_168h": roll_168,
            "temp_lag_24h": temp_lag,
        }

        feature_vec = np.array([[feature_dict.get(col, 0.0) for col in feature_columns]])
        feature_scaled = preparer.feature_scaler.transform(feature_vec)[0]

        feature_buffer.append(feature_scaled)
        feature_buffer = feature_buffer[-lookback:]

        sequence = np.array(feature_buffer).reshape(1, lookback, len(feature_columns))
        # klipovati na [0,1] - sprecava ekstrapolaciju van trening opsega i feedback eksploziju
        pred_scaled = np.clip(lstm.get_predict(sequence), 0.0, 1.0)
        pred_mw = preparer.inverse_transform_target(pred_scaled)[0]
        pred_mw = max(0, round(pred_mw))  # zaokruzivanje na ceo broj, ne moze biti negativno

        predictions.append(pred_mw)
        datetimes.append(dt)

        # Prognozirana vrednost postaje lag feature za naredne sate
        known_loads.append(pred_mw)
        known_temps.append(row.get("temp", 10.0))

    result_df = pd.DataFrame({"datetime": datetimes, "predicted_load": predictions})
    _save_forecast_to_db(model_id, result_df)

    return result_df


def _save_forecast_to_db(model_id: int, result_df: pd.DataFrame):
    conn = get_connection()
    cursor = conn.cursor()
    for _, row in result_df.iterrows():
        cursor.execute(
            "INSERT INTO forecasts (model_id, forecast_datetime, predicted_load) VALUES (?, ?, ?)",
            (model_id, str(row["datetime"]), float(row["predicted_load"]))
        )
    conn.commit()
    conn.close()


def forecast_from_csv(model_id: int, weather_csv_path: str, forecast_days: int = 7) -> pd.DataFrame:
    weather_df = pd.read_csv(weather_csv_path)
    return forecast(model_id, weather_df, forecast_days)


def get_latest_forecast() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("""
        SELECT f.forecast_datetime as datetime, f.predicted_load,
               m.model_name, f.created_at
        FROM forecasts f
        JOIN trained_models m ON f.model_id = m.id
        ORDER BY f.created_at DESC, f.forecast_datetime ASC
        LIMIT 168
    """, conn, parse_dates=["datetime"])
    conn.close()
    return df


def export_forecast_csv(forecast_df: pd.DataFrame, output_path: str):
    forecast_df.to_csv(output_path, index=False, float_format="%.0f")
    print(f"Prognoza exportovana u: {output_path}")
