import os
import glob
import pandas as pd
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.db_helper import get_connection, init_db

NYC_ZONE = "N.Y.C."


def import_load_csvs(folder_path: str) -> dict:
    init_db()

    csv_files = glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True)
    csv_files += glob.glob(os.path.join(folder_path, "*.csv"))
    csv_files = list(set(csv_files))

    if not csv_files:
        return {"error": "Nisu pronadjeni CSV fajlovi u folderu."}

    all_dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if "Name" in df.columns:
                df = df[df["Name"] == NYC_ZONE]
            if len(df) > 0:
                all_dfs.append(df)
        except Exception as e:
            print(f"Greska pri citanju {f}: {e}")
            continue

    if not all_dfs:
        return {"error": "Nisu pronadjeni podaci za N.Y.C. zonu."}

    combined = pd.concat(all_dfs, ignore_index=True)

    combined["Time Stamp"] = pd.to_datetime(combined["Time Stamp"], dayfirst=False, errors="coerce")
    combined = combined.dropna(subset=["Time Stamp"])
    combined = combined.set_index("Time Stamp")
    combined = combined.sort_index()

    # Agregacija 5min -> 1h
    hourly = combined["Load"].resample("h").mean().dropna()
    hourly.index = hourly.index.strftime("%Y-%m-%d %H:%M:%S")

    data = [(dt, round(float(v), 2)) for dt, v in hourly.items()]
    total = len(data)

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM load_data")
    before = cursor.fetchone()[0]
    cursor.executemany("INSERT OR IGNORE INTO load_data (datetime, load_mw) VALUES (?, ?)", data)
    cursor.execute("SELECT COUNT(*) FROM load_data")
    after = cursor.fetchone()[0]
    inserted = after - before
    skipped = total - inserted
    conn.commit()
    conn.close()

    return {
        "files_found": len(csv_files),
        "inserted": inserted,
        "skipped": skipped,
        "total_hours": inserted + skipped
    }


def import_weather_csvs(folder_path: str) -> dict:
    init_db()

    csv_files = glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True)
    csv_files += glob.glob(os.path.join(folder_path, "*.csv"))
    csv_files = list(set(csv_files))

    if not csv_files:
        return {"error": "Nisu pronadjeni CSV fajlovi."}

    all_dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if "datetime" in df.columns:
                all_dfs.append(df)
        except Exception as e:
            print(f"Greska: {e}")
            continue

    if not all_dfs:
        return {"error": "Nisu pronadjeni weather podaci."}

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["datetime"] = pd.to_datetime(combined["datetime"])
    combined = combined.sort_values("datetime").drop_duplicates("datetime")

    weather_cols = ["datetime", "temp", "humidity", "precip", "windspeed", "cloudcover", "solarradiation"]
    available = [c for c in weather_cols if c in combined.columns]
    combined = combined[available]

    weather_numeric_cols = ["temp", "humidity", "precip", "windspeed", "cloudcover", "solarradiation"]
    for col in weather_numeric_cols:
        if col not in combined.columns:
            combined[col] = None
    combined["dt_str"] = combined["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    # NaN mora biti None da bi SQLite upisao NULL
    combined[weather_numeric_cols] = combined[weather_numeric_cols].where(pd.notna(combined[weather_numeric_cols]), None)
    data = list(combined[["dt_str"] + weather_numeric_cols].itertuples(index=False, name=None))

    total = len(data)
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM weather_data")
    before = cursor.fetchone()[0]
    cursor.executemany(
        "INSERT OR IGNORE INTO weather_data (datetime, temp, humidity, precip, windspeed, cloudcover, solarradiation) VALUES (?, ?, ?, ?, ?, ?, ?)",
        data
    )
    cursor.execute("SELECT COUNT(*) FROM weather_data")
    after = cursor.fetchone()[0]
    inserted = after - before
    skipped = total - inserted
    conn.commit()
    conn.close()

    return {
        "files_found": len(csv_files),
        "inserted": inserted,
        "skipped": skipped
    }


def get_load_date_range() -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT MIN(datetime), MAX(datetime), COUNT(*) FROM load_data")
    row = cursor.fetchone()
    conn.close()
    return {"min": row[0], "max": row[1], "count": row[2]}


def get_weather_date_range() -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT MIN(datetime), MAX(datetime), COUNT(*) FROM weather_data")
    row = cursor.fetchone()
    conn.close()
    return {"min": row[0], "max": row[1], "count": row[2]}
