import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'database.db')


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS load_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            datetime TEXT UNIQUE NOT NULL,
            load_mw REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS weather_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            datetime TEXT UNIQUE NOT NULL,
            temp REAL,
            humidity REAL,
            precip REAL,
            windspeed REAL,
            cloudcover REAL,
            solarradiation REAL
        );

        CREATE TABLE IF NOT EXISTS trained_models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            train_start TEXT,
            train_end TEXT,
            epochs INTEGER,
            batch_size INTEGER,
            lookback INTEGER,
            neurons INTEGER,
            layers INTEGER,
            optimizer TEXT,
            activation TEXT,
            mape REAL,
            mae REAL,
            rmse REAL,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id INTEGER,
            forecast_datetime TEXT NOT NULL,
            predicted_load REAL NOT NULL,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (model_id) REFERENCES trained_models(id)
        );
    """)

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
