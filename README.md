# NYC Electricity Load Forecasting

An application for hourly electricity load forecasting for the **New York City zone (PTID 61761)** using LSTM/GRU neural networks.

Developed as a university project for the **ISIS** (Intelligent Software Information Systems) course.

## Overview

The system uses historical load consumption and weather data for New York City to train an LSTM or GRU model that forecasts electricity load up to 7 days ahead.

The application features a Streamlit web interface with 4 pages:
- **Data Import** — import load and weather CSV files into an SQLite database
- **Model Training** — configure hyperparameters and run training
- **Forecast** — generate forecasts using a trained model and weather data
- **Results** — review trained models and the latest forecast

## Architecture

```
load_forecasting/
├── ui/
│   └── app.py                      # Streamlit UI
├── services/
│   ├── data_import_service.py      # CSV data import into database
│   ├── data_preparation_service.py # Feature engineering for training
│   ├── training_service.py         # Training pipeline
│   └── forecast_service.py         # Forecast generation
├── models/
│   ├── ann_base.py                 # Base class for neural networks
│   ├── lstm_regression.py          # LSTM/GRU model (Keras)
│   ├── custom_preparer.py          # Data scaling and preparation
│   └── scorer.py                   # Metrics (MAPE, MAE, RMSE)
├── utils/
│   └── db_helper.py                # SQLite connection and initialization
├── data/
│   ├── database.db                 # SQLite database (auto-generated)
│   └── models/                     # Saved .keras models and scalers
└── requirements.txt
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.13+ |
| Deep Learning | Keras 3.x + PyTorch backend |
| UI | Streamlit |
| Database | SQLite |
| Data Processing | Pandas, NumPy, scikit-learn |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Soviljko/nyc-electricity-load-forecasting.git
cd nyc-electricity-load-forecasting
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r load_forecasting/requirements.txt
```

> **Note:** Keras 3.x requires a PyTorch backend. Install PyTorch separately following the instructions at [pytorch.org](https://pytorch.org/get-started/locally/).

## Running the Application

```bash
cd load_forecasting
streamlit run ui/app.py
```

The application opens at `http://localhost:8501`.

## Usage

### Step 1: Prepare the data

You will need CSV files with load and weather data for NYC:

- **Load data** — NYISO Real-Time load data (5-minute intervals, automatically aggregated to hourly). Only the `N.Y.C.` zone is used.
- **Weather data** — hourly weather data with columns: `datetime`, `temp`, `humidity`, `precip`, `windspeed`, `cloudcover`, `solarradiation`

### Step 2: Import data

On the "Data Import" page, provide folder paths to the CSV files and click import. Data is stored in an SQLite database.

### Step 3: Train a model

On the "Model Training" page, configure the hyperparameters:

| Parameter | Range | Default |
|---|---|---|
| Epochs | 10–200 | 50 |
| Batch size | 16–256 | 32 |
| Lookback (hours) | 12–168 | 24 |
| Neurons | 32–256 | 64 |
| Hidden layers | 1–3 | 1 |
| Optimizer | adam, rmsprop, sgd | adam |
| Activation | relu, tanh, sigmoid | relu |
| Model type | LSTM / GRU | LSTM |

Training uses **EarlyStopping** (patience=10) with validation on 20% of the data.

### Step 4: Generate a forecast

On the "Forecast" page:
1. Select a trained model
2. Upload a weather CSV file for the forecast period
3. Choose the number of days (1–7)
4. Click "Generate Forecast"
5. Download the result as CSV

## Metrics

The model is evaluated on the test set (20% of data) using the following metrics:

- **MAPE** — Mean Absolute Percentage Error (%)
- **MAE** — Mean Absolute Error (MW)
- **RMSE** — Root Mean Squared Error (MW)

## Data Sources

Training data is not included in the repository due to size. It can be downloaded from:

- **Load data:** [NYISO](https://www.nyiso.com/load-data) — Real-Time Actual Load
- **Weather data:** [Visual Crossing](https://www.visualcrossing.com/) — Historical Weather Data for New York City

## License

This project was developed for educational purposes.
