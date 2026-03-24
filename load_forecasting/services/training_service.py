import os
import sys
import pickle
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from services.data_preparation_service import prepare_features
from models.lstm_regression import LstmRegression
from models.custom_preparer import CustomPreparer
from models.scorer import Scorer
from utils.db_helper import get_connection

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'models')


def _generate_model_name() -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    base = datetime.now().strftime("model_%Y%m%d")
    version = 1
    while os.path.exists(os.path.join(MODELS_DIR, f"{base}_v{version}.keras")):
        version += 1
    return f"{base}_v{version}"


def train_model(
    start_date: str,
    end_date: str,
    epoch_number: int = 50,
    batch_size: int = 32,
    number_of_neurons: int = 64,
    number_of_hidden_layers: int = 1,
    optimizer: str = "adam",
    activation_function: str = "relu",
    lookback: int = 24,
    use_gru: bool = False,
    progress_callback=None
) -> dict:

    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    log("1. Ucitavanje i priprema podataka...")
    df = prepare_features(
        start_date=f"{start_date} 00:00:00",
        end_date=f"{end_date} 23:59:59"
    )
    log(f"   Ucitano {len(df)} redova podataka.")

    preparer = CustomPreparer(lookback=lookback, test_size=0.2)
    X_train, X_test, y_train, y_test = preparer.prepare(df, target_col="load_mw")
    n_features = X_train.shape[2]
    log(f"   Train: {len(X_train)}, Test: {len(X_test)}, Features: {n_features}")

    log("2. Kreiranje LSTM modela...")
    lstm = LstmRegression(
        n_features=n_features,
        use_gru=use_gru,
        epoch_number=epoch_number,
        batch_size=batch_size,
        number_of_neurons=number_of_neurons,
        number_of_hidden_layers=number_of_hidden_layers,
        optimizer=optimizer,
        activation_function=activation_function,
        lookback=lookback
    )

    log("3. Trening modela (ovo moze potrajati)...")
    lstm.compile_and_fit(X_train, y_train, X_val=X_test, y_val=y_test, verbose=0)
    log("   Trening zavrsen!")

    log("4. Evaluacija na test skupu...")
    y_pred_scaled = lstm.get_predict(X_test)
    y_pred = preparer.inverse_transform_target(y_pred_scaled)
    y_true = preparer.inverse_transform_target(y_test)
    metrics = Scorer.score_all(y_true, y_pred)
    log(f"   MAPE: {metrics['mape']:.2f}%, MAE: {metrics['mae']:.2f}, RMSE: {metrics['rmse']:.2f}")

    log("5. Cuvanje modela...")
    model_name = _generate_model_name()
    model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
    preparer_path = os.path.join(MODELS_DIR, f"{model_name}_preparer.pkl")

    lstm.save_model(model_path)

    # preparer (skaler) mora biti sacuvan uz model - koristi se za denormalizaciju pri prognozi
    with open(preparer_path, "wb") as f:
        pickle.dump(preparer, f)

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO trained_models
        (model_name, file_path, train_start, train_end, epochs, batch_size,
         lookback, neurons, layers, optimizer, activation, mape, mae, rmse)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        model_name, model_path, start_date, end_date,
        epoch_number, batch_size, lookback,
        number_of_neurons, number_of_hidden_layers,
        optimizer, activation_function,
        metrics["mape"], metrics["mae"], metrics["rmse"]
    ))
    model_id = cursor.lastrowid
    conn.commit()
    conn.close()

    loss_history = lstm.get_loss_history()
    log(f"Model sacuvan kao: {model_name}")

    return {
        "model_id": model_id,
        "model_name": model_name,
        "model_path": model_path,
        "metrics": metrics,
        "loss_history": loss_history,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "n_epochs_actual": len(loss_history.get("train_loss", []))
    }


def get_all_models() -> list:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, model_name, train_start, train_end, epochs, neurons, layers,
               mape, mae, rmse, created_at
        FROM trained_models
        ORDER BY created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_model_and_preparer(model_id: int):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM trained_models WHERE id = ?", (model_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise ValueError(f"Model sa ID={model_id} nije pronadjen.")

    model_path = row["file_path"]
    preparer_path = model_path.replace(".keras", "_preparer.pkl")

    lstm = LstmRegression()
    lstm.load_model(model_path)

    with open(preparer_path, "rb") as f:
        preparer = pickle.load(f)

    return lstm, preparer, dict(row)
