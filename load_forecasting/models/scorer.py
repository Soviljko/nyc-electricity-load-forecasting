import numpy as np


class Scorer:

    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.array(y_true, dtype=float)
        y_pred = np.array(y_pred, dtype=float)
        mask = y_true != 0
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))

    @staticmethod
    def score_all(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "mape": Scorer.mape(y_true, y_pred),
            "mae": Scorer.mae(y_true, y_pred),
            "rmse": Scorer.rmse(y_true, y_pred),
        }
