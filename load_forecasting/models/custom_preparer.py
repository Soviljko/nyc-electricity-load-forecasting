import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class CustomPreparer:

    def __init__(self, lookback: int = 24, test_size: float = 0.2):
        self.lookback = lookback
        self.test_size = test_size
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_columns = None

    def prepare(self, df: pd.DataFrame, target_col: str = "load_mw"):
        self.feature_columns = [c for c in df.columns if c != target_col]

        features = df[self.feature_columns].values
        target = df[[target_col]].values

        features_scaled = self.feature_scaler.fit_transform(features)
        target_scaled = self.target_scaler.fit_transform(target)

        X, y = [], []
        for i in range(self.lookback, len(features_scaled)):
            X.append(features_scaled[i - self.lookback:i])
            y.append(target_scaled[i, 0])

        X = np.array(X)
        y = np.array(y)

        # bez shuffle - time series!
        split = int(len(X) * (1 - self.test_size))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        return X_train, X_test, y_train, y_test

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        y_scaled = np.array(y_scaled).reshape(-1, 1)
        return self.target_scaler.inverse_transform(y_scaled).flatten()

    def scale_features(self, features: np.ndarray) -> np.ndarray:
        return self.feature_scaler.transform(features)
