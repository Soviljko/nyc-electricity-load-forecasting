import os
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import keras
from keras import Sequential
from keras.layers import LSTM, GRU, Dense, Dropout
from keras.callbacks import EarlyStopping

from models.ann_base import AnnBase


class LstmRegression(AnnBase):

    def __init__(self, n_features: int = 10, use_gru: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.n_features = n_features
        self.use_gru = use_gru
        self.model = None
        self.history = None

    def get_model(self) -> Sequential:
        model = Sequential()
        layer_type = GRU if self.use_gru else LSTM

        # keras.Input kao prvi sloj sprecava UserWarning u Keras 3.x
        model.add(keras.Input(shape=(self.lookback, self.n_features)))

        if self.number_of_hidden_layers == 1:
            model.add(layer_type(self.number_of_neurons))
        else:
            # return_sequences=True za sve slojeve osim poslednjeg
            model.add(layer_type(self.number_of_neurons, return_sequences=True))
            for i in range(1, self.number_of_hidden_layers - 1):
                model.add(layer_type(self.number_of_neurons, return_sequences=True))
                model.add(Dropout(0.2))
            model.add(layer_type(self.number_of_neurons))

        model.add(Dropout(0.1))
        model.add(Dense(1))

        return model

    def compile_and_fit(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray = None, y_val: np.ndarray = None,
                        verbose: int = 1):
        self.model = self.get_model()
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.cost_function
        )

        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True, monitor="val_loss" if X_val is not None else "loss")
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train, y_train,
            epochs=self.epoch_number,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )

        return self.history

    def get_predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0).flatten()

    def save_model(self, file_path: str):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        self.model.save(file_path)
        print(f"Model sacuvan: {file_path}")

    def load_model(self, file_path: str):
        self.model = keras.models.load_model(file_path)
        print(f"Model ucitan: {file_path}")

    def get_loss_history(self) -> dict:
        if self.history is None:
            return {}
        result = {"train_loss": list(self.history.history["loss"])}
        if "val_loss" in self.history.history:
            result["val_loss"] = list(self.history.history["val_loss"])
        return result
