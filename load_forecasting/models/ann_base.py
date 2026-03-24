class AnnBase:

    def __init__(
        self,
        epoch_number: int = 50,
        batch_size: int = 32,
        optimizer: str = "adam",
        activation_function: str = "relu",
        number_of_hidden_layers: int = 1,
        number_of_neurons: int = 64,
        cost_function: str = "mean_squared_error",
        lookback: int = 24,
    ):
        self.epoch_number = epoch_number
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.activation_function = activation_function
        self.number_of_hidden_layers = number_of_hidden_layers
        self.number_of_neurons = number_of_neurons
        self.cost_function = cost_function
        self.lookback = lookback

    def get_params(self) -> dict:
        return {
            "epoch_number": self.epoch_number,
            "batch_size": self.batch_size,
            "optimizer": self.optimizer,
            "activation_function": self.activation_function,
            "number_of_hidden_layers": self.number_of_hidden_layers,
            "number_of_neurons": self.number_of_neurons,
            "cost_function": self.cost_function,
            "lookback": self.lookback,
        }
