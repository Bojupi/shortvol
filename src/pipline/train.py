import os
import yaml
from pathlib import Path

from ..model.har import HARBase
from ..model.rnn import RNN, LSTM, GRU

import numpy as np
import pandas as pd

class Trainer():
    def __init__(self, config_path: str, data_path: str, model_path: str):
        self.configs = self.__load_config(config_path)
        self.data = self.__load_data(data_path)
        self.quarters = self.data["quarter"].unique().astype(str)

        assert len(self.quarters) > 41, "Number of quarters must be greater than 41"

        os.makedirs(model_path, exist_ok=True)
        self.model_path = Path(model_path)

        self.quarters = self.quarters[self.__get_last_index(model_path) - 40:]

    def __load_config(self, path: str) -> dict:
        """Load YAML configuration file."""
        with open(path, 'r') as f:
            configs = yaml.safe_load(f)
        return configs

    def __load_data(self, path: str) -> pd.DataFrame:
        """Load feature data."""
        data = pd.read_parquet(path)
        data["quarter"] = data["date"].dt.to_period(freq='Q')
        return data
    
    def __get_last_index(self, path: str) -> int:
        """Get last processed quarter from saved models."""
        files = sorted(os.listdir(path))
        if len(files) == 0:
            return 40
        return np.where(self.quarters == files[-1])[0].item()

    def run(self):
        """Start training."""
        for q in self.quarters[40:]:
            train_quarters = [pd.Period(q) - i for i in range(40)]
            train_dset = self.data.loc[self.data["quarter"].isin(train_quarters)].dropna()
            os.makedirs(self.model_path / q, exist_ok=True)
            for config in self.configs["models"]:
                print(f"[\033[34m{q}\033[0m] Model {config['name']} \033[33mTraining\033[0m...")
                model = eval(config["api"] + "(**config.get('init_kwargs', {}))")
                model.fit(train_dset[config["input"]], **config["fit_kwargs"])
                model.export(self.model_path / q / (config["name"] + ".onnx"))
                print(f"[\033[34m{q}\033[0m] Model {config['name']} \033[32mFinished\033[0m")