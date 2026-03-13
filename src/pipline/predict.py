import os
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import onnxruntime as ort

class Predictor:
    def __init__(self, config_path: str, data_path: str, model_path: str):
        self.configs = self.__load_config(config_path)
        self.data = self.__load_data(data_path)
        self.model_path = Path(model_path)
    
    def __load_config(self, path: str) -> dict:
        """Load YAML configuration file."""
        with open(path, 'r') as f:
            configs = yaml.safe_load(f)
        return configs

    def __load_data(self, path: str) -> pd.DataFrame:
        """Load feature data."""
        data = pd.read_parquet(path)
        data["quarter"] = data["date"].dt.to_period(freq='Q')
        data["predictor"] = data["quarter"] - 1
        return data

    def predict(self) -> pd.DataFrame:
        result = {}
        model_dirs = os.listdir(self.model_path)
        for idx, sample in tqdm(self.data.iterrows(), total=len(self.data), desc="Predicting"):
            result[idx] = {}
            for config in self.configs["models"]:

                if str(sample["predictor"]) not in model_dirs:
                    result[idx][config["name"]] = np.nan
                    continue

                self.session = ort.InferenceSession(self.model_path / str(sample["predictor"]) / (config["name"] + ".onnx"))
                self.input_name = self.session.get_inputs()[0].name
                self.output_name = self.session.get_outputs()[0].name

                if "seq_len" in config["fit_kwargs"]:
                    X = self.data.iloc[max(0, idx - config["fit_kwargs"]["seq_len"] + 1) : idx+1][config["input"]]
                    if not config["fit_kwargs"]["use_target_lags"]:
                        X = X.drop(columns=config["target"])
                    X = X.values.astype("float32")[np.newaxis, :, :]
                else:
                    X = sample[config["input"]]
                    if not config["fit_kwargs"]["use_target_lags"]:
                        X = X.drop(config["fit_kwargs"]["target"])
                    X = X.values.astype("float32")[np.newaxis, :]
                result[idx][config["name"]] = self.session.run([self.output_name], {self.input_name: X})[0].item()
        result = pd.DataFrame(result).T
        result[["date", "code"]] = self.data[["date", "code"]]
        return result