import numpy as np
import pandas as pd
from skl2onnx import to_onnx
from sklearn.linear_model import LinearRegression

class HARBase:
    """
    HAR (Heterogeneous Autoregressive) model base class using Linear Regression.
    """

    def __init__(self, **kwargs):
        self.model = LinearRegression()

    def fit(self, data: pd.DataFrame, target: str = "rv_1d", use_target_lags: bool = True, **kwargs):
        """Fit the HAR- model to the give data."""
        target = data.columns.get_loc(target)
        data = data.dropna().values.astype("float32")
        if use_target_lags:
            X = data[:-1, :]
        else:
            X = data[:-1, :]
            X = np.delete(X, target, axis=1)
        y = data[1:, target]
        self.model.fit(X, y)
        return self
    
    def export(self, path: str):
        """Export the model to onnx format."""
        X = np.zeros((1, self.model.coef_.shape[0]), dtype=np.float32) 
        onx = to_onnx(self.model, X)
        with open(path, "wb") as f:
            f.write(onx.SerializeToString())