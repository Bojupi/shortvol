import numpy as np
import pandas as pd
from tqdm import tqdm
import statsmodels.api as sm

class mswitch:
    """
    Markov Switching Regression Wrapper.
    """

    def __init__(self, window_size: int, target: str, n_regime: int = 2):
        self.window_size = window_size
        self.n_regime = n_regime
        self.target = target

    def fit(self, data: pd.DataFrame) -> pd.Series:
        """Fits a Markov Regression model"""
        self.model = sm.tsa.MarkovRegression(
                data[self.target].values,
                k_regimes=self.n_regime,
                switching_variance=True
        ).fit()
        return self.model.smoothed_marginal_probabilities.argmax(axis=1)
            
    def next(self, data: pd.DataFrame):
        """Predicts the next regime probabilities and selects minimum-loss model."""
        if len(data) < self.window_size: 
            return {"P0": np.nan, "P1": np.nan, "M1": np.nan, "M2": np.nan} 
        
        data = data.copy()
        data["regime"] = self.fit(data)

        loss = (
            (data.drop(columns=["date", "code", "regime", self.target]).sub(data[self.target], axis=0))**2
        ).groupby(data["regime"]).mean()

        result = {}
        result["P0"], result["P1"] = self.model.regime_transition[:, data["regime"].iloc[-1]].squeeze()
        result["M1"], result["M2"] = loss.idxmin(axis=1).values
        return result
    
    def ensemble(self, data: pd.DataFrame) -> pd.DataFrame:
        """Ensemble model with a sliding-window."""
        result = {}
        for idx, _ in tqdm(data.iterrows(), total=len(data), desc="Predicting"):
            block = data.iloc[max(0, idx - self.window_size) : idx+1]
            result[idx] =  self.next(block)
        result = pd.DataFrame(result).T
        result[["date", "code"]] = data[["date", "code"]]
        return result