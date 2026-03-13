from typing import Callable

import numpy as np
import pandas as pd

def feature(name: str) -> Callable:
    def decorator(func):
        def wrapper(self, *args, **kwargs):
            res = func(self, *args, **kwargs)
            res.name = name
            return res
        wrapper._is_feature = True
        return wrapper
    return decorator

class VolatilityFeature:
    def __init__(self, data: pd.DataFrame):
        self.data = (
            data.resample("5min", on="time").last()
            .set_index(["date", "code"], append=True)
            .reorder_levels(["date", "code", "time"])
        )
        self.data = self.data.loc[self.data.index.get_level_values(0).isin(data["date"])]
        self.data["ret_5min"] = self.__log_return(self.data["close"])
        self.data = self.data.loc[
            ((self.data.index.get_level_values(2).time >= pd.to_datetime("09:35").time()) & (self.data.index.get_level_values(2).time <= pd.to_datetime("11:30").time())) |
            ((self.data.index.get_level_values(2).time >= pd.to_datetime("13:05").time()) & (self.data.index.get_level_values(2).time <= pd.to_datetime("15:00").time()))
        ]
    
    def __log_return(self, price: pd.Series) -> pd.Series:
        return np.log(price / price.groupby(["date","code"]).shift(1))

    @feature("rv_1d")
    def realized_volatility(self, ret: pd.Series) -> pd.Series:
        return (ret ** 2).groupby(["date", "code"]).sum() * 252

    @feature("rvp_1d")
    def realized_volatility_positive(self, ret: pd.Series) -> pd.Series:
        return (np.clip(ret, 0, None) ** 2).groupby(["date", "code"]).sum() * 252

    @feature("rvn_1d")
    def realized_volatility_negative(self, ret: pd.Series) -> pd.Series:
        return (np.clip(ret, None, 0) ** 2).groupby(["date", "code"]).sum() * 252

    @feature("bv_1d")
    def realized_bi_power_variation(self, ret: pd.Series) -> pd.Series:
        return np.pi / 2 * (abs(ret) * abs(ret.groupby(["date", "code"]).shift(1))).groupby(["date", "code"]).sum() * 252
    
    @feature("rq_1d")
    def realized_quarticity(self, ret: pd.Series) -> pd.Series:
        return np.sqrt(48 / 3 * (ret ** 4).groupby(["date", "code"]).sum())

    @feature("rv_5d")
    def realized_volatility_5d(self, ret: pd.Series) -> pd.Series:
        return self.realized_volatility(ret).groupby(["code"]).rolling(5, min_periods=5).mean().droplevel(0)
    
    @feature("rv_20d")
    def realized_volatility_20d(self, ret: pd.Series) -> pd.Series:
        return self.realized_volatility(ret).groupby(["code"]).rolling(20, min_periods=20).mean().droplevel(0)

    @feature("bv_5d")
    def realized_bi_power_variation_5d(self, ret: pd.Series) -> pd.Series:
        return self.realized_bi_power_variation(ret).groupby(["code"]).rolling(5, min_periods=5).mean().droplevel(0)

    @feature("bv_20d")
    def realized_bi_power_variation_20d(self, ret: pd.Series) -> pd.Series:
        return self.realized_bi_power_variation(ret).groupby(["code"]).rolling(20, min_periods=20).mean().droplevel(0)

    @feature("jump_1d")
    def jump_1d(self, ret: pd.Series) -> pd.Series:
        return np.maximum(self.realized_volatility(ret) - self.realized_bi_power_variation(ret), 0)
    
    @feature("rv_mul_rq_1d")
    def q_term_1d(self, ret: pd.Series) -> pd.Series:
        return self.realized_volatility(ret) * np.sqrt(self.realized_quarticity(ret))

    def calc(self):
        features = []
        for attr in dir(self):
            method = getattr(self, attr)
            if callable(method) and getattr(method, "_is_feature", False):
                res = method(self.data["ret_5min"])
                features.append(res)
        return pd.concat(features, axis=1).reset_index()