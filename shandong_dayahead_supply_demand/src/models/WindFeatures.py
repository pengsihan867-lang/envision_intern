from __future__ import annotations
import numpy as np
import pandas as pd

from src.models.base_forecaster import QuantileLGBMForecaster


class WindForecaster(QuantileLGBMForecaster):
    def __init__(
        self,
        alphas,
        lgb_params: dict,
        col_ws: str = "ENS_AVG.WS",
        col_temp: str = "ENS_AVG.TMP",
    ):
        super().__init__(alphas=alphas, lgb_params=lgb_params, target_col="风电")
        self._col_ws = col_ws
        self._col_temp = col_temp

        self.FEATURES = [
            "hour", "period", "dayofweek", "is_weekend", "month_num",
            "period_sin", "period_cos",
            self._col_ws, "ws_sq", "ws_cubed",
            "ws_rolling_4", "ws_rolling_12", "ws_rolling_24",
            "ws_diff_4", "ws_diff_12", "ws_abs_diff_4", "ws_std_4", "ws_std_12",
            self._col_temp,
            "is_spring", "is_winter",
            "is_peak", "is_midday", "is_valley",
            "ws_peak_inter", "ws_valley_inter", "ws_day_mean", "ws_day_range",
            "lag_1d", "lag_7d",
            "lag_1d_mean", "lag_1d_max", "lag_1d_min", "lag_1d_std",
            "lag_1d_ramp_4", "lag_7d_ramp_4",
        ]

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        if self._col_ws not in X.columns:
            X[self._col_ws] = 0.0
        if self._col_temp not in X.columns:
            X[self._col_temp] = 20.0

        X["period_sin"] = np.sin(2 * np.pi * X["period"] / 96.0)
        X["period_cos"] = np.cos(2 * np.pi * X["period"] / 96.0)

        v = pd.to_numeric(X[self._col_ws], errors="coerce").fillna(0.0)
        X[self._col_ws] = v
        X["ws_sq"] = v ** 2
        X["ws_cubed"] = v ** 3
        X["ws_rolling_4"] = v.rolling(4, min_periods=1).mean()
        X["ws_rolling_12"] = v.rolling(12, min_periods=1).mean()
        X["ws_rolling_24"] = v.rolling(24, min_periods=1).mean()
        X["ws_diff_4"] = (v - v.shift(4)).fillna(0.0)
        X["ws_diff_12"] = (v - v.shift(12)).fillna(0.0)
        X["ws_abs_diff_4"] = X["ws_diff_4"].abs()
        X["ws_std_4"] = v.rolling(4, min_periods=1).std().fillna(0.0)
        X["ws_std_12"] = v.rolling(12, min_periods=1).std().fillna(0.0)

        X[self._col_temp] = pd.to_numeric(X[self._col_temp], errors="coerce").fillna(20.0)

        X["is_spring"] = X["month_num"].isin([3, 4, 5]).astype(int)
        X["is_winter"] = X["month_num"].isin([12, 1, 2]).astype(int)
        X["is_peak"] = X["hour"].isin([18, 19, 20, 21]).astype(int)
        X["is_midday"] = X["hour"].isin([10, 11, 12, 13, 14, 15]).astype(int)
        X["is_valley"] = X["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
        X["ws_peak_inter"] = X["is_peak"] * v
        X["ws_valley_inter"] = X["is_valley"] * v
        if "date" in X.columns:
            X["ws_day_mean"] = v.groupby(X["date"]).transform("mean")
            X["ws_day_range"] = v.groupby(X["date"]).transform(lambda s: float(s.max() - s.min()))
        else:
            X["ws_day_mean"] = v
            X["ws_day_range"] = 0.0
        lag_1d = pd.to_numeric(X["lag_1d"], errors="coerce").fillna(0.0) if "lag_1d" in X.columns else pd.Series(0.0, index=X.index)
        lag_7d = pd.to_numeric(X["lag_7d"], errors="coerce").fillna(0.0) if "lag_7d" in X.columns else pd.Series(0.0, index=X.index)
        X["lag_1d_ramp_4"] = lag_1d.diff(4).fillna(0.0)
        X["lag_7d_ramp_4"] = lag_7d.diff(4).fillna(0.0)

        return X.fillna(0.0)
