from __future__ import annotations
import numpy as np
import pandas as pd
from src.models.base_forecaster import QuantileLGBMForecaster

class SolarForecaster(QuantileLGBMForecaster):
    def __init__(
        self,
        alphas,
        lgb_params: dict,
        col_poai: str = "ENS_AVG.poai",
        col_temp: str = "ENS_AVG.TMP",
    ):
        super().__init__(alphas=alphas, lgb_params=lgb_params, target_col="光伏")
        self._col_poai = col_poai
        self._col_temp = col_temp

        self.FEATURES = [
            "hour", "period", "month_num",
            "period_sin", "period_cos",
            self._col_poai, "poai_sq", "poai_cubed",
            "poai_rolling_4", "poai_rolling_16", "poai_diff_4", "poai_diff_16", "poai_abs_diff_4",
            self._col_temp, "poai_temp_inter",
            "is_daylight", "is_midday", "is_morning_ramp", "is_evening_ramp",
            "poai_midday_inter", "poai_day_sum", "poai_day_max", "temp_day_mean",
            "lag_1d", "lag_7d",
            "lag_1d_mean", "lag_1d_max", "lag_1d_min", "lag_1d_std",
            "lag_1d_ramp_4", "lag_7d_ramp_4",
        ]

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        if self._col_poai not in X.columns:
            X[self._col_poai] = 0.0
        if self._col_temp not in X.columns:
            X[self._col_temp] = 20.0

        X["period_sin"] = np.sin(2 * np.pi * X["period"] / 96.0)
        X["period_cos"] = np.cos(2 * np.pi * X["period"] / 96.0)

        p = pd.to_numeric(X[self._col_poai], errors="coerce").fillna(0.0)
        X[self._col_poai] = p
        X["poai_sq"] = p ** 2
        X["poai_cubed"] = p ** 3
        X["poai_rolling_4"] = p.rolling(4, min_periods=1).mean()
        X["poai_rolling_16"] = p.rolling(16, min_periods=1).mean()
        X["poai_diff_4"] = (p - p.shift(4)).fillna(0.0)
        X["poai_diff_16"] = (p - p.shift(16)).fillna(0.0)
        X["poai_abs_diff_4"] = X["poai_diff_4"].abs()

        t = pd.to_numeric(X[self._col_temp], errors="coerce").fillna(20.0)
        X[self._col_temp] = t
        X["poai_temp_inter"] = p * t
        X["is_daylight"] = ((X["period"] >= 24) & (X["period"] <= 72)).astype(int)
        X["is_midday"] = X["hour"].isin([10, 11, 12, 13, 14, 15]).astype(int)
        X["is_morning_ramp"] = X["hour"].isin([6, 7, 8, 9]).astype(int)
        X["is_evening_ramp"] = X["hour"].isin([16, 17, 18, 19]).astype(int)
        X["poai_midday_inter"] = X["is_midday"] * p
        if "date" in X.columns:
            X["poai_day_sum"] = p.groupby(X["date"]).transform("sum")
            X["poai_day_max"] = p.groupby(X["date"]).transform("max")
            X["temp_day_mean"] = t.groupby(X["date"]).transform("mean")
        else:
            X["poai_day_sum"] = p
            X["poai_day_max"] = p
            X["temp_day_mean"] = t
        lag_1d = pd.to_numeric(X["lag_1d"], errors="coerce").fillna(0.0) if "lag_1d" in X.columns else pd.Series(0.0, index=X.index)
        lag_7d = pd.to_numeric(X["lag_7d"], errors="coerce").fillna(0.0) if "lag_7d" in X.columns else pd.Series(0.0, index=X.index)
        X["lag_1d_ramp_4"] = lag_1d.diff(4).fillna(0.0)
        X["lag_7d_ramp_4"] = lag_7d.diff(4).fillna(0.0)

        return X.fillna(0.0)
