from __future__ import annotations
import numpy as np
import pandas as pd
from src.models.base_forecaster import QuantileLGBMForecaster

class LoadForecaster(QuantileLGBMForecaster):
    def __init__(
        self,
        alphas,
        lgb_params: dict,
        col_temp: str = "ENS_AVG.TMP",
        col_poai: str = "ENS_AVG.poai",
    ):
        super().__init__(alphas=alphas, lgb_params=lgb_params, target_col="系统负荷")
        self._col_temp = col_temp
        self._col_poai = col_poai

        self.FEATURES = [
            "hour", "period", "dayofweek", "is_weekend", "month_num",
            "period_sin", "period_cos", "dow_sin", "dow_cos",
            self._col_temp, "tmp_sq", "tmp_cubed",
            "tmp_rolling_4", "tmp_rolling_16", "tmp_diff_4", "tmp_diff_16", "tmp_abs_diff_4",
            self._col_poai, "poai_sq",
            "poai_rolling_16", "poai_diff_16",
            "is_summer", "is_winter", "is_spring",
            "summer_tmp_inter", "winter_tmp_inter",
            "is_peak", "is_midday", "is_valley",
            "tmp_peak_inter", "tmp_midday_inter", "tmp_valley_inter",
            "cooling_degree", "heating_degree", "tmp_day_mean", "tmp_day_range",
            "lag_1d", "lag_7d",
            "lag_1d_mean", "lag_1d_max", "lag_1d_min", "lag_1d_std",
            "lag_1d_ramp_4", "lag_7d_ramp_4",
        ]

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        for col in (self._col_temp, self._col_poai):
            if col not in X.columns:
                X[col] = 0.0

        # ── 时间周期 ──
        X["period_sin"] = np.sin(2 * np.pi * X["period"] / 96.0)
        X["period_cos"] = np.cos(2 * np.pi * X["period"] / 96.0)
        X["dow_sin"] = np.sin(2 * np.pi * X["dayofweek"] / 7.0)
        X["dow_cos"] = np.cos(2 * np.pi * X["dayofweek"] / 7.0)

        # ── 温度 ──
        t = pd.to_numeric(X[self._col_temp], errors="coerce").fillna(20.0)
        X[self._col_temp] = t
        X["tmp_sq"] = t ** 2
        X["tmp_cubed"] = t ** 3
        X["tmp_rolling_4"] = t.rolling(4, min_periods=1).mean()
        X["tmp_rolling_16"] = t.rolling(16, min_periods=1).mean()
        X["tmp_diff_4"] = (t - t.shift(4)).fillna(0.0)
        X["tmp_diff_16"] = (t - t.shift(16)).fillna(0.0)
        X["tmp_abs_diff_4"] = X["tmp_diff_4"].abs()

        # ── 辐照 ──
        p = pd.to_numeric(X[self._col_poai], errors="coerce").fillna(0.0)
        X[self._col_poai] = p
        X["poai_sq"] = p ** 2
        X["poai_rolling_16"] = p.rolling(16, min_periods=1).mean()
        X["poai_diff_16"] = (p - p.shift(16)).fillna(0.0)

        # ── 季节 ──
        X["is_summer"] = X["month_num"].isin([6, 7, 8]).astype(int)
        X["is_winter"] = X["month_num"].isin([12, 1, 2]).astype(int)
        X["is_spring"] = X["month_num"].isin([3, 4, 5]).astype(int)
        X["summer_tmp_inter"] = X["is_summer"] * t
        X["winter_tmp_inter"] = X["is_winter"] * t
        X["is_peak"] = X["hour"].isin([18, 19, 20, 21]).astype(int)
        X["is_midday"] = X["hour"].isin([10, 11, 12, 13, 14, 15]).astype(int)
        X["is_valley"] = X["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
        X["tmp_peak_inter"] = X["is_peak"] * t
        X["tmp_midday_inter"] = X["is_midday"] * t
        X["tmp_valley_inter"] = X["is_valley"] * t
        X["cooling_degree"] = (t - 24.0).clip(lower=0.0)
        X["heating_degree"] = (18.0 - t).clip(lower=0.0)
        if "date" in X.columns:
            X["tmp_day_mean"] = t.groupby(X["date"]).transform("mean")
            X["tmp_day_range"] = t.groupby(X["date"]).transform(lambda s: float(s.max() - s.min()))
        else:
            X["tmp_day_mean"] = t
            X["tmp_day_range"] = 0.0
        lag_1d = pd.to_numeric(X["lag_1d"], errors="coerce").fillna(0.0) if "lag_1d" in X.columns else pd.Series(0.0, index=X.index)
        lag_7d = pd.to_numeric(X["lag_7d"], errors="coerce").fillna(0.0) if "lag_7d" in X.columns else pd.Series(0.0, index=X.index)
        X["lag_1d_ramp_4"] = lag_1d.diff(4).fillna(0.0)
        X["lag_7d_ramp_4"] = lag_7d.diff(4).fillna(0.0)

        return X.fillna(0.0)
