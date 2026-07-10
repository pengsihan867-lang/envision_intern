from __future__ import annotations
import numpy as np
import pandas as pd
from src.models.base_forecaster import QuantileLGBMForecaster
from src.utils.quantile_layout import (
    build_full_no_prior_price_features,
    build_price_forecaster_features,
    build_reference_clean_price_features,
    idx_low_mid_high,
    normalize_alphas,
    q_suffix,
    target_q_col,
    target_q_cols,
)


class PriceForecaster(QuantileLGBMForecaster):
    def __init__(self, alphas, lgb_params: dict, feature_mode: str = "full"):
        super().__init__(alphas=alphas, lgb_params=lgb_params, target_col="实时电价")
        self._alphas = normalize_alphas(alphas)
        self.feature_mode = str(feature_mode or "full").lower()
        if self.feature_mode == "reference_clean":
            self.FEATURES = build_reference_clean_price_features()
        elif self.feature_mode == "full_no_prior":
            self.FEATURES = build_full_no_prior_price_features(self._alphas)
        else:
            self.FEATURES = build_price_forecaster_features(self._alphas)

    @staticmethod
    def _rename_pred_columns(df: pd.DataFrame) -> pd.DataFrame:
        """把 系统负荷_pred / 风电_pred / 光伏_pred / 新能源_pred / 竞价空间_pred
        重命名为不带 _pred 的同名列，并在冲突时丢弃原始列。"""
        rename_map = {c: c.replace("_pred", "") for c in df.columns if c.endswith("_pred")}
        if not rename_map:
            return df
        out = df.copy()
        conflicts = [v for v in rename_map.values() if v in out.columns]
        if conflicts:
            out = out.drop(columns=conflicts)
        return out.rename(columns=rename_map)

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.feature_mode == "reference_clean":
            return self._add_reference_clean_features(df.copy())

        X = self._rename_pred_columns(df.copy())
        a = self._alphas
        i0, im, i1 = idx_low_mid_high(a)

        for col in ("系统负荷", "新能源", "风电", "光伏", "竞价空间", "联络线"):
            miss_col = f"{col}_missing"
            if miss_col not in X.columns:
                X[miss_col] = 0.0
            X[miss_col] = X[col].isna().astype(float) if col in X.columns else 1.0
            if col not in X.columns:
                X[col] = 0.0
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        for base in ("系统负荷", "风电", "光伏"):
            pt = X[base]
            for alpha in a:
                c = target_q_col(base, alpha)
                if c not in X.columns:
                    X[c] = pt
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(pt)
            w = f"{base}_width"
            cols_b = target_q_cols(base, a)
            if w not in X.columns:
                mat = np.column_stack(
                    [pd.to_numeric(X[c], errors="coerce").fillna(0.0).to_numpy() for c in cols_b]
                )
                X[w] = mat.max(axis=1) - mat.min(axis=1)
            X[w] = pd.to_numeric(X[w], errors="coerce").fillna(0.0)

        for alpha in a:
            c = target_q_col("新能源", alpha)
            if c not in X.columns:
                X[c] = X[target_q_col("风电", alpha)] + X[target_q_col("光伏", alpha)]
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
        rcols = target_q_cols("新能源", a)
        if "renewable_width" not in X.columns:
            mat = np.column_stack(
                [pd.to_numeric(X[c], errors="coerce").fillna(0.0).to_numpy() for c in rcols]
            )
            X["renewable_width"] = mat.max(axis=1) - mat.min(axis=1)
        X["renewable_width"] = pd.to_numeric(X["renewable_width"], errors="coerce").fillna(0.0)

        lo_l = target_q_col("系统负荷", a[i0])
        hi_l = target_q_col("系统负荷", a[i1])
        mid_l = target_q_col("系统负荷", a[im])
        lo_w = target_q_col("风电", a[i0])
        hi_w = target_q_col("风电", a[i1])
        mid_w = target_q_col("风电", a[im])
        lo_s = target_q_col("光伏", a[i0])
        hi_s = target_q_col("光伏", a[i1])
        mid_s = target_q_col("光伏", a[im])

        if "竞价空间_low_pressure" not in X.columns:
            X["竞价空间_low_pressure"] = X[lo_l] - X[hi_w] - X[hi_s] - X["联络线"]
        if "竞价空间_mid_pressure" not in X.columns:
            X["竞价空间_mid_pressure"] = X[mid_l] - X[mid_w] - X[mid_s] - X["联络线"]
        if "竞价空间_high_pressure" not in X.columns:
            X["竞价空间_high_pressure"] = X[hi_l] - X[lo_w] - X[lo_s] - X["联络线"]
        for c in ("竞价空间_low_pressure", "竞价空间_mid_pressure", "竞价空间_high_pressure"):
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
        if "bidding_space_pressure_width" not in X.columns:
            X["bidding_space_pressure_width"] = (
                X["竞价空间_high_pressure"] - X["竞价空间_low_pressure"]
            )
        X["bidding_space_pressure_width"] = pd.to_numeric(
            X["bidding_space_pressure_width"], errors="coerce"
        ).fillna(0.0)

        X["period_sin"] = np.sin(2 * np.pi * X["period"] / 96.0)
        X["period_cos"] = np.cos(2 * np.pi * X["period"] / 96.0)
        X["dow_sin"] = np.sin(2 * np.pi * X["dayofweek"] / 7.0)
        X["dow_cos"] = np.cos(2 * np.pi * X["dayofweek"] / 7.0)

        eps = 1e-8
        for c in ("系统负荷", "新能源", "光伏", "联络线", "竞价空间"):
            X[f"log_{c}"] = np.log(X[c].clip(lower=eps))

        mid_new = target_q_col("新能源", a[im])
        X["系统负荷"] = pd.to_numeric(
            X.get(mid_l, X["系统负荷"]), errors="coerce"
        ).fillna(X["系统负荷"])
        X["新能源"] = pd.to_numeric(X.get(mid_new, X["新能源"]), errors="coerce").fillna(X["新能源"])
        mid_pv = target_q_col("光伏", a[im])
        X["光伏"] = pd.to_numeric(X.get(mid_pv, X["光伏"]), errors="coerce").fillna(X["光伏"])
        X["竞价空间"] = pd.to_numeric(
            X.get("竞价空间_mid_pressure", X["竞价空间"]), errors="coerce"
        ).fillna(X["竞价空间"])

        load = X["系统负荷"]
        renew = X["新能源"]
        space = X["竞价空间"]

        X["net_load"] = load - renew
        X["net_load_ratio"] = X["net_load"] / (load + eps)
        X["net_load_ramp_1"] = X["net_load"].diff(1).fillna(0.0)
        X["net_load_ramp"] = X["net_load"].diff(4).fillna(0.0)
        X["net_load_abs_ramp_4"] = X["net_load_ramp"].abs()

        X["renewable_penetration"] = renew / (load + eps)
        X["renewable_penetration_sq"] = X["renewable_penetration"] ** 2
        X["renewable_ramp_4"] = renew.diff(4).fillna(0.0)
        X["renewable_abs_ramp_4"] = X["renewable_ramp_4"].abs()
        X["log_renewable_penetration"] = np.log(X["renewable_penetration"].clip(lower=eps))

        X["bidding_space_ratio"] = space / (load + eps)
        X["bidding_space_ramp_4"] = space.diff(4).fillna(0.0)
        X["bidding_space_abs_ramp_4"] = X["bidding_space_ramp_4"].abs()

        is_midday = X["hour"].isin([11, 12, 13, 14]).astype(int)
        X["midday_re_stress"] = X["renewable_penetration"] * is_midday
        X["peak_premium_idx"] = X["hour"].isin([18, 19, 20, 21]).astype(int) * X["net_load_ratio"]

        is_midday_wide = X["hour"].isin([10, 11, 12, 13, 14, 15]).astype(float)
        is_peak = X["hour"].isin([18, 19, 20, 21]).astype(float)
        is_valley = X["hour"].isin([0, 1, 2, 3, 4, 5]).astype(float)
        X["is_midday_wide"] = is_midday_wide
        X["is_peak"] = is_peak
        X["is_valley"] = is_valley
        X["valley_re_pressure"] = X["renewable_penetration"] * is_valley
        X["net_load_peak"] = X["net_load"] * is_peak
        X["net_load_midday"] = X["net_load"] * is_midday_wide
        X["net_load_valley"] = X["net_load"] * is_valley
        X["renewable_penetration_peak"] = X["renewable_penetration"] * is_peak
        X["renewable_penetration_midday"] = X["renewable_penetration"] * is_midday_wide

        X["load_high_wind_low_inter"] = X[hi_l] * X[lo_w]
        X["load_high_solar_low_inter"] = X[hi_l] * X[lo_s]
        X["load_low_wind_high_inter"] = X[lo_l] * X[hi_w]
        X["load_low_solar_high_inter"] = X[lo_l] * X[hi_s]
        X["wind_low_solar_low_inter"] = X[lo_w] * X[lo_s]
        X["wind_high_solar_high_inter"] = X[hi_w] * X[hi_s]
        X["load_width_wind_width_inter"] = X["系统负荷_width"] * X["风电_width"]
        X["load_width_solar_width_inter"] = X["系统负荷_width"] * X["光伏_width"]
        X["renewable_width_load_width_inter"] = X["renewable_width"] * X["系统负荷_width"]

        X["load_low_renewable_high_gap"] = X[lo_l] - X[hi_w] - X[hi_s]
        X["load_high_renewable_low_gap"] = X[hi_l] - X[lo_w] - X[lo_s]

        for alpha in a:
            suf = q_suffix(alpha)
            X[f"solar_q{suf}_midday"] = X[target_q_col("光伏", alpha)] * is_midday_wide
            X[f"wind_q{suf}_peak"] = X[target_q_col("风电", alpha)] * is_peak
            X[f"load_q{suf}_peak"] = X[target_q_col("系统负荷", alpha)] * is_peak

        X["solar_width_midday"] = X["光伏_width"] * is_midday_wide
        X["renewable_width_midday"] = X["renewable_width"] * is_midday_wide
        X["wind_width_peak"] = X["风电_width"] * is_peak
        X["load_width_peak"] = X["系统负荷_width"] * is_peak

        X["pressure_low_midday"] = X["竞价空间_low_pressure"] * is_midday_wide
        X["pressure_mid_midday"] = X["竞价空间_mid_pressure"] * is_midday_wide
        X["pressure_high_midday"] = X["竞价空间_high_pressure"] * is_midday_wide
        X["pressure_high_peak"] = X["竞价空间_high_pressure"] * is_peak
        X["pressure_width_peak"] = X["bidding_space_pressure_width"] * is_peak
        X["pressure_width_midday"] = X["bidding_space_pressure_width"] * is_midday_wide

        r_lo = target_q_col("新能源", a[i0])
        r_hi = target_q_col("新能源", a[i1])
        r_mid = target_q_col("新能源", a[im])
        X["renewable_penetration_low_pressure"] = X[r_hi] / X[lo_l].clip(lower=eps)
        X["renewable_penetration_mid_pressure"] = X[r_mid] / X[mid_l].clip(lower=eps)
        X["renewable_penetration_high_pressure"] = X[r_lo] / X[hi_l].clip(lower=eps)
        X["renewable_penetration_spread"] = (
            X["renewable_penetration_low_pressure"] - X["renewable_penetration_high_pressure"]
        )

        X["solar_width_valley"] = X["光伏_width"] * is_valley
        X["wind_width_valley"] = X["风电_width"] * is_valley

        X["is_summer"] = X["month_num"].isin([6, 7, 8]).astype(int)
        X["is_winter"] = X["month_num"].isin([12, 1, 2]).astype(int)

        # 新增高阶/交互与沉底信心指标
        # 鲁棒性增强：如果 pred_df 还没跑过 attach_price_prior_features，这里尝试手动提取
        if "realtime_price_prior" not in X.columns:
            from src.processor.DataProcessor import DataProcessor
            # 这里的 horizon_days 默认取 1，因为 PriceForecaster 主要用于 D+1
            rt_p, _ = DataProcessor._extract_price_priors(X, horizon_days=1)
            X["realtime_price_prior"] = rt_p.fillna(0.0)

        if "bidding_space_inv" not in X.columns:
            X["bidding_space_inv"] = 1.0 / (X["竞价空间_mid_pressure"].clip(lower=0) + 100.0)
        if "bidding_space_sq" not in X.columns:
            X["bidding_space_sq"] = (X["竞价空间_mid_pressure"] / 1000.0) ** 2
        if "net_load_mid" not in X.columns:
            X["net_load_mid"] = X[mid_l] - X[mid_w] - X[mid_s]
        if "net_load_peak_inter" not in X.columns:
            X["net_load_peak_inter"] = X["net_load_mid"] * is_peak
        if "tight_supply_index" not in X.columns:
            X["tight_supply_index"] = X[hi_l] - X[lo_w] - X[lo_s] - X["联络线"]

        prior = X["realtime_price_prior"]
        if "is_sink_price" not in X.columns:
            X["is_sink_price"] = (prior < 300).astype(float)
        if "is_sink_space" not in X.columns:
            X["is_sink_space"] = (X["竞价空间_mid_pressure"] < 15000).astype(float)
        if "sink_confidence" not in X.columns:
            X["sink_confidence"] = X["is_sink_price"] * X["is_sink_space"]
        if "prior_volatility_4h" not in X.columns:
            X["prior_volatility_4h"] = prior.rolling(16, min_periods=1).std().fillna(0.0)
        if "prior_diff_1h" not in X.columns:
            X["prior_diff_1h"] = prior.diff(4).fillna(0.0)
        if "prior_smooth_1h" not in X.columns:
            X["prior_smooth_1h"] = prior.rolling(4, min_periods=1).mean().fillna(0.0)

        # 尖峰信心指标
        if "is_spike_price" not in X.columns:
            X["is_spike_price"] = (prior > 400).astype(float)
        if "is_spike_space" not in X.columns:
            X["is_spike_space"] = (X["竞价空间_mid_pressure"] > 18000).astype(float)
        if "spike_confidence" not in X.columns:
            X["spike_confidence"] = X["is_spike_price"] * X["is_spike_space"] * (10.0 / (X["prior_volatility_4h"] + 10.0))

        # 趋势一致性
        if "slope_match_idx" not in X.columns:
            load_diff = X[mid_l].diff(4).fillna(0.0)
            X["slope_match_idx"] = (np.sign(load_diff) == np.sign(X["prior_diff_1h"])).astype(float)
        
        # 先验信任度（默认逻辑）
        if "prior_trust_score" not in X.columns:
            X["prior_trust_score"] = 0.5

        if "shift_192" not in X.columns:
            if "实时电价" in X.columns:
                X["shift_192"] = pd.to_numeric(X["实时电价"], errors="coerce").shift(192).fillna(0.0)
            else:
                X["shift_192"] = 0.0
            X["shift_192_missing"] = 1.0
        else:
            X["shift_192_missing"] = pd.to_numeric(X["shift_192"], errors="coerce").isna().astype(float)
            X["shift_192"] = pd.to_numeric(X["shift_192"], errors="coerce").fillna(0.0)

        for c in (
            "realtime_price_prior",
            "dayahead_price_prior",
            "pred_spread_prior",
            "pred_spread_prior_shift_192",
        ):
            miss = f"{c}_missing"
            if c not in X.columns:
                X[c] = 0.0
                X[miss] = 1.0
            else:
                X[miss] = pd.to_numeric(X[c], errors="coerce").isna().astype(float)
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)

        return X.fillna(0.0)

    @staticmethod
    def _add_reference_clean_features(df: pd.DataFrame) -> pd.DataFrame:
        """参考项目风格特征，只保留强价格先验和干净供需/竞价空间。"""
        X = df.copy()
        eps = 1e-8

        for col in ("系统负荷", "风电", "光伏", "联络线", "竞价空间"):
            if col not in X.columns:
                X[col] = 0.0
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        if "新能源" not in X.columns:
            X["新能源"] = X["风电"] + X["光伏"]
        X["新能源"] = pd.to_numeric(X["新能源"], errors="coerce").fillna(
            X["风电"] + X["光伏"]
        )

        for col in ("hour", "month_num"):
            if col not in X.columns:
                X[col] = 0.0
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        for col in (
            "realtime_price_prior",
            "dayahead_price_prior",
            "pred_spread_prior",
            "pred_spread_prior_shift_192",
            "shift_192",
        ):
            if col not in X.columns:
                X[col] = 0.0
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

        for col in ("系统负荷", "新能源", "光伏", "联络线", "竞价空间"):
            X[f"log_{col}"] = np.log(X[col].clip(lower=eps))

        X["bidding_space_ratio"] = X["竞价空间"] / X["系统负荷"].clip(lower=eps)
        return X.fillna(0.0)
