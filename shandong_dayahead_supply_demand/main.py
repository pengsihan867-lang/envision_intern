from __future__ import annotations
import argparse
import copy
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger

from src.models.base_forecaster import QuantileLGBMForecaster
from src.models.LoadFeatures import LoadForecaster
from src.models.PriceFeatures import PriceForecaster
from src.models.SolarFeatures import SolarForecaster
from src.models.WindFeatures import WindForecaster
from src.processor.DataProcessor import DataProcessor
from src.utils.core import load_yaml_config, parse_date_range
from src.utils.quantile_layout import (
    interval_end_col_names,
    target_q_col,
)
from src.utils.calibration import (
    apply_conformal_delta,
    apply_non_negative_floor,
    apply_solar_zero_constraint,
    build_price_regime,
    build_time_bucket,
    enforce_monotonic_quantiles,
    fit_global_conformal_delta,
    fit_group_conformal_deltas,
)
from src.utils.bias_correction import (
    TypicalDayBiasConfig,
    apply_typical_day_bias_shift,
)
from src.utils.residual_delta_calibration import (
    ResidualDeltaConfig,
    apply_residual_delta_artifact,
    build_delta_feature_frame,
    build_residual_artifact_path,
    fit_residual_delta_artifact,
    load_residual_artifact,
    save_residual_artifact,
)


def _decode_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """兼容部分 Windows 环境下中文列名被错误解码的 CSV。"""
    cols = list(df.columns)
    if any("ʵʱ" in c for c in cols):
        try:
            out = df.copy()
            out.columns = [c.encode("latin1", errors="ignore").decode("gbk", errors="ignore") for c in cols]
            return out
        except Exception:
            return df
    return df


def _default_weather(load_df: pd.DataFrame) -> pd.DataFrame:
    """日前电价 demo 旧逻辑：不让气象/物理预测主导电价曲线。"""
    weather = load_df[["timestamp"]].copy()
    for c in ["ENS_AVG.TMP", "ENS_AVG.WS", "ENS_AVG.poai"]:
        weather[c] = 0.0
    return weather


class DayAheadForecastTask:
    """完整 D+1 概率分位数预测流程封装。

    Attributes:
        processor:        DataProcessor
        alphas:           升序分位水平，例如稠密网格 [0.05, …, 0.95]
        train_window_map: {target_col: 训练窗口天数}
        lgb_params_map:   {target_col: lgb_params dict}
        feature_cols:     {temperature, wind_speed, solar_irradiance} 列名映射
    """

    _PHYSICAL_TARGETS = ("系统负荷", "风电", "光伏")
    _PHYSICAL_LABEL_COL = {
        "系统负荷": "系统负荷",
        "风电": "风电预测",
        "光伏": "光伏预测",
    }

    def __init__(
        self,
        weather_df: pd.DataFrame,
        load_df: pd.DataFrame,
        config: dict,
    ):
        self.processor = DataProcessor(weather_df=weather_df, load_df=load_df, config=config)
        self.config = config
        bp = config["business_params"]
        self.alphas = list(bp["alphas"])
        self.train_window_map = dict(bp["train_window_days"])
        self.lgb_params_map = dict(config["lgb_params"])
        self.feature_cols = dict(config["feature_columns"])
        self.price_target_mode = str(
            config.get("business_params", {}).get("price_target_mode", "absolute")
        ).lower()
        if self.price_target_mode not in {"absolute", "spread", "realtime_residual"}:
            raise ValueError(
                "business_params.price_target_mode 仅支持 "
                f"absolute/spread/realtime_residual，当前={self.price_target_mode}"
            )
        self.price_feature_mode = str(
            config.get("business_params", {}).get("price_feature_mode", "full")
        ).lower()
        self.gating_cfg = dict(config.get("price_prior_gating", {}))
        self.gating_enabled = bool(self.gating_cfg.get("enabled", False))
        self.gating_lookback_days = int(self.gating_cfg.get("lookback_days", 3))
        self.gating_mape_floor = float(self.gating_cfg.get("mape_floor", 50.0))
        self.gating_mape_threshold = float(self.gating_cfg.get("mape_threshold", 0.45))
        self.gating_mae_threshold = float(self.gating_cfg.get("mae_threshold", 120.0))
        self.gating_corr_threshold = float(self.gating_cfg.get("corr_threshold", 0.30))
        self.gating_mode = str(self.gating_cfg.get("mode", "hard_switch")).lower()
        self.gating_fallback_price_target_mode = str(
            self.gating_cfg.get("fallback_price_target_mode", "absolute")
        ).lower()
        self.gating_fallback_price_feature_mode = str(
            self.gating_cfg.get("fallback_price_feature_mode", "full_no_prior")
        ).lower()
        self.model_backend = "lgbm"
        self.postprocess_cfg = dict(config.get("postprocess", {}))
        self.calib_cfg = dict(config.get("calibration", {}))
        self.calib_enabled = bool(self.calib_cfg.get("enabled", False))
        self.calib_window_days = int(self.calib_cfg.get("window_days", 30))
        self.calib_min_samples = int(self.calib_cfg.get("min_samples", 96))
        self.calib_grouped_targets = set(self.calib_cfg.get("grouped_targets", ["实时电价"]))
        self.calib_group_min_samples = int(self.calib_cfg.get("grouped_min_samples", 48))
        self.calib_delta_scale = float(self.calib_cfg.get("delta_scale", 1.0))
        self.calib_group_delta_cap_ratio = float(self.calib_cfg.get("group_delta_cap_ratio", 1.5))
        _gcap = self.calib_cfg.get("global_delta_cap", None)
        self.calib_global_delta_cap = None if _gcap is None else float(_gcap)
        self.calib_price_regime_thresholds = tuple(
            float(x) for x in self.calib_cfg.get("price_regime_thresholds", [0.0, 55.0, 300.0])
        )
        self.bias_cfg = dict(config.get("typical_day_bias", {}))
        self.bias_enabled = bool(self.bias_cfg.get("enabled", False))
        self.bias_targets = set(self.bias_cfg.get("targets", ["系统负荷", "风电", "光伏", "实时电价"]))
        self.bias_fit_stage = str(self.bias_cfg.get("fit_stage", "post_calibration")).lower()
        self.bias_params = TypicalDayBiasConfig(
            enabled=self.bias_enabled,
            n_clusters=int(self.bias_cfg.get("n_clusters", 6)),
            min_days=int(self.bias_cfg.get("min_days", 12)),
            min_cluster_days=int(self.bias_cfg.get("min_cluster_days", 3)),
            shrinkage=float(self.bias_cfg.get("shrinkage", 0.7)),
            random_state=int(self.bias_cfg.get("random_state", 42)),
            use_elbow=bool(self.bias_cfg.get("use_elbow", False)),
            k_range=tuple(int(x) for x in self.bias_cfg.get("k_range", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])),
            cluster_history_days=int(self.bias_cfg.get("cluster_history_days", 500)),
            cluster_train_start=str(self.bias_cfg.get("cluster_train_start", "2023-01-01")),
            cluster_train_end=str(self.bias_cfg.get("cluster_train_end", "2025-12-31")),
            cache_enabled=bool(self.bias_cfg.get("cache_enabled", True)),
            cache_dir=str(self.bias_cfg.get("cache_dir", "result/cluster_cache")),
            force_retrain=bool(self.bias_cfg.get("force_retrain", False)),
        )
        self.residual_cfg = dict(config.get("residual_delta_calibration", {}))
        self.residual_enabled = bool(self.residual_cfg.get("enabled", False))
        self.residual_targets = set(self.residual_cfg.get("targets", ["系统负荷", "风电", "光伏", "实时电价"]))
        self.residual_params = ResidualDeltaConfig(
            enabled=self.residual_enabled,
            targets=tuple(self.residual_cfg.get("targets", ["系统负荷", "风电", "光伏", "实时电价"])),
            history_days=int(self.residual_cfg.get("history_days", 500)),
            train_start=str(self.residual_cfg.get("train_start", "2023-01-01")),
            train_end=str(self.residual_cfg.get("train_end", "2025-12-31")),
            rolling_train_window_days=int(self.residual_cfg.get("rolling_train_window_days", 45)),
            rolling_step_days=int(self.residual_cfg.get("rolling_step_days", 1)),
            min_samples=int(self.residual_cfg.get("min_samples", 96 * 20)),
            cache_enabled=bool(self.residual_cfg.get("cache_enabled", True)),
            cache_dir=str(self.residual_cfg.get("cache_dir", "result/residual_delta_cache")),
            cache_policy=str(self.residual_cfg.get("cache_policy", "fixed")),
            fixed_cache_tag=str(self.residual_cfg.get("fixed_cache_tag", "fixed")),
            force_retrain=bool(self.residual_cfg.get("force_retrain", False)),
            horizon_days=int(self.residual_cfg.get("horizon_days", 1)),
            lower_scale=float(self.residual_cfg.get("lower_scale", 1.0)),
            upper_scale=float(self.residual_cfg.get("upper_scale", 1.0)),
            confidence_shrink=bool(self.residual_cfg.get("confidence_shrink", False)),
            lower_cap=None if self.residual_cfg.get("lower_cap", None) is None else float(self.residual_cfg.get("lower_cap")),
            upper_cap=None if self.residual_cfg.get("upper_cap", None) is None else float(self.residual_cfg.get("upper_cap")),
            xgb_params=dict(self.residual_cfg.get("xgb_params", {})) or ResidualDeltaConfig().xgb_params,
        )
        logger.info(f"模型后端: {self.model_backend}")
        logger.info(f"电价目标模式: {self.price_target_mode}")
        logger.info(f"电价特征模式: {self.price_feature_mode}")
        if self.gating_enabled:
            logger.info(
                "先验可靠性 gating: enabled, lookback_days={}, mape_threshold={}, mae_threshold={}, corr_threshold={}, fallback=({}, {})",
                self.gating_lookback_days,
                self.gating_mape_threshold,
                self.gating_mae_threshold,
                self.gating_corr_threshold,
                self.gating_fallback_price_target_mode,
                self.gating_fallback_price_feature_mode,
            )

    def _new_lgbm_forecaster(self, target_col: str) -> QuantileLGBMForecaster:
        params = self.lgb_params_map[target_col]
        if target_col == "系统负荷":
            return LoadForecaster(
                alphas=self.alphas,
                lgb_params=params,
                col_temp=self.feature_cols["temperature"],
                col_poai=self.feature_cols["solar_irradiance"],
            )
        if target_col == "风电":
            return WindForecaster(
                alphas=self.alphas,
                lgb_params=params,
                col_ws=self.feature_cols["wind_speed"],
                col_temp=self.feature_cols["temperature"],
            )
        if target_col == "光伏":
            return SolarForecaster(
                alphas=self.alphas,
                lgb_params=params,
                col_poai=self.feature_cols["solar_irradiance"],
                col_temp=self.feature_cols["temperature"],
            )
        if target_col == "实时电价":
            return PriceForecaster(
                alphas=self.alphas,
                lgb_params=params,
                feature_mode=self.price_feature_mode,
            )
        raise ValueError(f"未知目标列: {target_col}")

    def _new_forecaster(self, target_col: str):
        return self._new_lgbm_forecaster(target_col)

    def _attach_prior_trust_score(self, df: pd.DataFrame, history_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """计算先验信任度特征。
        
        对于训练集：使用 rolling MAE 并 shift(96) 确保不穿越。
        对于预测集：使用 history_df 最后一天的 MAE 作为全天常数。
        """
        out = df.copy()
        if "realtime_price_prior" not in out.columns:
            return out
            
        prior = pd.to_numeric(out["realtime_price_prior"], errors="coerce")
        
        if "实时电价" in out.columns and history_df is None:
            # 训练集逻辑
            truth = pd.to_numeric(out["实时电价"], errors="coerce")
            # 计算最近 24 小时的 MAE，并滞后 96 点
            recent_mae = (prior - truth).abs().rolling(96, min_periods=1).mean().shift(96).fillna(50.0)
            out["prior_trust_score"] = 50.0 / (recent_mae + 50.0)
        elif history_df is not None and "实时电价" in history_df.columns:
            # 预测集逻辑：取历史最后 24 小时的平均误差
            hist = history_df.tail(96).copy()
            rt_p, _ = DataProcessor._extract_price_priors(hist, horizon_days=1)
            truth = pd.to_numeric(hist["实时电价"], errors="coerce")
            mae = (rt_p - truth).abs().mean()
            if not np.isfinite(mae): mae = 50.0
            out["prior_trust_score"] = 50.0 / (mae + 50.0)
        else:
            out["prior_trust_score"] = 0.5
            
        return out

    def _attach_train_physical_quantile_proxies(
        self,
        train_df: pd.DataFrame,
        horizon_days: int = 1,
    ) -> pd.DataFrame:
        """为电价训练集补齐物理量分位代理列（基于历史滚动经验分位）。"""
        out = train_df.copy()
        if "timestamp" in out.columns:
            out = out.sort_values("timestamp").reset_index(drop=True)
        source_map = {
            "系统负荷": ["系统负荷"],
            "风电": ["风电预测", "风电"],
            "光伏": ["光伏预测", "光伏"],
        }

        def _pick_first_available(candidates):
            for c in candidates:
                if c in out.columns:
                    return pd.to_numeric(out[c], errors="coerce")
            return pd.Series(0.0, index=out.index)

        load = _pick_first_available(source_map["系统负荷"]).fillna(0.0)
        wind = _pick_first_available(source_map["风电"]).fillna(0.0)
        solar = _pick_first_available(source_map["光伏"]).fillna(0.0)

        # 用历史滚动经验分位作为训练代理，避免各 alpha 同点值导致的宽度特征退化。
        periods_per_day = int(self.config.get("business_params", {}).get("periods_per_day", 96))
        win_days = max(7, int(self.train_window_map.get("实时电价", 30)))
        win = max(periods_per_day * 7, periods_per_day * win_days)
        minp = max(periods_per_day, win // 5)
        period_win = max(7, win_days)
        period_minp = max(3, period_win // 4)

        for name, s in [("系统负荷", load), ("风电", wind), ("光伏", solar)]:
            hist = pd.to_numeric(s, errors="coerce").shift(1)
            roll = hist.rolling(window=win, min_periods=minp)
            expand = hist.expanding(min_periods=1)
            if "period" in out.columns:
                period_series = pd.to_numeric(out["period"], errors="coerce")
            else:
                period_series = pd.Series(np.nan, index=out.index)
            for alpha in self.alphas:
                q_global = roll.quantile(alpha).fillna(expand.quantile(alpha))
                if period_series.notna().any():
                    tmp = pd.DataFrame({"period": period_series, "hist": hist})
                    q_period = (
                        tmp.groupby("period", dropna=False)["hist"]
                        .transform(
                            lambda x: x.rolling(window=period_win, min_periods=period_minp).quantile(alpha)
                        )
                    )
                    q = pd.to_numeric(q_period, errors="coerce").fillna(q_global)
                else:
                    q = q_global
                q = q.fillna(s)
                out[target_q_col(name, alpha)] = q

        if "联络线" not in out.columns:
            out["联络线"] = 0.0
        out["联络线"] = pd.to_numeric(out["联络线"], errors="coerce").fillna(0.0)

        # 调整顺序：先注入电价先验，再计算基于先验的信心特征
        out = self.processor.attach_price_prior_features(
            out,
            horizon_days=horizon_days,
        )
        out = self._attach_prior_trust_score(out)
        out = self.processor.augment_price_physical_features(out, self.alphas)
        return out

    def _attach_price_prior_for_pred(
        self,
        pred_df: pd.DataFrame,
        history_df: pd.DataFrame,
        horizon_days: int = 1,
    ) -> pd.DataFrame:
        """为电价预测集注入先验特征，shift_192 仅使用 <D 历史。"""
        return self.processor.attach_price_prior_features(
            target_df=pred_df,
            history_df=history_df,
            horizon_days=horizon_days,
        )

    @staticmethod
    def _resolve_price_target_for_train(train_df: pd.DataFrame, mode: str) -> pd.Series:
        y_rt = pd.to_numeric(train_df.get("实时电价"), errors="coerce")
        mode = str(mode).lower()
        if mode == "absolute":
            return y_rt
        if mode == "spread":
            anchor = pd.to_numeric(train_df.get("dayahead_price_prior"), errors="coerce")
            return y_rt - anchor
        if mode == "realtime_residual":
            anchor = pd.to_numeric(train_df.get("realtime_price_prior"), errors="coerce")
            return y_rt - anchor
        raise ValueError(f"未知 price_target_mode: {mode}")

    def _price_anchor_series(self, pred_with_lag: pd.DataFrame) -> pd.Series | None:
        if self.price_target_mode == "spread":
            return pd.to_numeric(pred_with_lag.get("dayahead_price_prior"), errors="coerce").fillna(0.0)
        if self.price_target_mode == "realtime_residual":
            return pd.to_numeric(pred_with_lag.get("realtime_price_prior"), errors="coerce").fillna(0.0)
        return None

    def _project_price_target_quantiles_to_price(
        self,
        pred_with_lag: pd.DataFrame,
        price_q_df: pd.DataFrame,
        target_key: str = "实时电价",
    ) -> pd.DataFrame:
        """非 absolute 模式：把残差/价差分位回加对应先验，还原实时电价分位。"""
        anchor = self._price_anchor_series(pred_with_lag)
        if anchor is None:
            return price_q_df
        out = price_q_df.copy()
        q_cols = self._q_cols(target_key)
        anchor_values = anchor.to_numpy()
        for c in q_cols:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).to_numpy() + anchor_values
        return out

    def _project_price_target_point_to_price(
        self,
        pred_with_lag: pd.DataFrame,
        point_pred: pd.Series,
    ) -> pd.Series:
        """非 absolute 模式点预测复原为实时电价。"""
        anchor = self._price_anchor_series(pred_with_lag)
        if anchor is None:
            return pd.to_numeric(point_pred, errors="coerce")
        pt = pd.to_numeric(point_pred, errors="coerce").fillna(0.0)
        return pt + anchor

    def _compute_recent_prior_quality(
        self,
        D: pd.Timestamp,
        horizon_days: int = 1,
    ) -> dict[str, float | bool | str]:
        """用 D 之前最近 N 天评估 D+n 实时电价先验可靠性。"""
        result: dict[str, float | bool | str] = {
            "recent_prior_mape": np.nan,
            "recent_prior_mae": np.nan,
            "recent_prior_bias": np.nan,
            "recent_prior_corr": np.nan,
            "recent_prior_samples": 0.0,
            "is_prior_reliable": False,
            "gating_mode": "prior_only" if not self.gating_enabled else "fallback",
        }
        D = pd.Timestamp(D).normalize()
        h = max(1, int(horizon_days))
        anchor_date = D - pd.Timedelta(days=h - 1)
        lookback = max(1, int(self.gating_lookback_days))
        hist = self.processor.merged_df.copy()
        hist["date"] = pd.to_datetime(hist["date"]).dt.normalize()
        # 仅使用 anchor_date 之前的信息
        hist = hist[(hist["date"] >= anchor_date - pd.Timedelta(days=lookback)) & (hist["date"] < anchor_date)].copy()
        if hist.empty or "实时电价" not in hist.columns:
            return result

        rt_prior, _ = DataProcessor._extract_price_priors(
            hist,
            horizon_days=horizon_days,
        )
        y_true = pd.to_numeric(hist["实时电价"], errors="coerce")
        y_prior = pd.to_numeric(rt_prior, errors="coerce")
        valid = y_true.notna() & y_prior.notna()
        if valid.sum() < max(24, int(self.config.get("business_params", {}).get("periods_per_day", 96))):
            return result

        err = y_true[valid] - y_prior[valid]
        abs_err = err.abs()
        denom = y_true[valid].abs().clip(lower=float(self.gating_mape_floor))
        corr = y_true[valid].corr(y_prior[valid])
        if not np.isfinite(corr):
            corr = np.nan

        recent_mape = float((abs_err / denom).mean())
        recent_mae = float(abs_err.mean())
        recent_bias = float(err.mean())
        recent_corr = float(corr) if np.isfinite(corr) else np.nan
        reliable = (
            recent_mape <= float(self.gating_mape_threshold)
            and recent_mae <= float(self.gating_mae_threshold)
            and np.isfinite(recent_corr)
            and recent_corr >= float(self.gating_corr_threshold)
        )
        result.update({
            "recent_prior_mape": recent_mape,
            "recent_prior_mae": recent_mae,
            "recent_prior_bias": recent_bias,
            "recent_prior_corr": recent_corr,
            "recent_prior_samples": float(valid.sum()),
            "is_prior_reliable": bool(reliable),
            "gating_mode": "prior" if reliable else "fallback",
        })
        return result

    def _residual_params_for_horizon(self, horizon_days: int) -> ResidualDeltaConfig:
        h = max(1, int(horizon_days))
        return replace(self.residual_params, horizon_days=h)

    def _predict_price_for_mode(
        self,
        train_with_lag: pd.DataFrame,
        pred_with_lag: pd.DataFrame,
        history_df: pd.DataFrame,
        target_mode: str,
        feature_mode: str,
        horizon_days: int = 1,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """按指定目标/特征模式训练并预测电价，返回点预测和分位。"""
        old_target_mode = self.price_target_mode
        old_feature_mode = self.price_feature_mode
        try:
            self.price_target_mode = str(target_mode).lower()
            self.price_feature_mode = str(feature_mode).lower()
            train_mode_df = train_with_lag.copy()
            train_mode_df["实时电价"] = self._resolve_price_target_for_train(
                train_mode_df,
                self.price_target_mode,
            )

            forecaster = self._new_forecaster("实时电价")
            forecaster.train(train_mode_df)

            # 关键修复：显式增强特征，确保后续校准逻辑能拿到 prior_smooth_1h 等特征
            pred_with_lag_augmented = forecaster._add_features(pred_with_lag.copy())

            point_head = self._fit_price_point_head(forecaster, train_mode_df)
            price_point_pred = self._predict_price_point_head(forecaster, pred_with_lag_augmented, point_head)
            price_point_pred = self._project_price_target_point_to_price(pred_with_lag_augmented, price_point_pred)
            price_q_df = forecaster.predict(pred_with_lag_augmented)
            price_q_df = self._project_price_target_quantiles_to_price(
                pred_with_lag=pred_with_lag_augmented,
                price_q_df=price_q_df,
                target_key="实时电价",
            )
            price_q_df = self._apply_interval_calibration(
                target_key="实时电价",
                label_col="实时电价",
                forecaster=forecaster,
                train_df=train_mode_df,
                pred_meta_df=pred_with_lag_augmented,
                pred_q_df=price_q_df,
            )
            price_q_df = self._apply_residual_delta_calibration(
                target_key="实时电价",
                label_col="实时电价",
                history_df=history_df,
                pred_meta_df=pred_with_lag_augmented,
                pred_q_df=price_q_df,
                horizon_days=horizon_days,
            )
            return price_point_pred, price_q_df
        finally:
            self.price_target_mode = old_target_mode
            self.price_feature_mode = old_feature_mode

    def _q_cols(self, target_key: str) -> tuple[str, ...]:
        return tuple(target_q_col(target_key, a) for a in self.alphas)

    def _slice_calibration_window(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """取训练集尾部窗口作为校准样本。"""
        if train_df.empty:
            return train_df
        out = train_df.copy()
        out["date"] = pd.to_datetime(out["date"])
        if self.calib_window_days <= 0:
            return out
        cutoff = out["date"].max() - pd.Timedelta(days=int(self.calib_window_days) - 1)
        return out[out["date"] >= cutoff].copy()

    def _split_train_calibration_window(
        self, train_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """按时间切分训练/校准窗口，避免校准残差来自训练内预测。"""
        if train_df.empty:
            return train_df, train_df
        calib_df = self._slice_calibration_window(train_df)
        if calib_df.empty:
            return train_df, calib_df
        calib_start = pd.to_datetime(calib_df["date"]).min()
        core_df = train_df[pd.to_datetime(train_df["date"]) < calib_start].copy()
        return core_df, calib_df

    def _slice_bias_cluster_window(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """聚类训练窗口：先按配置日期窗截取，再取最近 N 天。"""
        if train_df.empty:
            return train_df
        out = train_df.copy()
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        start = pd.Timestamp(self.bias_params.cluster_train_start).normalize()
        end = pd.Timestamp(self.bias_params.cluster_train_end).normalize()
        out = out[(out["date"] >= start) & (out["date"] <= end)].copy()
        if out.empty:
            return out
        n_days = max(1, int(self.bias_params.cluster_history_days))
        keep_dates = sorted(out["date"].dropna().unique())[-n_days:]
        return out[out["date"].isin(keep_dates)].copy()

    def _build_bias_cluster_frame(
        self,
        target_key: str,
        label_col: str,
        history_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """用 <D 的全历史构造聚类窗口候选集，避免被训练窗天数限制。"""
        if history_df.empty:
            return history_df
        base = history_df.copy()
        base = self.processor.attach_period_lags(base, history_df, label_col, lags_in_days=(1, 7))
        base = self.processor.attach_daily_summary_lags(base, history_df, label_col, lag_days=1)
        if target_key == "实时电价":
            base["shift_192"] = (
                pd.to_numeric(base["实时电价"], errors="coerce").shift(192).fillna(0.0)
            )
            base = self._attach_train_physical_quantile_proxies(base, horizon_days=1)
        return base

    def _residual_candidate_dates(self, history_df: pd.DataFrame) -> list[pd.Timestamp]:
        if history_df.empty:
            return []
        dates = pd.to_datetime(history_df["date"]).dt.normalize()
        start = pd.Timestamp(self.residual_params.train_start).normalize()
        end = pd.Timestamp(self.residual_params.train_end).normalize()
        valid = sorted(pd.Series(dates[(dates >= start) & (dates <= end)]).dropna().unique())
        valid = [pd.Timestamp(d).normalize() for d in valid]
        n_days = max(1, int(self.residual_params.history_days))
        step = max(1, int(self.residual_params.rolling_step_days))
        valid = valid[-n_days:]
        return valid[::step]

    def _build_actual_physical_quantiles_for_date(self, pred_df: pd.DataFrame) -> pd.DataFrame:
        """历史电价 rolling OOS 用：用当日真实/日前物理量构造物理量分位代理。"""
        base = pred_df[["date", "period", "timestamp"]].copy()
        source_map = {
            "系统负荷": ["系统负荷", "系统负荷预测"],
            "风电": ["风电预测", "风电"],
            "光伏": ["光伏预测", "光伏"],
        }
        for target, candidates in source_map.items():
            src = next((c for c in candidates if c in pred_df.columns), None)
            s = pd.to_numeric(pred_df[src], errors="coerce").fillna(0.0) if src else pd.Series(0.0, index=pred_df.index)
            for alpha in self.alphas:
                base[target_q_col(target, alpha)] = s.values
        return base

    def _rolling_oos_predict_for_residual(
        self,
        target_key: str,
        label_col: str,
        D: pd.Timestamp,
        horizon_days: int = 1,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """严格用 T 日前数据训练并预测 T，返回当日特征、校准后分位与真实值。"""
        h = max(1, int(horizon_days))
        anchor_date = pd.Timestamp(D).normalize() - pd.Timedelta(days=h - 1)
        window = int(self.residual_params.rolling_train_window_days)
        train_df, pred_df = self.processor.split_for_target_date(
            D, train_window_days=window, horizon_days=h
        )
        if train_df.empty or pred_df.empty or label_col not in pred_df.columns:
            return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)

        pred_df = DataProcessor.align_physical_algorithms(pred_df, horizon_days=h)
        history_df = self.processor.merged_df
        history_df = history_df[history_df["timestamp"] < anchor_date]

        if target_key in self._PHYSICAL_TARGETS:
            train_with_lag = self.processor.attach_period_lags(
                train_df, train_df, label_col, lags_in_days=(1, 7)
            )
            train_with_lag = self.processor.attach_daily_summary_lags(
                train_with_lag, train_df, label_col, lag_days=1
            )
            pred_with_lag = self.processor.attach_period_lags(
                pred_df, history_df, label_col, lags_in_days=(1, 7)
            )
            pred_with_lag = self.processor.attach_daily_summary_lags(
                pred_with_lag, history_df, label_col, lag_days=1
            )
        else:
            train_with_lag = self.processor.attach_period_lags(
                train_df, train_df, "实时电价", lags_in_days=(1, 7)
            )
            train_with_lag = self.processor.attach_daily_summary_lags(
                train_with_lag, train_df, "实时电价", lag_days=1
            )
            train_with_lag["shift_192"] = (
                pd.to_numeric(train_with_lag["实时电价"], errors="coerce").shift(192).fillna(0.0)
            )
            train_with_lag = self._attach_train_physical_quantile_proxies(
                train_with_lag,
                horizon_days=h,
            )
            train_with_lag["实时电价"] = self._resolve_price_target_for_train(
                train_with_lag, self.price_target_mode
            )

            pred_with_lag = self.processor.attach_period_lags(
                pred_df, history_df, "实时电价", lags_in_days=(1, 7)
            )
            pred_with_lag = self.processor.attach_daily_summary_lags(
                pred_with_lag, history_df, "实时电价", lag_days=1
            )
            d_minus_2 = history_df.copy()
            d_minus_2["date"] = pd.to_datetime(d_minus_2["date"]) + pd.Timedelta(days=2)
            d_minus_2 = d_minus_2[["date", "period", "实时电价"]].rename(columns={"实时电价": "shift_192"})
            pred_with_lag["date"] = pd.to_datetime(pred_with_lag["date"])
            pred_with_lag = pd.merge(pred_with_lag, d_minus_2, on=["date", "period"], how="left")
            pred_with_lag["shift_192"] = pred_with_lag["shift_192"].fillna(0.0)
            physical_q_df = self._build_actual_physical_quantiles_for_date(pred_df)
            pred_with_lag = self.processor.attach_physical_quantiles(
                pred_with_lag, physical_q_df, target_date=D, alphas=self.alphas
            )
            pred_with_lag = self._attach_price_prior_for_pred(
                pred_with_lag,
                history_df=history_df,
                horizon_days=h,
            )

        forecaster = self._new_forecaster(target_key)
        train_with_lag = self._ensure_forecaster_target_col(
            forecaster, train_with_lag, label_col
        )
        if train_with_lag.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)
        forecaster.train(train_with_lag)
        # 关键修复：显式增强特征，确保训练残差模型时包含 sink_confidence 等高阶特征
        pred_with_lag_augmented = forecaster._add_features(pred_with_lag.copy())
        q_df = forecaster.predict(pred_with_lag_augmented)
        q_df = self._project_price_target_quantiles_to_price(
            pred_with_lag=pred_with_lag_augmented, price_q_df=q_df, target_key=target_key
        )
        q_df = self._apply_interval_calibration(
            target_key=target_key,
            label_col=label_col,
            forecaster=forecaster,
            train_df=train_with_lag,
            pred_meta_df=pred_with_lag_augmented,
            pred_q_df=q_df,
        )
        if target_key in self._PHYSICAL_TARGETS:
            q_df = self._apply_physical_postprocess(
                target_key=target_key,
                pred_meta_df=pred_with_lag_augmented,
                q_df=q_df,
            )
        y_true = pd.to_numeric(pred_df[label_col], errors="coerce").reset_index(drop=True)
        return pred_with_lag_augmented.reset_index(drop=True), q_df.reset_index(drop=True), y_true

    def _fit_or_load_residual_artifact(
        self,
        target_key: str,
        label_col: str,
        history_df: pd.DataFrame,
        q_cols: tuple[str, ...],
        q_mid_col: str,
        horizon_days: int = 1,
    ):
        residual_cfg = self._residual_params_for_horizon(horizon_days)
        dates = self._residual_candidate_dates(history_df)
        if str(residual_cfg.cache_policy).lower() == "rolling":
            cache_tag = dates[-1].strftime("%Y%m%d") if dates else "empty"
        else:
            cache_tag = str(residual_cfg.fixed_cache_tag)
        artifact_path = build_residual_artifact_path(
            target_key=target_key,
            q_cols=q_cols,
            q_mid_col=q_mid_col,
            cfg=residual_cfg,
            cache_tag=cache_tag,
        )
        if (
            residual_cfg.cache_enabled
            and not residual_cfg.force_retrain
            and artifact_path.exists()
        ):
            logger.info(
                "残差 delta artifact 命中: target={}, horizon=D+{}, path={}",
                target_key,
                int(residual_cfg.horizon_days),
                artifact_path,
            )
            return load_residual_artifact(artifact_path)

        features, lower_labels, upper_labels = [], [], []
        for i, D in enumerate(dates, 1):
            try:
                meta_df, q_df, y_true = self._rolling_oos_predict_for_residual(
                    target_key=target_key,
                    label_col=label_col,
                    D=D,
                    horizon_days=int(residual_cfg.horizon_days),
                )
                if meta_df.empty or q_df.empty or len(y_true) == 0:
                    continue
                feat = build_delta_feature_frame(
                    meta_df=meta_df,
                    q_df=q_df,
                    q_cols=q_cols,
                    q_mid_col=q_mid_col,
                    exclude_cols={label_col, "实时电价", "系统负荷", "风电", "风电预测", "光伏", "光伏预测"},
                )
                q_low, q_high = q_cols[0], q_cols[-1]
                lower = (pd.to_numeric(q_df[q_low], errors="coerce").reset_index(drop=True) - y_true).clip(lower=0.0)
                upper = (y_true - pd.to_numeric(q_df[q_high], errors="coerce").reset_index(drop=True)).clip(lower=0.0)
                features.append(feat)
                lower_labels.append(lower)
                upper_labels.append(upper)
                if i % 25 == 0:
                    logger.info("残差 rolling OOS 进度: target={}, {}/{}", target_key, i, len(dates))
            except Exception as exc:
                logger.warning("残差 rolling OOS 跳过: target={}, D={}, err={}", target_key, D.date(), exc)
                continue
        if not features:
            return None
        feature_df = pd.concat(features, ignore_index=True)
        lower_delta = pd.concat(lower_labels, ignore_index=True)
        upper_delta = pd.concat(upper_labels, ignore_index=True)
        artifact = fit_residual_delta_artifact(
            target_key=target_key,
            q_cols=q_cols,
            q_mid_col=q_mid_col,
            feature_df=feature_df,
            lower_delta=lower_delta,
            upper_delta=upper_delta,
            cfg=residual_cfg,
            metadata={
                "rolling_days": len(dates),
                "actual_samples": len(feature_df),
                "horizon_days": int(residual_cfg.horizon_days),
            },
        )
        if artifact is not None and residual_cfg.cache_enabled:
            save_residual_artifact(artifact_path, artifact)
            logger.info(
                "残差 delta artifact 已保存: target={}, horizon=D+{}, path={}",
                target_key,
                int(residual_cfg.horizon_days),
                artifact_path,
            )
        return artifact

    def _apply_residual_delta_calibration(
        self,
        target_key: str,
        label_col: str,
        history_df: pd.DataFrame,
        pred_meta_df: pd.DataFrame,
        pred_q_df: pd.DataFrame,
        horizon_days: int = 1,
    ) -> pd.DataFrame:
        q_cols = self._q_cols(target_key)
        
        # 强制确保 pred_q_df 的列名与 target_key 一致，防止模式切换导致的列名偏移
        out_q_df = pred_q_df.copy()
        if not out_q_df.empty:
            actual_cols = list(out_q_df.columns)
            # 如果列名不包含 target_key，尝试重命名
            if not any(target_key in c for c in actual_cols):
                rename_map = {}
                for i, col in enumerate(actual_cols):
                    if "_q" in col:
                        # 提取分位后缀，如 _q05
                        suffix = col.split("_q")[-1]
                        new_name = f"{target_key}_q{suffix}"
                        rename_map[col] = new_name
                if rename_map:
                    out_q_df = out_q_df.rename(columns=rename_map)
                    logger.info("[XGB Residual] 强制重命名列以匹配模型: {} -> {}", list(rename_map.keys()), list(rename_map.values()))

        if not self.residual_enabled or target_key not in self.residual_targets or len(q_cols) < 2:
            return enforce_monotonic_quantiles(out_q_df, q_cols)
        
        _, q_mid_col, _ = interval_end_col_names(target_key, self.alphas)
        if q_mid_col not in out_q_df.columns:
            return enforce_monotonic_quantiles(out_q_df, q_cols)
            
        residual_cfg = self._residual_params_for_horizon(horizon_days)
        artifact = self._fit_or_load_residual_artifact(
            target_key=target_key,
            label_col=label_col,
            history_df=history_df,
            q_cols=q_cols,
            q_mid_col=q_mid_col,
            horizon_days=int(residual_cfg.horizon_days),
        )
        if artifact is None:
            return enforce_monotonic_quantiles(out_q_df, q_cols)
            
        return apply_residual_delta_artifact(
            artifact=artifact,
            pred_meta_df=pred_meta_df.reset_index(drop=True),
            pred_q_df=out_q_df.reset_index(drop=True),
            cfg=residual_cfg,
        )

    @staticmethod
    def _ensure_forecaster_target_col(forecaster, train_df: pd.DataFrame, label_col: str) -> pd.DataFrame:
        """兼容物理量模型 target_col 与标签列名不一致。"""
        out = train_df.copy()
        model_target = getattr(forecaster, "target_col", None)
        if model_target and model_target not in out.columns and label_col in out.columns:
            out[model_target] = out[label_col]
        return out

    def _apply_physical_postprocess(
        self,
        target_key: str,
        pred_meta_df: pd.DataFrame,
        q_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """物理量后处理：非负约束 + 光伏夜间归零。"""
        q_cols = self._q_cols(target_key)
        out = q_df.copy()

        non_negative_targets = set(self.postprocess_cfg.get("non_negative_targets", ["系统负荷", "风电", "光伏"]))
        if target_key in non_negative_targets:
            out = apply_non_negative_floor(out, list(q_cols), floor=0.0)

        if target_key == "光伏" and bool(self.postprocess_cfg.get("solar_zero_at_night", True)):
            daylight_range = tuple(self.postprocess_cfg.get("solar_daylight_period_range", [24, 72]))
            poai_threshold = float(self.postprocess_cfg.get("solar_poai_threshold", 5.0))
            out = apply_solar_zero_constraint(
                pred_meta_df=pred_meta_df,
                q_df=out,
                q_cols=q_cols,
                poai_col=self.feature_cols.get("solar_irradiance", "ENS_AVG.poai"),
                period_col="period",
                daylight_period_range=(int(daylight_range[0]), int(daylight_range[1])),
                poai_threshold=poai_threshold,
            )

        return enforce_monotonic_quantiles(out, q_cols)

    def _apply_interval_calibration(
        self,
        target_key: str,
        label_col: str,
        forecaster,
        train_df: pd.DataFrame,
        pred_meta_df: pd.DataFrame,
        pred_q_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """基于训练尾窗做 conformal 区间扩张（全局 + 可选分组）。"""
        q_cols = self._q_cols(target_key)
        if len(q_cols) < 2:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)
        q_low, q_high = q_cols[0], q_cols[-1]

        if not self.calib_enabled:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)
        if label_col not in train_df.columns:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)

        train_core_df, calib_df = self._split_train_calibration_window(train_df)
        if calib_df.empty:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)

        calib_forecaster = self._new_forecaster(target_key)
        train_core_df = self._ensure_forecaster_target_col(
            calib_forecaster, train_core_df, label_col
        )
        if train_core_df.empty:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)
        calib_forecaster.train(train_core_df)
        calib_pred = calib_forecaster.predict(calib_df)
        if calib_pred.empty or q_low not in calib_pred.columns or q_high not in calib_pred.columns:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)
        calib_pred = self._project_price_target_quantiles_to_price(
            pred_with_lag=calib_df,
            price_q_df=calib_pred,
            target_key=target_key,
        )
        calib_pred = calib_pred.reset_index(drop=True)

        y_true = pd.to_numeric(calib_df[label_col], errors="coerce")
        if target_key == "实时电价" and self.price_target_mode != "absolute":
            anchor = self._price_anchor_series(calib_df)
            if anchor is not None:
                y_true = y_true + anchor
        y_true = y_true.reset_index(drop=True)
        global_delta = fit_global_conformal_delta(
            y_true=y_true,
            q_low=calib_pred[q_low],
            q_high=calib_pred[q_high],
            target_coverage=float(self.alphas[-1] - self.alphas[0]),
            min_samples=self.calib_min_samples,
        )
        global_delta = max(0.0, float(global_delta) * float(self.calib_delta_scale))
        if self.calib_global_delta_cap is not None:
            global_delta = min(global_delta, float(self.calib_global_delta_cap))

        group_series_calib = None
        group_series_pred = None
        group_deltas = None
        if target_key in self.calib_grouped_targets:
            if target_key == "实时电价":
                group_series_calib = build_price_regime(
                    y_true, thresholds=self.calib_price_regime_thresholds
                )
                _, q_med_col, _ = interval_end_col_names(target_key, self.alphas)
                group_series_pred = build_price_regime(
                    pd.to_numeric(pred_q_df[q_med_col], errors="coerce"),
                    thresholds=self.calib_price_regime_thresholds,
                )
            else:
                group_series_calib = build_time_bucket(calib_df.get("hour", pd.Series(np.nan, index=calib_df.index)))
                group_series_pred = build_time_bucket(pred_meta_df.get("hour", pd.Series(np.nan, index=pred_meta_df.index)))
            group_series_calib = pd.Series(group_series_calib).reset_index(drop=True)
            group_series_pred = pd.Series(group_series_pred).reset_index(drop=True)

            group_deltas = fit_group_conformal_deltas(
                y_true=y_true,
                q_low=calib_pred[q_low],
                q_high=calib_pred[q_high],
                groups=group_series_calib,
                target_coverage=float(self.alphas[-1] - self.alphas[0]),
                min_samples=self.calib_group_min_samples,
                fallback_delta=global_delta,
            )
            scaled_group_deltas: dict[str, float] = {}
            for k, d in group_deltas.items():
                dd = max(0.0, float(d) * float(self.calib_delta_scale))
                if self.calib_global_delta_cap is not None:
                    dd = min(dd, float(self.calib_global_delta_cap))
                if np.isfinite(global_delta) and global_delta > 0:
                    dd = min(dd, global_delta * float(self.calib_group_delta_cap_ratio))
                scaled_group_deltas[str(k)] = dd
            group_deltas = scaled_group_deltas

        out = apply_conformal_delta(
            q_df=pred_q_df,
            q_cols=self._q_cols(target_key),
            global_delta=global_delta,
            groups=group_series_pred,
            group_deltas=group_deltas,
        )
        return enforce_monotonic_quantiles(out, self._q_cols(target_key))

    def _apply_typical_day_bias(
        self,
        target_key: str,
        label_col: str,
        forecaster,
        train_df: pd.DataFrame,
        history_df: pd.DataFrame,
        pred_meta_df: pd.DataFrame,
        pred_q_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """用训练尾窗的类 out-of-sample 残差做典型日平移补丁。"""
        q_cols = self._q_cols(target_key)
        if not self.bias_enabled or target_key not in self.bias_targets:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)
        if label_col not in train_df.columns:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)
        if len(q_cols) < 2:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)

        train_core_df, calib_df = self._split_train_calibration_window(train_df)
        cluster_source_df = self._build_bias_cluster_frame(
            target_key=target_key,
            label_col=label_col,
            history_df=history_df,
        )
        cluster_df = self._slice_bias_cluster_window(cluster_source_df)
        if cluster_df.empty:
            cluster_df = calib_df
        if train_core_df.empty or cluster_df.empty:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)

        bias_forecaster = self._new_forecaster(target_key)
        train_core_df = self._ensure_forecaster_target_col(
            bias_forecaster, train_core_df, label_col
        )
        if train_core_df.empty:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)

        bias_forecaster.train(train_core_df)
        cluster_pred = bias_forecaster.predict(cluster_df)
        _, q_med_col, _ = interval_end_col_names(target_key, self.alphas)
        if cluster_pred.empty or q_med_col not in cluster_pred.columns or q_med_col not in pred_q_df.columns:
            return enforce_monotonic_quantiles(pred_q_df, q_cols)

        out = apply_typical_day_bias_shift(
            target_key=target_key,
            q_cols=q_cols,
            q_mid_col=q_med_col,
            calib_meta_df=cluster_df.reset_index(drop=True),
            calib_q_df=cluster_pred.reset_index(drop=True),
            calib_y_true=pd.to_numeric(cluster_df[label_col], errors="coerce").reset_index(drop=True),
            pred_meta_df=pred_meta_df.reset_index(drop=True),
            pred_q_df=pred_q_df.reset_index(drop=True),
            feature_cols=self.feature_cols,
            cfg=self.bias_params,
            periods_per_day=int(self.config.get("business_params", {}).get("periods_per_day", 96)),
        )
        return enforce_monotonic_quantiles(out, q_cols)

    def _fit_price_point_head(self, forecaster, train_df: pd.DataFrame):
        """独立点预测头（L2），用于与区间端点解耦。"""
        X_all = forecaster._add_features(train_df)
        forecaster._validate_features(X_all)
        X = forecaster._ensure_float(X_all[forecaster.FEATURES])
        y = pd.to_numeric(train_df["实时电价"], errors="coerce")
        keep = y.notna() & np.isfinite(y)
        X = X.loc[keep.values]
        y = y.loc[keep.values]
        if len(y) < 50:
            return None
        params = {
            "objective": "regression_l2",
            "metric": "l2",
            "verbosity": -1,
            "seed": 42,
            "feature_fraction_seed": 42,
            "bagging_seed": 42,
            "data_random_seed": 42,
        }
        params.update({k: v for k, v in self.lgb_params_map["实时电价"].items() if k != "alpha"})
        n_rounds = int(params.pop("n_estimators", 200))
        dataset = lgb.Dataset(X, label=y)
        return lgb.train(params, dataset, num_boost_round=n_rounds)

    def _predict_price_point_head(self, forecaster, pred_df: pd.DataFrame, booster) -> pd.Series:
        if booster is None:
            return pd.Series(np.nan, index=pred_df.index, dtype=float)
        X_all = forecaster._add_features(pred_df)
        forecaster._validate_features(X_all)
        X = forecaster._ensure_float(X_all[forecaster.FEATURES])
        pred = booster.predict(X)
        return pd.Series(pd.to_numeric(pred, errors="coerce"), index=pred_df.index, dtype=float)

    def _normalize_physical_override_df(self, physical_override_df: pd.DataFrame) -> pd.DataFrame:
        """把直输物理量数据规范化为电价可消费的分位表结构。"""
        if physical_override_df is None or physical_override_df.empty:
            raise ValueError("physical_override_df 为空，无法直输物理量")
        df = physical_override_df.copy()
        need_keys = ["date", "period", "timestamp"]
        missing_keys = [c for c in need_keys if c not in df.columns]
        if missing_keys:
            raise ValueError(f"physical_override_df 缺少键列: {missing_keys}")
        df["date"] = pd.to_datetime(df["date"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["period"] = pd.to_numeric(df["period"], errors="coerce").astype("Int64")
        base_map = {
            "系统负荷": ["系统负荷", "系统负荷预测"],
            "风电": ["风电", "风电预测"],
            "光伏": ["光伏", "光伏预测"],
        }
        for target, candidates in base_map.items():
            q_cols = [target_q_col(target, a) for a in self.alphas]
            existing = [c for c in q_cols if c in df.columns]
            if existing:
                for c in q_cols:
                    if c not in df.columns:
                        df[c] = pd.to_numeric(df[existing[0]], errors="coerce")
            else:
                src = next((c for c in candidates if c in df.columns), None)
                if src is None:
                    raise ValueError(
                        f"physical_override_df 缺少 {target} 的分位列与真实列，需提供 {q_cols} 或 {candidates}"
                    )
                base = pd.to_numeric(df[src], errors="coerce")
                for c in q_cols:
                    df[c] = base
        return df[["date", "period", "timestamp"] + [target_q_col(t, a) for t in self._PHYSICAL_TARGETS for a in self.alphas]].copy()

    # 单日 pipeline
    def predict_one_day(
        self,
        target_date: pd.Timestamp,
        horizon_days: int = 1,
        physical_override_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """对单个目标日 D 跑全流程。

        Returns:
            (physical_q_df, price_q_df)，均含 date / period 主键 + 各自分位数列。
        """
        D = pd.Timestamp(target_date).normalize()
        physical_blocks = []
        h = max(1, int(horizon_days))
        # 信息集边界：n=1 时 anchor=D, n=2 时 anchor=D-1
        anchor_date = D - pd.Timedelta(days=h - 1)

        if physical_override_df is None:
            # ── 物理量（风光标签列为日前预测序列）──
            for model_key in self._PHYSICAL_TARGETS:
                label_col = self._PHYSICAL_LABEL_COL[model_key]
                window = int(self.train_window_map[model_key])
                train_df, pred_df = self.processor.split_for_target_date(
                    D, train_window_days=window, horizon_days=h
                )
                # 对齐物理量算法列（如 D+2 -> 基础列名）
                pred_df = DataProcessor.align_physical_algorithms(
                    pred_df, horizon_days=h
                )

                train_with_lag = self.processor.attach_period_lags(
                    train_df, train_df, label_col, lags_in_days=(1, 7)
                )
                train_with_lag = self.processor.attach_daily_summary_lags(
                    train_with_lag, train_df, label_col, lag_days=1
                )

                history_df = self.processor.merged_df
                history_df = history_df[history_df["timestamp"] < anchor_date]
                pred_with_lag = self.processor.attach_period_lags(
                    pred_df, history_df, label_col, lags_in_days=(1, 7)
                )
                pred_with_lag = self.processor.attach_daily_summary_lags(
                    pred_with_lag, history_df, label_col, lag_days=1
                )

                forecaster = self._new_forecaster(model_key)
                train_with_lag = self._ensure_forecaster_target_col(
                    forecaster, train_with_lag, label_col
                )
                forecaster.train(train_with_lag)
                # 关键修复：显式增强特征，确保后续校准逻辑能拿到高阶特征
                pred_with_lag_augmented = forecaster._add_features(pred_with_lag.copy())
                q_df = forecaster.predict(pred_with_lag_augmented)
                q_df = self._apply_interval_calibration(
                    target_key=model_key,
                    label_col=label_col,
                    forecaster=forecaster,
                    train_df=train_with_lag,
                    pred_meta_df=pred_with_lag_augmented,
                    pred_q_df=q_df,
                )
                q_df = self._apply_physical_postprocess(
                    target_key=model_key,
                    pred_meta_df=pred_with_lag_augmented,
                    q_df=q_df,
                )
                q_df = self._apply_residual_delta_calibration(
                    target_key=model_key,
                    label_col=label_col,
                    history_df=history_df,
                    pred_meta_df=pred_with_lag_augmented,
                    pred_q_df=q_df,
                    horizon_days=h,
                )
                q_df = self._apply_physical_postprocess(
                    target_key=model_key,
                    pred_meta_df=pred_with_lag_augmented,
                    q_df=q_df,
                )
                block = pd.DataFrame({
                    "date": pred_df["date"].values,
                    "period": pred_df["period"].values,
                    "timestamp": pred_df["timestamp"].values,
                })
                block = pd.concat([block, q_df], axis=1)
                physical_blocks.append(block.set_index(["date", "period", "timestamp"]))

            physical_q_df = pd.concat(physical_blocks, axis=1).reset_index()
        else:
            physical_q_df = self._normalize_physical_override_df(physical_override_df)
            pred_target_date = D
            physical_q_df = physical_q_df[
                pd.to_datetime(physical_q_df["date"]).dt.normalize() == pred_target_date
            ].copy()
            if physical_q_df.empty:
                raise ValueError(f"physical_override_df 在目标预测日 {pred_target_date.date()} 无可用行")

        # ── 电价 ──
        price_window = int(self.train_window_map["实时电价"])
        train_df, pred_df = self.processor.split_for_target_date(
            D, train_window_days=price_window, horizon_days=h
        )
        # 对齐物理量算法列（如 D+2 -> 基础列名），确保联络线、竞价空间等特征也对齐
        pred_df = DataProcessor.align_physical_algorithms(
            pred_df, horizon_days=h
        )

        train_with_lag = self.processor.attach_period_lags(
            train_df, train_df, "实时电价", lags_in_days=(1, 7)
        )
        train_with_lag = self.processor.attach_daily_summary_lags(
            train_with_lag, train_df, "实时电价", lag_days=1
        )
        train_with_lag["shift_192"] = (
            pd.to_numeric(train_with_lag["实时电价"], errors="coerce").shift(192).fillna(0.0)
        )
        train_with_lag = self._attach_train_physical_quantile_proxies(
            train_with_lag,
            horizon_days=h,
        )

        history_df = self.processor.merged_df
        history_df = history_df[history_df["timestamp"] < anchor_date]
        pred_with_lag = self.processor.attach_period_lags(
            pred_df, history_df, "实时电价", lags_in_days=(1, 7)
        )
        pred_with_lag = self.processor.attach_daily_summary_lags(
            pred_with_lag, history_df, "实时电价", lag_days=1
        )
        # shift_192：取 D-2 同分钟的真实电价（保持 < anchor_date 信息集）
        d_minus_2 = history_df.copy()
        d_minus_2["date"] = pd.to_datetime(d_minus_2["date"]) + pd.Timedelta(days=2)
        d_minus_2 = d_minus_2[["date", "period", "实时电价"]].rename(columns={"实时电价": "shift_192"})
        pred_with_lag["date"] = pd.to_datetime(pred_with_lag["date"])
        pred_with_lag = pd.merge(pred_with_lag, d_minus_2, on=["date", "period"], how="left")
        pred_with_lag["shift_192"] = pred_with_lag["shift_192"].fillna(0.0)

        # 调整顺序：先注入电价先验，再注入物理分位（内部会触发信心特征计算）
        pred_with_lag = self._attach_price_prior_for_pred(
            pred_with_lag,
            history_df=history_df,
            horizon_days=h,
        )
        pred_with_lag = self._attach_prior_trust_score(pred_with_lag, history_df=history_df)
        # 注入物理量全分位特征（同时兼容 _pred 中位数列）
        pred_with_lag = self.processor.attach_physical_quantiles(
            pred_with_lag,
            physical_q_df,
            target_date=D,
            alphas=self.alphas,
        )
        
        gating_info = self._compute_recent_prior_quality(D, horizon_days=h)
        use_fallback = bool(self.gating_enabled and not bool(gating_info.get("is_prior_reliable", False)))
        if use_fallback:
            logger.info(
                "先验 gating 切换 fallback: D={}, mape={:.4f}, mae={:.4f}, corr={:.4f}",
                D.date(),
                float(gating_info.get("recent_prior_mape", np.nan)),
                float(gating_info.get("recent_prior_mae", np.nan)),
                float(gating_info.get("recent_prior_corr", np.nan)),
            )
            price_point_pred, price_q_df = self._predict_price_for_mode(
                train_with_lag=train_with_lag,
                pred_with_lag=pred_with_lag,
                history_df=history_df,
                target_mode=self.gating_fallback_price_target_mode,
                feature_mode=self.gating_fallback_price_feature_mode,
                horizon_days=h,
            )
        else:
            if self.gating_enabled:
                logger.info(
                    "先验 gating 使用 prior: D={}, mape={:.4f}, mae={:.4f}, corr={:.4f}",
                    D.date(),
                    float(gating_info.get("recent_prior_mape", np.nan)),
                    float(gating_info.get("recent_prior_mae", np.nan)),
                    float(gating_info.get("recent_prior_corr", np.nan)),
                )
            price_point_pred, price_q_df = self._predict_price_for_mode(
                train_with_lag=train_with_lag,
                pred_with_lag=pred_with_lag,
                history_df=history_df,
                target_mode=self.price_target_mode,
                feature_mode=self.price_feature_mode,
                horizon_days=h,
            )

        price_block = pd.DataFrame({
            "date": pred_df["date"].values,
            "period": pred_df["period"].values,
            "timestamp": pred_df["timestamp"].values,
        })
        price_block["实时电价_point"] = price_point_pred.values
        for k, v in gating_info.items():
            price_block[k] = v
            
        # 将新特征也加入输出 block，方便调试观察
        for feat in ["is_sink_price", "is_sink_space", "sink_confidence", 
                      "is_spike_price", "is_spike_space", "spike_confidence",
                      "prior_trust_score", "slope_match_idx",
                      "prior_volatility_4h", "prior_diff_1h", "prior_smooth_1h"]:
            if feat in pred_with_lag.columns:
                price_block[feat] = pred_with_lag[feat].values

        # 合并前处理索引并丢弃可能重复的列，防止 pandas 报错
        price_block = price_block.reset_index(drop=True)
        price_q_df = price_q_df.reset_index(drop=True)
        
        # 移除 price_q_df 中可能与 price_block 重复的列（如 timestamp, date, period）
        cols_to_drop = [c for c in price_q_df.columns if c in price_block.columns]
        if cols_to_drop:
            price_q_df = price_q_df.drop(columns=cols_to_drop)
            
        price_block = pd.concat([price_block, price_q_df], axis=1)
        return physical_q_df, price_block

    def run_pipeline(
        self,
        start_date: str,
        end_date: str,
        horizon_days: int | None = None,
        physical_override_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """对 [start_date, end_date] 区间内每天滚动调用 predict_one_day。"""
        if horizon_days is None:
            horizon_days = int(self.config.get("business_params", {}).get("horizon_days_default", 1))
        all_phys, all_price = [], []
        dates = parse_date_range(start_date, end_date)
        for i, D in enumerate(dates, 1):
            try:
                phys, price = self.predict_one_day(
                    D, horizon_days=horizon_days, physical_override_df=physical_override_df
                )
                all_phys.append(phys)
                all_price.append(price)
                if i % 10 == 0 or i == len(dates):
                    logger.info(
                        f"已完成 {i}/{len(dates)} 天 (anchor D={D.date()}, horizon={int(horizon_days)})"
                    )
            except Exception as e:
                logger.error(f"日期 {D.date()} 预测异常: {e}")
                continue

        physical_q_df = pd.concat(all_phys, ignore_index=True) if all_phys else pd.DataFrame()
        price_q_df = pd.concat(all_price, ignore_index=True) if all_price else pd.DataFrame()
        if (
            not price_q_df.empty
            and self.gating_enabled
            and "gating_mode" in price_q_df.columns
        ):
            gm = (
                price_q_df[["date", "gating_mode"]]
                .drop_duplicates()
                .sort_values("date")
            )
            for mode, grp in gm.groupby("gating_mode"):
                days = sorted(
                    pd.to_datetime(grp["date"]).dt.strftime("%Y-%m-%d").unique().tolist()
                )
                logger.info(
                    "电价 Gating [{}]: {} 天 — {}",
                    mode,
                    len(days),
                    ", ".join(days),
                )
            p_days = gm.loc[gm["gating_mode"] == "prior", "date"]
            f_days = gm.loc[gm["gating_mode"] == "fallback", "date"]
            logger.info(
                "先验模型(prior) 日期: {}",
                ", ".join(sorted(pd.to_datetime(p_days).dt.strftime("%Y-%m-%d")))
                if len(p_days)
                else "无",
            )
            logger.info(
                "物理回退(fallback) 日期: {}",
                ", ".join(sorted(pd.to_datetime(f_days).dt.strftime("%Y-%m-%d")))
                if len(f_days)
                else "无",
            )
        return physical_q_df, price_q_df


class DayAheadPriceTask:
    """D+n 日前电价区间预测封装。

    这条链路复刻老项目 `prepare_ai_dashboard_demo.py` 的日前电价逻辑：
    - 目标值使用 `日前电价_统一结算点`；
    - 先验使用 `日前电价_统一结算点_D+n`；
    - 内部沿用旧模型字段名 `实时电价`，以复用已训练好的 residual delta pkl；
    - 物理量使用原表 override，不重新预测物理量主导结果。
    """

    def __init__(
        self,
        load_df: pd.DataFrame,
        config: dict,
        weather_df: pd.DataFrame | None = None,
        use_residual: bool = False,
        confidence_shrink: bool | None = None,
    ):
        self.raw_load_df = _decode_if_needed(load_df)
        self.raw_weather_df = weather_df
        self.config = copy.deepcopy(config)
        self.use_residual = bool(use_residual)
        self.confidence_shrink = confidence_shrink

    def _build_config(self) -> dict:
        cfg = copy.deepcopy(self.config)
        cfg["model_backend"] = "lgbm"
        cfg.setdefault("business_params", {})["price_target_mode"] = "realtime_residual"
        cfg.setdefault("business_params", {})["price_feature_mode"] = "full"
        cfg.setdefault("typical_day_bias", {})["enabled"] = False
        cfg.setdefault("calibration", {})["enabled"] = False

        rd = cfg.setdefault("residual_delta_calibration", {})
        rd["enabled"] = self.use_residual
        rd["targets"] = ["实时电价"]
        rd["cache_dir"] = "result/residual_delta_gx_da_only_cache"
        rd["force_retrain"] = False
        rd["history_days"] = 90
        rd["train_start"] = "2025-08-01"
        rd["train_end"] = "2026-05-10"
        if self.confidence_shrink is not None:
            rd["confidence_shrink"] = bool(self.confidence_shrink)
        else:
            rd["confidence_shrink"] = bool(rd.get("confidence_shrink", False))
        if rd["confidence_shrink"]:
            rd["lower_scale"] = float(rd.get("lower_scale", 0.95))
            rd["upper_scale"] = float(rd.get("upper_scale", 0.95))
        else:
            rd["lower_scale"] = float(rd.get("lower_scale", 1.0))
            rd["upper_scale"] = float(rd.get("upper_scale", 1.0))
        return cfg

    def _build_load_df(self, horizon_days: int) -> pd.DataFrame:
        h = max(1, int(horizon_days))
        load_df = self.raw_load_df.copy()
        load_df = load_df.rename(columns={"日前电价_统一结算点": "实时电价"})
        da_prior_col = f"日前电价_统一结算点_D+{h}"
        rt_prior_col = f"实时电价_统一结算点_D+{h}"
        if da_prior_col in load_df.columns:
            load_df[rt_prior_col] = load_df[da_prior_col]
        else:
            logger.warning("未找到日前电价先验列: {}", da_prior_col)
        return load_df

    @staticmethod
    def _rename_price_columns(price_q_df: pd.DataFrame) -> pd.DataFrame:
        out = price_q_df.copy()
        rename_map = {
            c: c.replace("实时电价", "日前电价")
            for c in out.columns
            if isinstance(c, str) and "实时电价" in c
        }
        return out.rename(columns=rename_map)

    def run_pipeline(
        self,
        start_date: str,
        end_date: str,
        horizon_days: int | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if horizon_days is None:
            horizon_days = int(self.config.get("business_params", {}).get("horizon_days_default", 1))
        h = max(1, int(horizon_days))
        cfg = self._build_config()
        rd = cfg.setdefault("residual_delta_calibration", {})
        rd["horizon_days"] = h
        rd["cache_dir"] = f"result/residual_delta_gx_da_only_cache_d{h}"
        rd["fixed_cache_tag"] = f"single_model_d{h}"
        load_df = self._build_load_df(h)
        weather_df = _default_weather(load_df)

        task = DayAheadForecastTask(weather_df=weather_df, load_df=load_df, config=cfg)
        merged = task.processor.merged_df
        physical_override_df = merged[["date", "period", "timestamp", "系统负荷", "风电", "光伏"]].copy().dropna()
        physical_q_df, price_q_df = task.run_pipeline(
            start_date=start_date,
            end_date=end_date,
            horizon_days=max(1, int(horizon_days)),
            physical_override_df=physical_override_df,
        )
        return physical_q_df, self._rename_price_columns(price_q_df)


def main():
    parser = argparse.ArgumentParser(description="D+n 日前电价概率分位数预测")
    parser.add_argument("--start", type=str, default="2026-03-15")
    parser.add_argument("--end", type=str, default="2026-03-20")
    parser.add_argument("--load", type=str, default="data/guangxi.csv")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--out_dir", type=str, default="result/")
    parser.add_argument("--horizon_days", type=int, default=1)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    load_df = pd.read_csv(args.load, low_memory=False)
    weather_df = _default_weather(load_df)

    task = DayAheadPriceTask(load_df=load_df, config=config, use_residual=True)
    physical_q_df, price_q_df = task.run_pipeline(
        args.start, args.end, horizon_days=max(1, int(args.horizon_days))
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    physical_q_df.to_csv(out / "physical_q_df.csv", index=False, encoding="utf-8-sig")
    price_q_df.to_csv(out / "price_q_df.csv", index=False, encoding="utf-8-sig")
    logger.info(f"已落盘到 {out.resolve()}")


if __name__ == "__main__":
    main()
