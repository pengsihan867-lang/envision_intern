from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.calibration import enforce_monotonic_quantiles


@dataclass
class ResidualDeltaConfig:
    enabled: bool = False
    targets: tuple[str, ...] = ("系统负荷", "风电", "光伏", "实时电价")
    history_days: int = 500
    train_start: str = "2023-01-01"
    train_end: str = "2025-12-31"
    rolling_train_window_days: int = 45
    rolling_step_days: int = 1
    min_samples: int = 96 * 20
    cache_enabled: bool = True
    cache_dir: str = "result/residual_delta_cache"
    cache_policy: str = "fixed"
    fixed_cache_tag: str = "fixed"
    force_retrain: bool = False
    horizon_days: int = 1
    lower_scale: float = 1.0
    upper_scale: float = 1.0
    # False: 仅应用 XGB 上下界 delta，不做自信收敛收窄/原生宽度脱水/视觉平滑
    confidence_shrink: bool = False
    lower_cap: float | None = None
    upper_cap: float | None = None
    xgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 180,
            "max_depth": 4,
            "learning_rate": 0.04,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "objective": "reg:squarederror",
            "random_state": 42,
            "n_jobs": -1,
        }
    )


@dataclass
class ResidualDeltaArtifact:
    target_key: str
    q_cols: tuple[str, ...]
    q_mid_col: str
    feature_cols: tuple[str, ...]
    lower_model: Any
    upper_model: Any
    metadata: dict[str, Any]


def _load_xgb_regressor():
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "需要安装 xgboost 才能启用 residual_delta_calibration。"
        ) from exc
    return XGBRegressor


def _cfg_fingerprint(
    target_key: str,
    q_cols: tuple[str, ...],
    q_mid_col: str,
    cfg: ResidualDeltaConfig,
    cache_tag: str = "",
) -> str:
    payload = {
        "target_key": target_key,
        "q_cols": list(q_cols),
        "q_mid_col": q_mid_col,
        "cache_tag": str(cache_tag),
        "cache_policy": str(cfg.cache_policy),
        "fixed_cache_tag": str(cfg.fixed_cache_tag),
        "history_days": int(cfg.history_days),
        "train_start": str(cfg.train_start),
        "train_end": str(cfg.train_end),
        "rolling_train_window_days": int(cfg.rolling_train_window_days),
        "rolling_step_days": int(cfg.rolling_step_days),
        "horizon_days": int(cfg.horizon_days),
        "xgb_params": dict(cfg.xgb_params),
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.md5(blob).hexdigest()


def build_residual_artifact_path(
    target_key: str,
    q_cols: tuple[str, ...],
    q_mid_col: str,
    cfg: ResidualDeltaConfig,
    cache_tag: str = "",
) -> Path:
    safe_target = str(target_key).replace("/", "_")
    key = _cfg_fingerprint(target_key, q_cols, q_mid_col, cfg, cache_tag=cache_tag)
    return Path(cfg.cache_dir) / f"residual_delta_{safe_target}_{key}.pkl"


def save_residual_artifact(path: Path, artifact: ResidualDeltaArtifact) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(artifact, f)


def load_residual_artifact(path: Path) -> ResidualDeltaArtifact:
    with Path(path).open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, ResidualDeltaArtifact):
        raise ValueError("residual delta artifact 类型无效")
    return obj


def _normalize_feature_cols(cols: Any) -> tuple[str, ...]:
    """兼容旧 artifact / pandas Index，确保永远返回扁平字符串列名 tuple。"""
    if isinstance(cols, pd.Index):
        cols = cols.tolist()
    if isinstance(cols, str):
        return (cols,)
    if isinstance(cols, tuple) and len(cols) == 1 and isinstance(cols[0], (list, tuple, pd.Index)):
        cols = cols[0]
    return tuple(str(c) for c in list(cols))


def build_delta_feature_frame(
    meta_df: pd.DataFrame,
    q_df: pd.DataFrame,
    q_cols: tuple[str, ...],
    q_mid_col: str,
    exclude_cols: set[str] | None = None,
) -> pd.DataFrame:
    """构造残差模型特征，只使用预测时可知字段。"""
    exclude = set(exclude_cols or set())
    out = pd.DataFrame(index=range(len(q_df)))
    numeric_meta = meta_df.reset_index(drop=True).copy()
    for col in numeric_meta.columns:
        if col in exclude or col in {"timestamp", "date", "month"}:
            continue
        s = pd.to_numeric(numeric_meta[col], errors="coerce")
        if s.notna().any():
            out[col] = s.fillna(0.0)

    q = q_df.reset_index(drop=True)
    for col in q_cols:
        if col in q.columns:
            out[col] = pd.to_numeric(q[col], errors="coerce").fillna(0.0)
    if q_mid_col in q.columns:
        out["_q_mid"] = pd.to_numeric(q[q_mid_col], errors="coerce").fillna(0.0)
    if len(q_cols) >= 2 and q_cols[0] in q.columns and q_cols[-1] in q.columns:
        lo = pd.to_numeric(q[q_cols[0]], errors="coerce").fillna(0.0)
        hi = pd.to_numeric(q[q_cols[-1]], errors="coerce").fillna(0.0)
        out["_interval_width"] = hi - lo
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def fit_residual_delta_artifact(
    target_key: str,
    q_cols: tuple[str, ...],
    q_mid_col: str,
    feature_df: pd.DataFrame,
    lower_delta: pd.Series,
    upper_delta: pd.Series,
    cfg: ResidualDeltaConfig,
    metadata: dict[str, Any] | None = None,
) -> ResidualDeltaArtifact | None:
    keep = (
        lower_delta.notna()
        & upper_delta.notna()
        & np.isfinite(lower_delta)
        & np.isfinite(upper_delta)
    )
    X = feature_df.loc[keep.values].copy()
    y_lower = pd.to_numeric(lower_delta.loc[keep.values], errors="coerce").fillna(0.0)
    y_upper = pd.to_numeric(upper_delta.loc[keep.values], errors="coerce").fillna(0.0)
    if len(X) < int(cfg.min_samples):
        logger.warning(
            "残差 delta 样本不足: target={}, samples={}, min_samples={}",
            target_key,
            len(X),
            int(cfg.min_samples),
        )
        return None

    XGBRegressor = _load_xgb_regressor()
    feature_cols = _normalize_feature_cols(X.columns)
    if not feature_cols:
        logger.warning("残差 delta 无可用特征列: target={}", target_key)
        return None
    X_train = (
        X.reindex(columns=list(feature_cols), fill_value=0.0)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    params = dict(cfg.xgb_params)
    lower_model = XGBRegressor(**params)
    upper_model = XGBRegressor(**params)
    lower_model.fit(X_train, y_lower)
    upper_model.fit(X_train, y_upper)
    meta = dict(metadata or {})
    meta.update(
        {
            "samples": int(len(X)),
            "lower_mean": float(y_lower.mean()),
            "upper_mean": float(y_upper.mean()),
            "feature_count": int(len(feature_cols)),
        }
    )
    return ResidualDeltaArtifact(
        target_key=target_key,
        q_cols=q_cols,
        q_mid_col=q_mid_col,
        feature_cols=feature_cols,
        lower_model=lower_model,
        upper_model=upper_model,
        metadata=meta,
    )


def apply_residual_delta_artifact(
    artifact: ResidualDeltaArtifact,
    pred_meta_df: pd.DataFrame,
    pred_q_df: pd.DataFrame,
    cfg: ResidualDeltaConfig,
) -> pd.DataFrame:
    if pred_q_df.empty or len(artifact.q_cols) < 2:
        return pred_q_df
    q_low, q_high = artifact.q_cols[0], artifact.q_cols[-1]
    if q_low not in pred_q_df.columns or q_high not in pred_q_df.columns:
        logger.warning(
            "[XGB Residual] 列名不匹配，跳过校准。模型需求: {}, 实际存在: {}",
            [q_low, q_high],
            list(pred_q_df.columns),
        )
        return pred_q_df

    X_all = build_delta_feature_frame(
        meta_df=pred_meta_df,
        q_df=pred_q_df,
        q_cols=artifact.q_cols,
        q_mid_col=artifact.q_mid_col,
    )
    feature_cols = _normalize_feature_cols(artifact.feature_cols)
    if not feature_cols:
        logger.warning("残差 delta artifact 无特征列: target={}", artifact.target_key)
        return pred_q_df
    X = (
        X_all.reindex(columns=list(feature_cols), fill_value=0.0)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    lower_delta = np.asarray(artifact.lower_model.predict(X), dtype=float)
    upper_delta = np.asarray(artifact.upper_model.predict(X), dtype=float)

    out = pred_q_df.copy()
    q_low_val = pd.to_numeric(out[q_low], errors="coerce").fillna(0.0).values
    q_high_val = pd.to_numeric(out[q_high], errors="coerce").fillna(0.0).values

    if cfg.confidence_shrink:
        # 动态自信缩减：收窄原生宽度 + 视觉平滑 + 缩放 XGB delta
        multiplier = np.ones(len(X))
        native_width_multiplier = np.ones(len(X))
        conf_log = []
        if "sink_confidence" in pred_meta_df.columns:
            sink_conf = pd.to_numeric(pred_meta_df["sink_confidence"], errors="coerce").fillna(0.0).values
            multiplier = np.where(sink_conf > 0.8, multiplier * 0.6, multiplier)
            native_width_multiplier = np.where(sink_conf > 0.8, native_width_multiplier * 0.7, native_width_multiplier)
            if np.any(sink_conf > 0.8):
                conf_log.append(f"sink({np.sum(sink_conf > 0.8)})")

        if "spike_confidence" in pred_meta_df.columns:
            spike_conf = pd.to_numeric(pred_meta_df["spike_confidence"], errors="coerce").fillna(0.0).values
            multiplier = np.where(spike_conf > 0.8, multiplier * 0.7, multiplier)
            native_width_multiplier = np.where(spike_conf > 0.8, native_width_multiplier * 0.8, native_width_multiplier)
            if np.any(spike_conf > 0.8):
                conf_log.append(f"spike({np.sum(spike_conf > 0.8)})")

        if "prior_trust_score" in pred_meta_df.columns:
            trust_score = pd.to_numeric(pred_meta_df["prior_trust_score"], errors="coerce").fillna(0.5).values
            trust_mult = np.where(trust_score > 0.5, 1.0 - (trust_score - 0.5) * 0.5, 1.0)
            multiplier = multiplier * trust_mult
            native_width_multiplier = native_width_multiplier * trust_mult
            if np.any(trust_score > 0.5):
                conf_log.append(f"trust({np.mean(trust_score):.2f})")

        multiplier = np.clip(multiplier, 0.3, 1.0)
        native_width_multiplier = np.clip(native_width_multiplier, 0.5, 1.0)

        smooth_offset_low = np.zeros(len(X))
        smooth_offset_high = np.zeros(len(X))
        if "prior_smooth_1h" in pred_meta_df.columns and "realtime_price_prior" in pred_meta_df.columns:
            raw_prior_series = pd.to_numeric(pred_meta_df["realtime_price_prior"], errors="coerce").fillna(0.0)
            smooth_prior_series = pd.to_numeric(pred_meta_df["prior_smooth_1h"], errors="coerce").fillna(raw_prior_series)
            jitter = raw_prior_series.values - smooth_prior_series.values
            smooth_strength = (1.0 - multiplier).clip(0, 0.8)
            smooth_offset_low = jitter * smooth_strength
            smooth_offset_high = jitter * smooth_strength
            if np.any(smooth_strength > 0):
                conf_log.append(f"smooth({np.mean(smooth_strength):.2f})")

        mid = (q_low_val + q_high_val) / 2.0
        half_width = (q_high_val - q_low_val) / 2.0 * native_width_multiplier
        q_low_val = mid - half_width - smooth_offset_low
        q_high_val = mid + half_width - smooth_offset_high

        lower_delta = np.clip(lower_delta, 0.0, None) * float(cfg.lower_scale) * multiplier
        upper_delta = np.clip(upper_delta, 0.0, None) * float(cfg.upper_scale) * multiplier
        mode_label = "动态缩减版"
        conf_str = f" [feats: {', '.join(conf_log)}]" if conf_log else " [no conf feats]"
        avg_multiplier = float(np.mean(multiplier))
    else:
        lower_delta = np.clip(lower_delta, 0.0, None) * float(cfg.lower_scale)
        upper_delta = np.clip(upper_delta, 0.0, None) * float(cfg.upper_scale)
        mode_label = "纯 delta 版"
        conf_str = ""
        avg_multiplier = 1.0

    if cfg.lower_cap is not None:
        lower_delta = np.minimum(lower_delta, float(cfg.lower_cap))
    if cfg.upper_cap is not None:
        upper_delta = np.minimum(upper_delta, float(cfg.upper_cap))

    out[q_low] = pd.Series(q_low_val - lower_delta, index=out.index).astype(float)
    out[q_high] = pd.Series(q_high_val + upper_delta, index=out.index).astype(float)

    logger.info(
        "残差 delta 校准完成（{}）: target={}, samples={}, lower_mean={:.4f}, upper_mean={:.4f}, avg_multiplier={:.4f}{}",
        mode_label,
        artifact.target_key,
        len(out),
        float(np.mean(lower_delta)),
        float(np.mean(upper_delta)),
        avg_multiplier,
        conf_str,
    )
    return enforce_monotonic_quantiles(out, artifact.q_cols)
