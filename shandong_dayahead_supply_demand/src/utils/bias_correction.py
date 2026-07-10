from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

@dataclass
class TypicalDayBiasConfig:
    enabled: bool = False
    n_clusters: int = 6
    min_days: int = 12
    min_cluster_days: int = 3
    shrinkage: float = 0.7
    random_state: int = 42
    use_elbow: bool = False
    k_range: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    cluster_history_days: int = 500
    cluster_train_start: str = "2023-01-01"
    cluster_train_end: str = "2025-12-31"
    cache_enabled: bool = True
    cache_dir: str = "result/cluster_cache"
    force_retrain: bool = False


class KMeansClusterer:
    """日曲线 K-means：支持肘部法则（离散二阶差分）选 k。"""

    def __init__(
        self,
        n_clusters: int,
        k_range: Iterable[int] = range(2, 16),
        random_state: int = 42,
    ):
        self.n_clusters = int(n_clusters)
        self.k_range = [int(k) for k in k_range]
        self.random_state = int(random_state)
        self.model: KMeans | None = None
        self._labels: np.ndarray | None = None
        self.elbow_result: dict | None = None

    @property
    def labels_(self):
        return self._labels

    @property
    def cluster_centers_(self):
        self._check_fitted()
        return self.model.cluster_centers_

    @property
    def inertia_(self):
        self._check_fitted()
        return float(self.model.inertia_)

    def run_elbow(self, X):
        if len(self.k_range) < 3:
            raise ValueError("k_range 至少需要 3 个候选值，才能计算二阶差分。")
        inertia_values: list[float] = []
        for k in self.k_range:
            km = KMeans(n_clusters=int(k), n_init=10, random_state=self.random_state)
            km.fit(X)
            inertia_values.append(float(km.inertia_))
        arr = np.asarray(inertia_values, dtype=np.float64)
        second_diff = arr[:-2] - 2 * arr[1:-1] + arr[2:]
        best_idx = int(np.argmax(second_diff)) + 1
        best_k = int(self.k_range[best_idx])
        self.elbow_result = {
            "k_values": list(self.k_range),
            "inertia_values": inertia_values,
            "second_diff_values": second_diff.tolist(),
            "best_k": best_k,
        }
        logger.info("肘部法则完成: best_k={}, k_range={}", best_k, self.k_range)
        return self.elbow_result

    def fit(self, X, use_elbow: bool = True):
        k = int(self.n_clusters)
        if use_elbow:
            k = int(self.run_elbow(X)["best_k"])
        self.model = KMeans(n_clusters=int(k), n_init=10, random_state=self.random_state)
        self._labels = self.model.fit_predict(X)
        logger.info("K-means 训练完成: k={}, n_samples={}", int(k), len(X))
        return self

    def fit_daily_curves(self, X, use_elbow: bool = True):
        self.fit(np.asarray(X), use_elbow=use_elbow)
        return {
            "k": int(self.model.n_clusters),
            "centers": np.asarray(self.model.cluster_centers_),
            "labels": np.asarray(self._labels),
            "elbow": self.elbow_result if use_elbow else None,
        }

    def predict(self, X):
        self._check_fitted()
        return self.model.predict(np.asarray(X))

    def fit_predict(self, X, use_elbow: bool = True):
        return self.fit(X, use_elbow=use_elbow).labels_

    def _check_fitted(self):
        if self.model is None:
            raise RuntimeError("KMeansClusterer 尚未 fit，不能使用该属性/方法。")


@dataclass
class ClusterArtifact:
    target_key: str
    q_mid_col: str
    periods_per_day: int
    feature_cols: tuple[str, ...]
    scaler: StandardScaler
    clusterer: KMeansClusterer
    cluster_profiles: dict[int, np.ndarray]
    global_profile: np.ndarray
    fit_info: dict[str, Any]
    train_dates: tuple[str, ...]
    metadata: dict[str, Any]


def _coerce_numeric(s: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(default)


def _daily_matrix(
    meta_df: pd.DataFrame,
    q_df: pd.DataFrame,
    q_mid_col: str,
    feature_cols: Iterable[str],
    periods_per_day: int = 96,
) -> tuple[pd.DataFrame, list[str]]:
    """把逐点特征折叠成日曲线矩阵，一天一行。"""
    base = meta_df[["date", "period"]].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize()
    base["period"] = _coerce_numeric(base["period"]).astype(int)

    for col in feature_cols:
        if col in meta_df.columns:
            base[col] = _coerce_numeric(meta_df[col])
        else:
            base[col] = 0.0

    base["_q_mid"] = _coerce_numeric(q_df[q_mid_col]) if q_mid_col in q_df.columns else 0.0
    cols = list(feature_cols) + ["_q_mid"]
    rows: list[dict[str, float]] = []
    dates: list[str] = []
    for date, sub in base.groupby("date", sort=True):
        sub = sub.sort_values("period")
        if int(sub["period"].nunique()) < max(24, periods_per_day // 2):
            continue
        row: dict[str, float] = {}
        for col in cols:
            vals = sub.set_index("period")[col].reindex(range(periods_per_day)).interpolate().ffill().bfill()
            for p, v in enumerate(vals.to_numpy(dtype=float)):
                row[f"{col}_{p:02d}"] = float(v)
        rows.append(row)
        dates.append(pd.Timestamp(date).strftime("%Y-%m-%d"))
    if not rows:
        return pd.DataFrame(), []
    return pd.DataFrame(rows, index=dates), dates


def _bias_profiles(
    meta_df: pd.DataFrame,
    q_df: pd.DataFrame,
    y_true: pd.Series,
    q_mid_col: str,
    periods_per_day: int = 96,
) -> pd.DataFrame:
    base = meta_df[["date", "period"]].copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize()
    base["period"] = _coerce_numeric(base["period"]).astype(int)
    base["bias"] = _coerce_numeric(y_true).reset_index(drop=True) - _coerce_numeric(q_df[q_mid_col]).reset_index(drop=True)
    rows: list[pd.Series] = []
    dates: list[str] = []
    for date, sub in base.groupby("date", sort=True):
        sub = sub.sort_values("period")
        if int(sub["period"].nunique()) < max(24, periods_per_day // 2):
            continue
        prof = sub.set_index("period")["bias"].reindex(range(periods_per_day)).interpolate().ffill().bfill()
        rows.append(prof.astype(float))
        dates.append(pd.Timestamp(date).strftime("%Y-%m-%d"))
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows, index=dates)
    out.columns = [int(c) for c in out.columns]
    return out


def _feature_cols_for_target(target_key: str, feature_cols: dict[str, str]) -> list[str]:
    temp = feature_cols.get("temperature", "ENS_AVG.TMP")
    ws = feature_cols.get("wind_speed", "ENS_AVG.WS")
    poai = feature_cols.get("solar_irradiance", "ENS_AVG.poai")
    if target_key == "系统负荷":
        return [temp, poai, "hour", "dayofweek", "is_weekend", "month_num", "lag_1d", "lag_7d"]
    if target_key == "风电":
        return [ws, temp, "hour", "dayofweek", "is_weekend", "month_num", "lag_1d", "lag_7d"]
    if target_key == "光伏":
        return [poai, temp, "hour", "month_num", "lag_1d", "lag_7d"]
    return [
        "系统负荷_pred", "风电_pred", "光伏_pred", "新能源_pred", "竞价空间_pred",
        "hour", "dayofweek", "is_weekend", "month_num", "lag_1d", "lag_7d", "shift_192",
    ]


def _cfg_fingerprint(
    target_key: str,
    q_mid_col: str,
    cfg: TypicalDayBiasConfig,
    q_cols: tuple[str, ...],
    periods_per_day: int,
) -> str:
    payload = {
        "target_key": target_key,
        "q_mid_col": q_mid_col,
        "q_cols": list(q_cols),
        "periods_per_day": int(periods_per_day),
        "n_clusters": int(cfg.n_clusters),
        "min_days": int(cfg.min_days),
        "min_cluster_days": int(cfg.min_cluster_days),
        "shrinkage": float(cfg.shrinkage),
        "random_state": int(cfg.random_state),
        "use_elbow": bool(cfg.use_elbow),
        "k_range": [int(x) for x in cfg.k_range],
        "cluster_history_days": int(cfg.cluster_history_days),
        "cluster_train_start": str(cfg.cluster_train_start),
        "cluster_train_end": str(cfg.cluster_train_end),
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.md5(blob).hexdigest()


def build_cluster_artifact_path(
    target_key: str,
    q_mid_col: str,
    cfg: TypicalDayBiasConfig,
    q_cols: tuple[str, ...],
    periods_per_day: int,
) -> Path:
    key = _cfg_fingerprint(target_key, q_mid_col, cfg, q_cols, periods_per_day)
    safe_target = str(target_key).replace("/", "_")
    return Path(cfg.cache_dir) / f"cluster_{safe_target}_{key}.pkl"


def save_cluster_artifact(path: Path, artifact: ClusterArtifact) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(artifact, f)


def load_cluster_artifact(path: Path) -> ClusterArtifact:
    with Path(path).open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, ClusterArtifact):
        raise ValueError("cluster artifact 类型无效")
    return obj


def _build_cluster_artifact(
    target_key: str,
    q_cols: tuple[str, ...],
    q_mid_col: str,
    calib_meta_df: pd.DataFrame,
    calib_q_df: pd.DataFrame,
    calib_y_true: pd.Series,
    feature_cols: dict[str, str],
    cfg: TypicalDayBiasConfig,
    periods_per_day: int,
) -> ClusterArtifact | None:
    feat_cols = _feature_cols_for_target(target_key, feature_cols)
    X_calib, dates = _daily_matrix(calib_meta_df, calib_q_df, q_mid_col, feat_cols, periods_per_day)
    bias = _bias_profiles(calib_meta_df, calib_q_df, calib_y_true, q_mid_col, periods_per_day)
    common_dates = [d for d in dates if d in bias.index]
    if len(common_dates) < int(cfg.min_days):
        return None

    X_calib = X_calib.loc[common_dates]
    bias = bias.loc[common_dates]
    k_cap = max(1, len(common_dates) // max(1, int(cfg.min_cluster_days)))
    k = max(1, min(int(cfg.n_clusters), k_cap))
    if k < 2:
        return None

    scaler = StandardScaler()
    X_fit = scaler.fit_transform(X_calib.to_numpy(dtype=float))
    use_elbow = bool(cfg.use_elbow)
    k_range = [int(x) for x in cfg.k_range if int(x) >= 2 and int(x) <= len(common_dates)]
    if len(k_range) < 3:
        use_elbow = False
    clusterer = KMeansClusterer(
        n_clusters=k,
        k_range=k_range if k_range else range(2, 16),
        random_state=int(cfg.random_state),
    )
    fit_info = clusterer.fit_daily_curves(X_fit, use_elbow=use_elbow)
    labels = fit_info["labels"]
    global_profile = bias.median(axis=0).to_numpy(dtype=float)
    cluster_profiles: dict[int, np.ndarray] = {}
    for label in sorted(set(labels)):
        idx = np.where(labels == label)[0]
        if len(idx) < int(cfg.min_cluster_days):
            cluster_profiles[int(label)] = global_profile
        else:
            cluster_profiles[int(label)] = bias.iloc[idx].median(axis=0).to_numpy(dtype=float)

    return ClusterArtifact(
        target_key=target_key,
        q_mid_col=q_mid_col,
        periods_per_day=int(periods_per_day),
        feature_cols=tuple(feat_cols),
        scaler=scaler,
        clusterer=clusterer,
        cluster_profiles=cluster_profiles,
        global_profile=global_profile,
        fit_info=fit_info,
        train_dates=tuple(common_dates),
        metadata={
            "cluster_days": len(common_dates),
            "k": int(fit_info["k"]),
            "best_k": fit_info.get("elbow", {}).get("best_k") if isinstance(fit_info.get("elbow"), dict) else None,
        },
    )


def apply_bias_with_artifact(
    artifact: ClusterArtifact,
    pred_meta_df: pd.DataFrame,
    pred_q_df: pd.DataFrame,
    q_cols: tuple[str, ...],
    shrinkage: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    X_pred, pred_dates = _daily_matrix(
        pred_meta_df,
        pred_q_df,
        artifact.q_mid_col,
        artifact.feature_cols,
        int(artifact.periods_per_day),
    )
    if X_pred.empty:
        return pred_q_df, {"pred_dates": 0, "mean_shift": 0.0}
    pred_labels = artifact.clusterer.predict(
        artifact.scaler.transform(X_pred.to_numpy(dtype=float))
    )
    profile_map = {
        d: artifact.cluster_profiles.get(int(label), artifact.global_profile)
        for d, label in zip(pred_dates, pred_labels)
    }
    out = pred_q_df.copy()
    meta = pred_meta_df[["date", "period"]].copy()
    meta["date"] = pd.to_datetime(meta["date"]).dt.normalize().dt.strftime("%Y-%m-%d")
    meta["period"] = _coerce_numeric(meta["period"]).astype(int)
    shift = np.zeros(len(out), dtype=float)
    for i, (d, p) in enumerate(zip(meta["date"], meta["period"])):
        prof = profile_map.get(str(d), artifact.global_profile)
        shift[i] = float(prof[int(max(0, min(int(artifact.periods_per_day) - 1, p)))])
    shift *= float(shrinkage)
    for c in q_cols:
        if c in out.columns:
            out[c] = _coerce_numeric(out[c]) + shift
    return out, {"pred_dates": len(pred_dates), "mean_shift": float(np.mean(shift)) if len(shift) else 0.0}


def apply_typical_day_bias_shift(
    target_key: str,
    q_cols: tuple[str, ...],
    q_mid_col: str,
    calib_meta_df: pd.DataFrame,
    calib_q_df: pd.DataFrame,
    calib_y_true: pd.Series,
    pred_meta_df: pd.DataFrame,
    pred_q_df: pd.DataFrame,
    feature_cols: dict[str, str],
    cfg: TypicalDayBiasConfig,
    periods_per_day: int = 96,
) -> pd.DataFrame:
    """基于 KMeans 典型日残差，对预测分位整体平移（支持缓存复用）。"""
    if not cfg.enabled or len(q_cols) < 2:
        return pred_q_df
    if q_mid_col not in pred_q_df.columns:
        return pred_q_df

    if pred_q_df.empty:
        return pred_q_df

    artifact_path = build_cluster_artifact_path(
        target_key=target_key,
        q_mid_col=q_mid_col,
        cfg=cfg,
        q_cols=q_cols,
        periods_per_day=periods_per_day,
    )
    artifact: ClusterArtifact | None = None
    cache_hit = False
    if bool(cfg.cache_enabled) and (not bool(cfg.force_retrain)) and artifact_path.exists():
        try:
            artifact = load_cluster_artifact(artifact_path)
            cache_hit = True
        except Exception:
            artifact = None
            cache_hit = False
    if artifact is None:
        if q_mid_col not in calib_q_df.columns:
            return pred_q_df
        artifact = _build_cluster_artifact(
            target_key=target_key,
            q_cols=q_cols,
            q_mid_col=q_mid_col,
            calib_meta_df=calib_meta_df,
            calib_q_df=calib_q_df,
            calib_y_true=calib_y_true,
            feature_cols=feature_cols,
            cfg=cfg,
            periods_per_day=periods_per_day,
        )
        if artifact is None:
            return pred_q_df
        if bool(cfg.cache_enabled):
            save_cluster_artifact(artifact_path, artifact)

    out, apply_stat = apply_bias_with_artifact(
        artifact=artifact,
        pred_meta_df=pred_meta_df,
        pred_q_df=pred_q_df,
        q_cols=q_cols,
        shrinkage=float(cfg.shrinkage),
    )
    if apply_stat.get("pred_dates", 0) <= 0:
        return pred_q_df

    fit_info = artifact.fit_info if isinstance(artifact.fit_info, dict) else {}
    logger.info(
        "典型日偏移完成: target={}, cache={}, cluster_days={}, k={}, elbow={}, mean_shift={:.4f}",
        target_key,
        "hit" if cache_hit else "miss",
        int(artifact.metadata.get("cluster_days", len(artifact.train_dates))),
        int(artifact.metadata.get("k", fit_info.get("k", 0))),
        fit_info.get("elbow", {}).get("best_k") if isinstance(fit_info.get("elbow"), dict) else None,
        float(apply_stat.get("mean_shift", 0.0)),
    )
    return out
