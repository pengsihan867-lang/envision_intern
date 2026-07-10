from __future__ import annotations
from typing import Iterable
import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42

class QuantileLGBMForecaster:
    """多分位 LightGBM 基类。

    Args:
        alphas:      分位数水平，严格升序，例如 [0.05, …, 0.95]
        lgb_params:  LightGBM 超参 dict，需包含 n_estimators / learning_rate 等
        target_col:  训练标签列名（'系统负荷' / '风电' / '光伏' / '实时电价'）
    """

    _BASE_PARAMS_DEFAULTS = {
        "objective": "quantile",
        "metric": "quantile",
        "verbosity": -1,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "drop_seed": SEED,
        "data_random_seed": SEED,
    }

    def __init__(self, alphas: Iterable[float], lgb_params: dict, target_col: str):
        self.alphas: list[float] = sorted(float(a) for a in alphas)
        if len(self.alphas) < 2:
            raise ValueError(f"alphas 至少 2 个分位点，当前: {self.alphas}")
        self.lgb_params = dict(lgb_params)
        self.target_col = target_col
        self.models: dict[float, lgb.Booster] = {}
        self.FEATURES: list[str] = []

    # 子类钩子
    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    # 通用工具
    def _ensure_float(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out.fillna(0.0)

    def _validate_features(self, X_all: pd.DataFrame) -> None:
        missing = [c for c in self.FEATURES if c not in X_all.columns]
        if missing:
            raise AssertionError(
                f"[{self.target_col}] _add_features 产出缺失特征列: {missing}"
            )

    def _build_params(self, alpha: float) -> dict:
        params = {**self._BASE_PARAMS_DEFAULTS, **self.lgb_params, "alpha": float(alpha)}
        # n_estimators 由 num_boost_round 接管，从 dict 中弹出
        params.pop("n_estimators", None)
        return params

    @staticmethod
    def _monotonic_project_with_anchor(arr: np.ndarray, anchor_idx: int) -> np.ndarray:
        """逐行投影到单调非递减序列，并尽量保留 anchor 位置值。"""
        out = np.asarray(arr, dtype=float).copy()
        if out.ndim != 2 or out.shape[1] < 2:
            return out
        a = int(max(0, min(anchor_idx, out.shape[1] - 1)))
        for i in range(out.shape[0]):
            row = out[i, :]
            if not np.isfinite(row[a]):
                finite = row[np.isfinite(row)]
                row[a] = float(np.median(finite)) if finite.size else 0.0
            # 左侧约束：x_j <= x_{j+1}，并锚定到 anchor
            for j in range(a - 1, -1, -1):
                if not np.isfinite(row[j]):
                    row[j] = row[j + 1]
                row[j] = min(row[j], row[j + 1])
            # 右侧约束：x_j >= x_{j-1}
            for j in range(a + 1, row.shape[0]):
                if not np.isfinite(row[j]):
                    row[j] = row[j - 1]
                row[j] = max(row[j], row[j - 1])
            out[i, :] = row
        return out

    def train(self, train_df: pd.DataFrame) -> None:
        """fit 每个 alpha 一台 LightGBM quantile 模型。"""
        if train_df.empty:
            raise ValueError(f"[{self.target_col}] 训练集为空")
        if self.target_col not in train_df.columns:
            raise ValueError(f"[{self.target_col}] 训练集缺少标签列")

        X_all = self._add_features(train_df)
        self._validate_features(X_all)
        X = self._ensure_float(X_all[self.FEATURES])
        y = pd.to_numeric(train_df[self.target_col], errors="coerce")

        keep = y.notna() & np.isfinite(y)
        X = X[keep.values]
        y = y[keep.values]
        if len(y) < 50:
            raise ValueError(
                f"[{self.target_col}] 有效训练样本过少: {len(y)} 行（需 ≥ 50）"
            )

        n_rounds = int(self.lgb_params.get("n_estimators", 200))
        dataset = lgb.Dataset(X, label=y)
        self.models = {}
        for a in self.alphas:
            self.models[a] = lgb.train(
                self._build_params(a),
                dataset,
                num_boost_round=n_rounds,
            )

    def predict(self, pred_df: pd.DataFrame) -> pd.DataFrame:
        """预测全部分位数列，并按行单调非递减排序。

        Returns:
            DataFrame，列为 ['{target_col}_q{int(alpha*100):02d}']，与 alphas 顺序一致。
        """
        if not self.models:
            raise RuntimeError(f"[{self.target_col}] 模型未训练")
        if pred_df.empty:
            return pd.DataFrame()

        X_all = self._add_features(pred_df)
        self._validate_features(X_all)
        X = self._ensure_float(X_all[self.FEATURES])

        cols = []
        names = []
        for a in self.alphas:
            cols.append(self.models[a].predict(X))
            names.append(f"{self.target_col}_q{int(round(a * 100)):02d}")

        # 单调修正：锚定最接近 0.5 的分位，避免整行排序扭曲中位。
        arr = np.column_stack(cols)
        anchor_idx = int(np.argmin(np.abs(np.asarray(self.alphas) - 0.5)))
        arr = self._monotonic_project_with_anchor(arr, anchor_idx=anchor_idx)
        return pd.DataFrame(arr, columns=names)

    def alpha_to_colname(self, alpha: float) -> str:
        return f"{self.target_col}_q{int(round(alpha * 100)):02d}"
