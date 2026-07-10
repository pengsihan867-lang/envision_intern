from __future__ import annotations
from collections.abc import Mapping
import numpy as np
import pandas as pd

def enforce_monotonic_quantiles(df: pd.DataFrame, q_cols: tuple[str, ...]) -> pd.DataFrame:
    """保证逐行分位序列按列顺序非递减（锚定中间分位，避免整行排序漂移）。"""
    out = df.copy()
    cols = tuple(q_cols)
    if len(cols) < 2:
        return out
    arr = np.column_stack([pd.to_numeric(out[c], errors="coerce").to_numpy() for c in cols]).astype(float)
    anchor_idx = len(cols) // 2
    for i in range(arr.shape[0]):
        row = arr[i, :]
        if not np.isfinite(row[anchor_idx]):
            finite = row[np.isfinite(row)]
            row[anchor_idx] = float(np.median(finite)) if finite.size else 0.0
        for j in range(anchor_idx - 1, -1, -1):
            if not np.isfinite(row[j]):
                row[j] = row[j + 1]
            row[j] = min(row[j], row[j + 1])
        for j in range(anchor_idx + 1, row.shape[0]):
            if not np.isfinite(row[j]):
                row[j] = row[j - 1]
            row[j] = max(row[j], row[j - 1])
        arr[i, :] = row
    for j, c in enumerate(cols):
        out[c] = arr[:, j]
    return out


def apply_non_negative_floor(df: pd.DataFrame, cols: list[str], floor: float = 0.0) -> pd.DataFrame:
    """对指定列应用下界（默认 0）。"""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(floor).clip(lower=floor)
    return out


def apply_solar_zero_constraint(
    pred_meta_df: pd.DataFrame,
    q_df: pd.DataFrame,
    q_cols: tuple[str, ...],
    poai_col: str = "ENS_AVG.poai",
    period_col: str = "period",
    daylight_period_range: tuple[int, int] = (24, 72),
    poai_threshold: float = 5.0,
) -> pd.DataFrame:
    """光伏夜间/低辐照强制归零。

    约束条件：
    - period 不在 daylight_period_range 内，或
    - poai <= poai_threshold
    """
    if len(pred_meta_df) != len(q_df):
        raise ValueError("pred_meta_df 与 q_df 行数不一致，无法应用光伏约束")

    out = q_df.copy()
    period = pd.to_numeric(pred_meta_df.get(period_col, np.nan), errors="coerce")
    poai = pd.to_numeric(pred_meta_df.get(poai_col, np.nan), errors="coerce").fillna(0.0)

    p_min, p_max = daylight_period_range
    is_daylight = period.between(int(p_min), int(p_max), inclusive="both")
    zero_mask = (~is_daylight) | (poai <= float(poai_threshold))
    for c in q_cols:
        out.loc[zero_mask.values, c] = 0.0
    return enforce_monotonic_quantiles(out, q_cols)


def build_time_bucket(hour: pd.Series) -> pd.Series:
    """按小时构造峰平谷分组。"""
    h = pd.to_numeric(hour, errors="coerce").fillna(-1).astype(int)
    out = pd.Series("other", index=h.index, dtype=object)
    out[h.isin([0, 1, 2, 3, 4, 5])] = "valley"
    out[h.isin([10, 11, 12, 13, 14, 15])] = "midday"
    out[h.isin([18, 19, 20, 21])] = "peak"
    out[h.isin([6, 7, 8, 9, 16, 17, 22, 23])] = "normal"
    return out


def build_price_regime(price: pd.Series, thresholds: tuple[float, float, float] = (0.0, 55.0, 300.0)) -> pd.Series:
    """按电价构造 regime 分组。

    thresholds = (t0, t1, t2):
      x <= t0: negative_or_zero
      t0 < x <= t1: low
      t1 < x <= t2: normal
      x > t2: spike
    """
    t0, t1, t2 = [float(v) for v in thresholds]
    x = pd.to_numeric(price, errors="coerce").fillna(0.0)
    out = pd.Series("normal", index=x.index, dtype=object)
    out[x <= t0] = "negative_or_zero"
    out[(x > t0) & (x <= t1)] = "low"
    out[(x > t1) & (x <= t2)] = "normal"
    out[x > t2] = "spike"
    return out


def _conformal_scores(y_true: pd.Series, q_low: pd.Series, q_high: pd.Series) -> pd.Series:
    yt = pd.to_numeric(y_true, errors="coerce")
    lo = pd.to_numeric(q_low, errors="coerce")
    hi = pd.to_numeric(q_high, errors="coerce")
    return pd.concat([lo - yt, yt - hi], axis=1).max(axis=1).clip(lower=0.0).fillna(0.0)


def fit_global_conformal_delta(
    y_true: pd.Series,
    q_low: pd.Series,
    q_high: pd.Series,
    target_coverage: float,
    min_samples: int = 96,
) -> float:
    """拟合全局对称扩张 delta（Conformal score 分位数）。"""
    y = pd.to_numeric(y_true, errors="coerce")
    lo = pd.to_numeric(q_low, errors="coerce")
    hi = pd.to_numeric(q_high, errors="coerce")
    keep = y.notna() & lo.notna() & hi.notna()
    if int(keep.sum()) < int(min_samples):
        return 0.0
    scores = _conformal_scores(y[keep], lo[keep], hi[keep]).to_numpy()
    alpha = max(0.0, min(1.0, 1.0 - float(target_coverage)))
    q = float(np.quantile(scores, 1.0 - alpha))
    return max(0.0, q)


def fit_group_conformal_deltas(
    y_true: pd.Series,
    q_low: pd.Series,
    q_high: pd.Series,
    groups: pd.Series,
    target_coverage: float,
    min_samples: int = 48,
    fallback_delta: float = 0.0,
) -> dict[str, float]:
    """拟合分组扩张 delta，不足样本时回退 fallback_delta。"""
    out: dict[str, float] = {}
    g = groups.astype(str)
    for key, idx in g.groupby(g).groups.items():
        sub_y = y_true.loc[idx]
        sub_lo = q_low.loc[idx]
        sub_hi = q_high.loc[idx]
        d = fit_global_conformal_delta(
            sub_y,
            sub_lo,
            sub_hi,
            target_coverage=target_coverage,
            min_samples=min_samples,
        )
        out[str(key)] = d if d > 0 else float(fallback_delta)
    return out


def apply_conformal_delta(
    q_df: pd.DataFrame,
    q_cols: tuple[str, ...],
    global_delta: float = 0.0,
    groups: pd.Series | None = None,
    group_deltas: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """应用对称扩张：最低分位 -= delta，最高分位 += delta；其余列不变后再整体单调化。"""
    out = q_df.copy()
    if len(q_cols) < 2:
        return out
    q_low, q_high = q_cols[0], q_cols[-1]
    lo = pd.to_numeric(out[q_low], errors="coerce").fillna(0.0)
    hi = pd.to_numeric(out[q_high], errors="coerce").fillna(0.0)

    delta = pd.Series(float(global_delta), index=out.index, dtype=float)
    if groups is not None and group_deltas:
        g = groups.astype(str)
        delta = g.map(lambda x: float(group_deltas.get(str(x), global_delta))).astype(float)

    out[q_low] = lo - delta
    out[q_high] = hi + delta
    return enforce_monotonic_quantiles(out, q_cols)

