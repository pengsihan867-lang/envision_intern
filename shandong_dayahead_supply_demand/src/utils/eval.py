from __future__ import annotations
import numpy as np
import pandas as pd

DEFAULT_PRICE_MAPE_SMAPE_CUTOFF = 55.0


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Pinball loss（分位数损失），数值越低越好。"""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    diff = yt - yp
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def crps_approx(
    y_true: np.ndarray,
    quantile_preds: list[np.ndarray] | tuple[np.ndarray, ...],
    alphas: list[float] | tuple[float, ...],
) -> float:
    """CRPS 近似：由多档分位 pinball loss 平均后乘 2 估计。"""
    if len(quantile_preds) != len(alphas):
        raise ValueError("quantile_preds ? alphas ??????")
    if len(alphas) == 0:
        return float("nan")
    losses = [
        pinball_loss(y_true, q, float(a))
        for q, a in zip(quantile_preds, alphas)
    ]
    # CRPS = 2 * integral_0^1 pinball(alpha) d alpha???? q_low/q50/q_high ?????
    return float(2.0 * np.mean(losses))


def picp(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> float:
    """Prediction Interval Coverage Probability：真实值落在 [q_low, q_high] 的比例。"""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def mpiw(q_low: np.ndarray, q_high: np.ndarray) -> float:
    """Mean Prediction Interval Width：区间宽度均值。"""
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    return float(np.mean(hi - lo))


def winkler_score(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """Winkler Score / Interval Score，数值越低越好。

    对 90% 区间 q05-q95，alpha=0.1。区间内只计算宽度；区间外额外按
    2 / alpha 惩罚越界幅度。
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha 必须在 (0, 1) 内，当前: {alpha}")

    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    width = hi - lo
    lower_penalty = (2.0 / alpha) * (lo - yt) * (yt < lo)
    upper_penalty = (2.0 / alpha) * (yt - hi) * (yt > hi)
    return float(np.mean(width + lower_penalty + upper_penalty))


def overshoot_metrics(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
    alpha: float = 0.1,
) -> dict[str, float]:
    """区间越界幅度与惩罚项。

    overshoot_total_amount 是所有样本越界距离之和；
    overshoot_total_penalties 是 Winkler 公式中的越界惩罚项之和；
    overshoot_combined_score 是每个样本平均越界惩罚，满足：
      Winkler Score = MPIW + overshoot_combined_score
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha 必须在 (0, 1) 内，当前: {alpha}")

    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(q_low, dtype=float)
    hi = np.asarray(q_high, dtype=float)
    lower_overshoot = np.maximum(lo - yt, 0.0)
    upper_overshoot = np.maximum(yt - hi, 0.0)
    total_amount = lower_overshoot + upper_overshoot
    total_penalties = (2.0 / alpha) * total_amount
    return {
        "overshoot_total_amount": float(np.sum(total_amount)),
        "overshoot_total_penalties": float(np.sum(total_penalties)),
        "overshoot_combined_score": float(np.mean(total_penalties)),
    }


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-8,
    cutoff: float | None = None,
) -> float:
    yt = np.asarray(y_true, dtype=float).copy()
    yp = np.asarray(y_pred, dtype=float).copy()
    if cutoff is not None:
        yt[yt <= cutoff] = cutoff
        yp[yp <= cutoff] = cutoff
    return float(np.mean(np.abs((yt - yp) / (np.abs(yt) + eps))) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray, cutoff: float | None = None) -> float:
    """SMAPE 风格精度（100 分制），与 m+1_final.utils.calc_smape 同步。"""
    yt = np.asarray(y_true, dtype=float).copy()
    yp = np.asarray(y_pred, dtype=float).copy()
    if cutoff is not None:
        yt[yt <= cutoff] = cutoff
        yp[yp <= cutoff] = cutoff
    eps = np.finfo(np.float64).eps
    denom = (np.abs(yt) + np.abs(yp)) / 2.0 + eps
    return float(100.0 - np.mean(np.abs(yt - yp) / denom) * 100.0)


def evaluate_intervals(
    y_true: np.ndarray,
    pred_lower: np.ndarray,
    pred_upper: np.ndarray,
    pred_median: np.ndarray,
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
    mape_smape_cutoff: float | None = None,
) -> dict[str, float]:
    """统一的分位数区间评估指标包。

    返回字段（与参考 notebook 相同的命名习惯）：
      MAE / RMSE / MAPE / SMAPE: 中位数点预测误差
      PICP / MPIW / Winkler_XX:  区间覆盖率、宽度与综合区间分数
      覆盖率 / 平均宽度 / 综合分数Winkler_Score / 越界*: 与参考 notebook 表头对齐
      Pinball_low / Pinball_high / Pinball_median: 分位数损失
      coverage_target:           理论/名义覆盖率（alpha_high - alpha_low），
                                 仅由分位设定决定（如 0.05–0.95 恒为 0.90），与 y 无关；经验覆盖率见 PICP
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(pred_lower, dtype=float)
    hi = np.asarray(pred_upper, dtype=float)
    md = np.asarray(pred_median, dtype=float)
    interval_alpha = float(1.0 - (alpha_high - alpha_low))
    interval_pct = int(round((alpha_high - alpha_low) * 100))
    coverage = picp(yt, lo, hi)
    width = mpiw(lo, hi)
    winkler = winkler_score(yt, lo, hi, alpha=interval_alpha)
    overshoot = overshoot_metrics(yt, lo, hi, alpha=interval_alpha)
    pb_low = pinball_loss(yt, lo, alpha_low)
    pb_high = pinball_loss(yt, hi, alpha_high)
    pb_median = pinball_loss(yt, md, 0.5)
    crps = crps_approx(
        yt,
        quantile_preds=(lo, md, hi),
        alphas=(alpha_low, 0.5, alpha_high),
    )
    target_coverage = float(alpha_high - alpha_low)

    return {
        "MAE": mae(yt, md),
        "RMSE": rmse(yt, md),
        "MAPE": mape(yt, md, cutoff=mape_smape_cutoff),
        "SMAPE": smape(yt, md, cutoff=mape_smape_cutoff),
        "PICP": coverage,
        "MPIW": width,
        f"Winkler_{interval_pct}": winkler,
        "Pinball_low": pb_low,
        "Pinball_high": pb_high,
        "Pinball_median": pb_median,
        "Pinball_mean": float(np.mean([pb_low, pb_high, pb_median])),
        "CRPS": crps,
        "coverage_target": target_coverage,
        "Coverage_Error": abs(coverage - target_coverage),
        "覆盖率": coverage,
        "平均宽度": width,
        "综合分数Winkler_Score": winkler,
        "越界Combine_Score": overshoot["overshoot_combined_score"],
        "越界总惩罚": overshoot["overshoot_total_penalties"],
        "越界总幅度": overshoot["overshoot_total_amount"],
        "理论覆盖率": target_coverage,
    }


def evaluate_intervals_df(
    df: pd.DataFrame,
    label_name: str,
    cols_low_high: tuple[str, str],
    col_median: str | None = None,
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
    mape_smape_cutoff: float | None = None,
) -> pd.Series:
    """从 DataFrame 中按列名取值后调用 evaluate_intervals。"""
    lo_col, hi_col = cols_low_high
    md = df[col_median].values if col_median else 0.5 * (df[lo_col].values + df[hi_col].values)
    metrics = evaluate_intervals(
        df[label_name].values,
        df[lo_col].values,
        df[hi_col].values,
        md,
        alpha_low=alpha_low,
        alpha_high=alpha_high,
        mape_smape_cutoff=mape_smape_cutoff,
    )
    return pd.Series(metrics)


def _interval_winkler_key(alpha_low: float, alpha_high: float) -> str:
    interval_pct = int(round((float(alpha_high) - float(alpha_low)) * 100))
    return f"Winkler_{interval_pct}"


def _theoretical_coverage_col_name(alpha_low: float, alpha_high: float) -> str:
    return f"理论覆盖率({float(alpha_low):g}-{float(alpha_high):g})"


def evaluate_compare_df(
    df: pd.DataFrame,
    label_name: str,
    columns_of_models: list[tuple[str, str, str] | tuple[str, str, str, str]],
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
    mape_smape_cutoff: float | None = None,
    slim_interval_metrics: bool = False,
) -> pd.DataFrame:
    """并列对比多个分位数模型，返回一个 DataFrame（行=指标，列=模型名）。

    columns_of_models 每项支持两种长度：
      (low_col, high_col, model_name)
      (low_col, high_col, model_name, median_col)

    slim_interval_metrics=True 时仅保留 PICP、Winkler、理论覆盖率三行（与 notebook 主评估口径一致）。
    """
    out = {}
    for spec in columns_of_models:
        if len(spec) == 3:
            lo_col, hi_col, name = spec
            median_col = None
        else:
            lo_col, hi_col, name, median_col = spec
        out[name] = evaluate_intervals_df(
            df,
            label_name=label_name,
            cols_low_high=(lo_col, hi_col),
            col_median=median_col,
            alpha_low=alpha_low,
            alpha_high=alpha_high,
            mape_smape_cutoff=mape_smape_cutoff,
        )
    full = pd.DataFrame(out).round(4)
    if not slim_interval_metrics:
        return full
    wkey = _interval_winkler_key(alpha_low, alpha_high)
    cov_label = _theoretical_coverage_col_name(alpha_low, alpha_high)
    slim = full.loc[["PICP", wkey, "CRPS", "coverage_target"]].rename(
        index={wkey: "Winkler", "coverage_target": cov_label}
    )
    return slim


def monthly_breakdown(
    df: pd.DataFrame,
    label_name: str,
    cols_low_high: tuple[str, str],
    col_median: str,
    month_col: str = "month",
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
    mape_smape_cutoff: float | None = None,
    slim_interval_metrics: bool = False,
) -> pd.DataFrame:
    """按月分组的回测明细：每月一行，列为指标。

    slim_interval_metrics=True 时只保留：月份、PICP、Winkler、理论覆盖率(α_low-α_high)，
    列名与 notebook 主评估表一致。
    """
    rows = []
    for m, g in df.groupby(month_col):
        metrics = evaluate_intervals(
            g[label_name].values,
            g[cols_low_high[0]].values,
            g[cols_low_high[1]].values,
            g[col_median].values,
            alpha_low=alpha_low,
            alpha_high=alpha_high,
            mape_smape_cutoff=mape_smape_cutoff,
        )
        rows.append({"月份": m, **{k: round(v, 4) for k, v in metrics.items()}})
    out = pd.DataFrame(rows)
    if not slim_interval_metrics:
        return out
    wkey = _interval_winkler_key(alpha_low, alpha_high)
    cov_label = _theoretical_coverage_col_name(alpha_low, alpha_high)
    keep = ["月份", "PICP", wkey, "coverage_target"]
    return (
        out[keep]
        .rename(columns={wkey: "Winkler", "coverage_target": cov_label})
        .round(4)
    )


def add_time_bucket(
    df: pd.DataFrame,
    hour_col: str = "hour",
    out_col: str = "time_bucket",
) -> pd.DataFrame:
    """添加峰平谷时段标签。"""
    out = df.copy()
    h = pd.to_numeric(out[hour_col], errors="coerce").fillna(-1).astype(int)
    out[out_col] = "other"
    out.loc[h.isin([0, 1, 2, 3, 4, 5]), out_col] = "valley"
    out.loc[h.isin([10, 11, 12, 13, 14, 15]), out_col] = "midday"
    out.loc[h.isin([18, 19, 20, 21]), out_col] = "peak"
    out.loc[h.isin([6, 7, 8, 9, 16, 17, 22, 23]), out_col] = "normal"
    return out


def add_price_regime(
    df: pd.DataFrame,
    price_col: str = "实时电价",
    out_col: str = "price_regime",
    thresholds: tuple[float, float, float] = (0.0, 55.0, 300.0),
) -> pd.DataFrame:
    """添加电价 regime 标签。"""
    out = df.copy()
    x = pd.to_numeric(out[price_col], errors="coerce").fillna(0.0)
    t0, t1, t2 = [float(v) for v in thresholds]
    out[out_col] = "normal"
    out.loc[x <= t0, out_col] = "negative_or_zero"
    out.loc[(x > t0) & (x <= t1), out_col] = "low"
    out.loc[(x > t1) & (x <= t2), out_col] = "normal"
    out.loc[x > t2, out_col] = "spike"
    return out


def evaluate_grouped_intervals(
    df: pd.DataFrame,
    group_col: str,
    label_name: str,
    cols_low_high: tuple[str, str],
    col_median: str,
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
    min_group_size: int = 1,
    mape_smape_cutoff: float | None = None,
) -> pd.DataFrame:
    """按分组输出区间指标：每组仅 PICP、Winkler、理论覆盖率（另含样本数 rows）。"""
    rows: list[dict] = []
    src = df.copy()
    src[group_col] = src[group_col].astype(str)
    lo_col, hi_col = cols_low_high
    wkey = _interval_winkler_key(alpha_low, alpha_high)
    cov_label = _theoretical_coverage_col_name(alpha_low, alpha_high)

    for g, sub in src.groupby(group_col):
        if len(sub) < int(min_group_size):
            continue
        m = evaluate_intervals(
            sub[label_name].values,
            sub[lo_col].values,
            sub[hi_col].values,
            sub[col_median].values,
            alpha_low=alpha_low,
            alpha_high=alpha_high,
            mape_smape_cutoff=mape_smape_cutoff,
        )
        rows.append(
            {
                group_col: g,
                "rows": int(len(sub)),
                "PICP": round(float(m["PICP"]), 4),
                "Winkler": round(float(m[wkey]), 4),
                "CRPS": round(float(m["CRPS"]), 4),
                cov_label: round(float(m["coverage_target"]), 4),
            }
        )
    return pd.DataFrame(rows)
