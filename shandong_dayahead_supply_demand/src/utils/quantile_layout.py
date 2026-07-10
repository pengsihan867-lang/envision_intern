from __future__ import annotations
from typing import Iterable, Sequence

def normalize_alphas(alphas: Iterable[float]) -> list[float]:
    out = sorted(float(a) for a in alphas)
    if len(out) < 2:
        raise ValueError("alphas 至少需要 2 个分位点")
    return out


def alpha_pct_int(alpha: float) -> int:
    return int(round(float(alpha) * 100))


def q_suffix(alpha: float) -> str:
    return f"{alpha_pct_int(alpha):02d}"


def target_q_col(target: str, alpha: float) -> str:
    if not target:
        raise ValueError("target 不能为空")
    return f"{target}_q{q_suffix(alpha)}"


def target_q_cols(target: str, alphas: Sequence[float]) -> list[str]:
    return [target_q_col(target, a) for a in alphas]


def mid_alpha_for_pseudo_median(alphas: Sequence[float]) -> float:
    """网格不含恰 0.5 时取最接近 0.5 的分位；并列时取较小 alpha（如 0.45 先于 0.55）。"""
    seq = [float(a) for a in alphas]
    return float(min(seq, key=lambda a: (abs(a - 0.5), a)))


def idx_low_mid_high(alphas: Sequence[float]) -> tuple[int, int, int]:
    seq = normalize_alphas(alphas)
    n = len(seq)
    mid_a = mid_alpha_for_pseudo_median(seq)
    i_low, i_high = 0, n - 1
    i_mid = 0
    for i, a in enumerate(seq):
        if abs(a - mid_a) < 1e-12:
            i_mid = i
            break
    else:
        i_mid = min(range(n), key=lambda i: (abs(seq[i] - 0.5), seq[i]))
    return i_low, i_mid, i_high


def interval_end_col_names(label_prefix: str, alphas: Sequence[float]) -> tuple[str, str, str]:
    """(q_low_col, q_mid_col, q_high_col)。区间端点用首尾分位；中位口径用 mid_alpha。"""
    seq = normalize_alphas(alphas)
    i0, im, i1 = idx_low_mid_high(seq)
    p = label_prefix
    return (
        target_q_col(p, seq[i0]),
        target_q_col(p, seq[im]),
        target_q_col(p, seq[i1]),
    )


def build_price_forecaster_features(alphas: Sequence[float]) -> list[str]:
    """PriceForecaster.FEATURES 全量清单（稠密分位动态展开）。"""
    a = normalize_alphas(alphas)
    feats: list[str] = [
        "hour", "period", "dayofweek", "is_weekend", "month_num",
        "period_sin", "period_cos", "dow_sin", "dow_cos",
    ]
    for base in ("系统负荷", "风电", "光伏", "新能源"):
        feats.extend(target_q_cols(base, a))
    feats.extend([
        "系统负荷_width", "风电_width", "光伏_width", "renewable_width",
        "竞价空间_low_pressure", "竞价空间_mid_pressure", "竞价空间_high_pressure",
        "bidding_space_pressure_width",
        "load_high_wind_low_inter", "load_high_solar_low_inter",
        "load_low_wind_high_inter", "load_low_solar_high_inter",
        "wind_low_solar_low_inter", "wind_high_solar_high_inter",
        "load_width_wind_width_inter", "load_width_solar_width_inter",
        "renewable_width_load_width_inter",
        "load_low_renewable_high_gap", "load_high_renewable_low_gap",
    ])
    for alpha in a:
        suf = q_suffix(alpha)
        feats.extend([
            f"solar_q{suf}_midday",
            f"wind_q{suf}_peak",
            f"load_q{suf}_peak",
        ])
    feats.extend([
        "solar_width_midday", "renewable_width_midday",
        "wind_width_peak", "load_width_peak",
        "pressure_low_midday", "pressure_mid_midday", "pressure_high_midday",
        "pressure_high_peak", "pressure_width_peak", "pressure_width_midday",
        "renewable_penetration_low_pressure", "renewable_penetration_mid_pressure",
        "renewable_penetration_high_pressure", "renewable_penetration_spread",
        "solar_width_valley", "wind_width_valley",
        "log_系统负荷", "log_新能源", "log_光伏", "log_竞价空间",
        "log_联络线",
        "net_load_ratio", "net_load_ramp",
        "net_load_ramp_1", "net_load_abs_ramp_4",
        "renewable_penetration", "renewable_penetration_sq",
        "renewable_ramp_4", "renewable_abs_ramp_4",
        "log_renewable_penetration",
        "bidding_space_ratio",
        "bidding_space_ramp_4", "bidding_space_abs_ramp_4",
        "is_midday_wide", "is_peak", "is_valley",
        "midday_re_stress", "peak_premium_idx", "valley_re_pressure",
        "net_load_peak", "net_load_midday", "net_load_valley",
        "renewable_penetration_peak", "renewable_penetration_midday",
        "is_summer", "is_winter",
        "系统负荷_missing", "新能源_missing", "风电_missing",
        "光伏_missing", "竞价空间_missing", "联络线_missing",
        "lag_1d", "lag_7d",
        "lag_1d_mean", "lag_1d_max", "lag_1d_min", "lag_1d_std",
        "shift_192", "shift_192_missing",
        "realtime_price_prior", "dayahead_price_prior",
        "pred_spread_prior", "pred_spread_prior_shift_192",
        "realtime_price_prior_missing", "dayahead_price_prior_missing",
        "pred_spread_prior_missing", "pred_spread_prior_shift_192_missing",
        "bidding_space_inv", "bidding_space_sq", "net_load_mid", "net_load_peak_inter",
        "tight_supply_index", "is_sink_price", "is_sink_space",
        "sink_confidence", "prior_volatility_4h", "prior_diff_1h", "prior_smooth_1h",
        "is_spike_price", "is_spike_space", "spike_confidence",
        "prior_trust_score", "slope_match_idx",
    ])
    return feats


def build_reference_clean_price_features() -> list[str]:
    """参考项目风格的电价核心特征：强电价先验 + 干净供需/竞价空间。

    不使用物理量分位、区间宽度、pressure width 和大量交互项，避免强竞价空间信号被稀释。
    """
    return [
        "hour", "month_num",
        "realtime_price_prior", "dayahead_price_prior",
        "pred_spread_prior", "pred_spread_prior_shift_192",
        "shift_192",
        "系统负荷", "新能源", "风电", "光伏", "联络线", "竞价空间",
        "log_系统负荷", "log_新能源", "log_光伏", "log_联络线", "log_竞价空间",
        "bidding_space_ratio",
    ]


def build_full_no_prior_price_features(alphas: Sequence[float]) -> list[str]:
    """复杂物理/pressure 特征集，但剔除所有电价先验列。

    用作先验失效时的 fallback 模型，避免坏的 D+n 电价先验继续污染预测。
    """
    prior_cols = {
        "realtime_price_prior",
        "dayahead_price_prior",
        "pred_spread_prior",
        "pred_spread_prior_shift_192",
        "realtime_price_prior_missing",
        "dayahead_price_prior_missing",
        "pred_spread_prior_missing",
        "pred_spread_prior_shift_192_missing",
    }
    return [c for c in build_price_forecaster_features(alphas) if c not in prior_cols]
