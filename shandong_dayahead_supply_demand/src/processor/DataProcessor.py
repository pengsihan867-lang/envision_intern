from __future__ import annotations
from typing import Iterable, Optional
import numpy as np
import pandas as pd
from src.utils.core import add_time_features
from src.utils.quantile_layout import (
    idx_low_mid_high,
    normalize_alphas,
    q_suffix,
    target_q_col,
    target_q_cols,
)


class DataProcessor:
    """读取/合并 weather + load，按目标日 D 切分训练集与预测集（D 当日）。

    Args:
        weather_df: 原始气象 DataFrame（首列为时间）
        load_df:    原始负荷/电价 DataFrame（首列为时间）
        config:     全局配置 dict（仅取 features / feature_columns / business_params）
    """

    def __init__(
        self,
        weather_df: pd.DataFrame,
        load_df: pd.DataFrame,
        config: dict,
    ):
        self.config = config
        fc = config.get("feature_columns", {})
        self._col_temp = fc.get("temperature", "ENS_AVG.TMP")
        self._col_ws = fc.get("wind_speed", "ENS_AVG.WS")
        self._col_poai = fc.get("solar_irradiance", "ENS_AVG.poai")

        keep_load = list(config["features"]["load_raw"])
        keep_weather = list(config["features"]["weather_raw"])

        self._weather = self._parse_raw(weather_df, keep_weather)
        self._load = self._parse_raw(load_df, keep_load)
        self._load = self._standardize_price_label_columns(self._load)
        self._merged = self._merge_weather_load()

    @staticmethod
    def _parse_raw(df: pd.DataFrame, keep_value_cols: list[str]) -> pd.DataFrame:
        """解析时间列、添加时间特征、按声明的列做过滤保留。

        会先丢弃 timestamp 解析失败 (NaT) 的行，避免下游 dtype 转换报错。
        """
        df = df.copy()
        ts_col = df.columns[0]
        df = df.rename(columns={ts_col: "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df[df["timestamp"].notna()].copy()
        df = add_time_features(df, ts_col="timestamp")
        cols = (
            ["timestamp", "date", "period", "hour", "minute", "dayofweek",
             "month", "month_num", "is_weekend"]
            + [c for c in keep_value_cols if c in df.columns]
        )
        return df[cols].drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    @staticmethod
    def _standardize_price_label_columns(df: pd.DataFrame) -> pd.DataFrame:
        """把不同市场数据中的统一结算点价格映射为模型训练标签列。"""
        out = df.copy()
        if "实时电价" not in out.columns and "实时电价_统一结算点" in out.columns:
            out["实时电价"] = pd.to_numeric(out["实时电价_统一结算点"], errors="coerce")
        if "日前电价" not in out.columns and "日前电价_统一结算点" in out.columns:
            out["日前电价"] = pd.to_numeric(out["日前电价_统一结算点"], errors="coerce")
        return out

    def _merge_weather_load(self) -> pd.DataFrame:
        """按 timestamp outer join 气象与负荷表。气象列优先于负荷的同名列（不重叠）。"""
        time_keys = ["timestamp", "date", "period", "hour", "minute",
                     "dayofweek", "month", "month_num", "is_weekend"]
        weather_value_cols = [c for c in self._weather.columns if c not in time_keys]
        load_value_cols = [c for c in self._load.columns if c not in time_keys]

        w = self._weather[["timestamp"] + weather_value_cols]
        l = self._load[time_keys + load_value_cols]
        merged = pd.merge(l, w, on="timestamp", how="outer").sort_values("timestamp")

        # outer join 后部分 timestamp 仅出现在气象表中，需要补齐时间特征
        missing = merged["date"].isna()
        if missing.any():
            ts = pd.to_datetime(merged.loc[missing, "timestamp"])
            merged.loc[missing, "date"] = ts.dt.normalize()
            merged.loc[missing, "period"] = (ts.dt.hour * 4 + ts.dt.minute // 15)
            merged.loc[missing, "hour"] = ts.dt.hour
            merged.loc[missing, "minute"] = ts.dt.minute
            merged.loc[missing, "dayofweek"] = ts.dt.dayofweek
            merged.loc[missing, "month"] = ts.dt.strftime("%Y-%m")
            merged.loc[missing, "month_num"] = ts.dt.month
            merged.loc[missing, "is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)

        for c in ("period", "hour", "minute", "dayofweek", "month_num", "is_weekend"):
            merged[c] = merged[c].astype(int)
        return merged.reset_index(drop=True)

    @property
    def merged_df(self) -> pd.DataFrame:
        """全量合并表（只读视图）。"""
        return self._merged.copy()

    # ── 切分 ──
    def split_for_target_date(
        self,
        target_date: pd.Timestamp,
        train_window_days: Optional[int] = None,
        horizon_days: int = 1,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """按目标日 D 切分。

        train_df: timestamp ∈ [anchor_date - train_window_days, anchor_date)，全部含真实值
        pred_df:  timestamp ∈ [D, D+1)，96 行。
                  anchor_date = D - (h-1)。即 D+1 预测时 anchor=D，D+2 预测时 anchor=D-1。

        Args:
            target_date: 目标日 D（pd.Timestamp，自动 normalize 为 00:00）
            train_window_days: 训练数据窗口；None 表示用 < D 的全部历史
            horizon_days: 预测步长天数（>=1）

        Returns:
            (train_df, pred_df) 两个 DataFrame，均按 timestamp 升序
        """
        D = pd.Timestamp(target_date).normalize()
        h = max(1, int(horizon_days))
        anchor_date = D - pd.Timedelta(days=h - 1)
        pred_start = D
        pred_end = D + pd.Timedelta(days=1)

        all_df = self._merged
        train_mask = all_df["timestamp"] < anchor_date
        pred_mask = (all_df["timestamp"] >= pred_start) & (all_df["timestamp"] < pred_end)
        train_df = all_df[train_mask].copy()
        pred_df = all_df[pred_mask].copy()

        if train_window_days is not None:
            cutoff = anchor_date - pd.Timedelta(days=int(train_window_days))
            train_df = train_df[train_df["timestamp"] >= cutoff].copy()

        # 防穿越硬断言：训练 max < D ≤ pred min
        if not train_df.empty:
            assert train_df["timestamp"].max() < anchor_date, (
                f"train_df 含有 ≥ {anchor_date} 的样本，存在数据穿越"
            )
        if not pred_df.empty:
            assert pred_df["timestamp"].min() >= pred_start, (
                f"pred_df 起点 < {pred_start}，存在数据穿越"
            )

        return train_df.reset_index(drop=True), pred_df.reset_index(drop=True)

    # ── 滞后特征（仅依赖 < D 的样本） ──
    def attach_period_lags(
        self,
        target_df: pd.DataFrame,
        source_df: pd.DataFrame,
        target_col: str,
        lags_in_days: Iterable[int] = (1, 7),
    ) -> pd.DataFrame:
        """为 target_df 注入 `lag_<N>d` 列：对每行 (date, period)，取 source_df 中
        (date - N 天, period) 的 target_col 值。

        source_df 必须包含 date / period / target_col 三列且严格在 target_df 之前；
        函数内部不做 < D 过滤，调用方需保证 source_df 仅含训练 / 历史样本。
        """
        out = target_df.copy()
        if target_col not in source_df.columns:
            for n in lags_in_days:
                out[f"lag_{n}d"] = np.nan
            return out

        src = source_df[["date", "period", target_col]].copy()
        src["date"] = pd.to_datetime(src["date"])
        out["date"] = pd.to_datetime(out["date"])
        for n in lags_in_days:
            shifted = src.copy()
            shifted["date"] = shifted["date"] + pd.Timedelta(days=int(n))
            shifted = shifted.rename(columns={target_col: f"lag_{n}d"})
            out = pd.merge(
                out,
                shifted[["date", "period", f"lag_{n}d"]],
                on=["date", "period"],
                how="left",
            )
        return out

    def attach_daily_summary_lags(
        self,
        target_df: pd.DataFrame,
        source_df: pd.DataFrame,
        target_col: str,
        lag_days: int = 1,
    ) -> pd.DataFrame:
        """注入「N 天前的全日聚合统计」：lag_<N>d_mean / lag_<N>d_max / lag_<N>d_min / lag_<N>d_std。

        例如 lag_days=1 时，D 日所有 96 行共享同一组 D-1 日的统计值。
        """
        out = target_df.copy()
        if target_col not in source_df.columns:
            for stat in ("mean", "max", "min", "std"):
                out[f"lag_{lag_days}d_{stat}"] = np.nan
            return out

        daily = (
            source_df.groupby("date")[target_col]
            .agg(["mean", "max", "min", "std"])
            .reset_index()
        )
        daily["date"] = pd.to_datetime(daily["date"]) + pd.Timedelta(days=int(lag_days))
        for stat in ("mean", "max", "min", "std"):
            daily = daily.rename(columns={stat: f"lag_{lag_days}d_{stat}"})

        out["date"] = pd.to_datetime(out["date"])
        out = pd.merge(
            out,
            daily[["date"] + [f"lag_{lag_days}d_{s}" for s in ("mean", "max", "min", "std")]],
            on="date",
            how="left",
        )
        return out

    @staticmethod
    def _extract_price_priors(
        df: pd.DataFrame,
        horizon_days: int = 1,
    ) -> tuple[pd.Series, pd.Series]:
        """从 D+n 预测列中提取实时/日前电价先验。

        根据业务规则：n_horizon 对应 CSV 中的 D+n。
        即 suffix = horizon_days。
        """
        h = max(1, int(horizon_days))
        h_suffix = h
        rt_candidates = [
            f"实时电价_统一结算点_D+{h_suffix}",
            f"实时电价_d+{h_suffix}预测",
            f"实时电价D+{h_suffix}预测",
            f"实时电价_D+{h_suffix}",
            "实时电价_prior",
            "realtime_price_prior",
        ]
        da_candidates = [
            f"日前电价_统一结算点_D+{h_suffix}",
            f"日前电价_d+{h_suffix}预测",
            f"日前电价D+{h_suffix}预测",
            f"日前电价_D+{h_suffix}",
            "日前电价_prior",
            "dayahead_price_prior",
        ]

        def _pick(candidates: list[str]) -> pd.Series:
            for c in candidates:
                if c in df.columns:
                    return pd.to_numeric(df[c], errors="coerce")
            return pd.Series(np.nan, index=df.index, dtype=float)

        return _pick(rt_candidates), _pick(da_candidates)

    @staticmethod
    def align_physical_algorithms(
        df: pd.DataFrame,
        horizon_days: int = 1,
    ) -> pd.DataFrame:
        """根据预测步长，将 D+n 算法预测值映射为基础物理量列名。
        
        根据业务规则：n_horizon 对应 CSV 中的 D+n。
        即 suffix = horizon_days。
        """
        out = df.copy()
        h = max(1, int(horizon_days))
        h_suffix = h
        
        mapping = {
            f"系统负荷_算法D+{h_suffix}": "系统负荷",
            f"风电_算法D+{h_suffix}": "风电",
            f"光伏_算法D+{h_suffix}": "光伏",
            f"新能源_算法D+{h_suffix}": "新能源",
            f"联络线_算法D+{h_suffix}": "联络线",
            f"非市场化出力_算法D+{h_suffix}": "非市场化出力",
        }
        
        for src, dst in mapping.items():
            if src in out.columns:
                # 如果目标列已存在（可能是实测值），则覆盖它，因为在预测步长下算法预测更相关
                out[dst] = pd.to_numeric(out[src], errors="coerce")
                
        return out

    @staticmethod
    def attach_price_prior_features(
        target_df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
        horizon_days: int = 1,
    ) -> pd.DataFrame:
        """注入电价先验标准列：
        - realtime_price_prior / dayahead_price_prior
        - pred_spread_prior = realtime - dayahead
        - pred_spread_prior_shift_192（D-2 同时段）
        以及对应 missing 标记列。
        """
        out = target_df.copy()
        rt, da = DataProcessor._extract_price_priors(
            out,
            horizon_days=horizon_days,
        )
        out["realtime_price_prior"] = rt
        out["dayahead_price_prior"] = da
        out["pred_spread_prior"] = rt - da

        if history_df is None:
            out["pred_spread_prior_shift_192"] = (
                pd.to_numeric(out["pred_spread_prior"], errors="coerce")
                .shift(192)
            )
        else:
            hist = history_df.copy()
            if hist.empty:
                out["pred_spread_prior_shift_192"] = np.nan
            else:
                rt_hist, da_hist = DataProcessor._extract_price_priors(
                    hist,
                    horizon_days=horizon_days,
                )
                hist["pred_spread_prior"] = rt_hist - da_hist
                hist["date"] = pd.to_datetime(hist["date"]) + pd.Timedelta(days=2)
                hist = hist[["date", "period", "pred_spread_prior"]].rename(
                    columns={"pred_spread_prior": "pred_spread_prior_shift_192"}
                )
                out["date"] = pd.to_datetime(out["date"])
                out = pd.merge(out, hist, on=["date", "period"], how="left")

        for c in (
            "realtime_price_prior",
            "dayahead_price_prior",
            "pred_spread_prior",
            "pred_spread_prior_shift_192",
        ):
            out[f"{c}_missing"] = pd.to_numeric(out[c], errors="coerce").isna().astype(float)

        return out

    @staticmethod
    def augment_price_physical_features(
        out: pd.DataFrame,
        alphas: Iterable[float],
    ) -> pd.DataFrame:
        """由 系统负荷/风电/光伏 的稠密分位列派生宽度、新能源、竞价压力与其它交互特征。

        要求 ``out`` 已含各 ``{base}_qXX`` 及 ``联络线``（可全为 0）。
        """
        a = normalize_alphas(alphas)
        original_cols = set(out.columns)
        i0, im, i1 = idx_low_mid_high(a)
        eps = 1e-8

        if "联络线" not in out.columns:
            out["联络线"] = 0.0
        out["联络线"] = pd.to_numeric(out["联络线"], errors="coerce").fillna(0.0)
        tie = out["联络线"]

        for base in ("系统负荷", "风电", "光伏"):
            cols = target_q_cols(base, a)
            mat = np.column_stack(
                [pd.to_numeric(out[c], errors="coerce").fillna(0.0).to_numpy() for c in cols]
            )
            out[f"{base}_width"] = mat.max(axis=1) - mat.min(axis=1)

        for alpha in a:
            out[target_q_col("新能源", alpha)] = (
                pd.to_numeric(out[target_q_col("风电", alpha)], errors="coerce").fillna(0.0)
                + pd.to_numeric(out[target_q_col("光伏", alpha)], errors="coerce").fillna(0.0)
            )
        rcols = target_q_cols("新能源", a)
        rmat = np.column_stack(
            [pd.to_numeric(out[c], errors="coerce").fillna(0.0).to_numpy() for c in rcols]
        )
        out["renewable_width"] = rmat.max(axis=1) - rmat.min(axis=1)

        lo_l = target_q_col("系统负荷", a[i0])
        hi_l = target_q_col("系统负荷", a[i1])
        mid_l = target_q_col("系统负荷", a[im])
        lo_w = target_q_col("风电", a[i0])
        hi_w = target_q_col("风电", a[i1])
        mid_w = target_q_col("风电", a[im])
        lo_s = target_q_col("光伏", a[i0])
        hi_s = target_q_col("光伏", a[i1])
        mid_s = target_q_col("光伏", a[im])

        out["竞价空间_low_pressure"] = out[lo_l] - out[hi_w] - out[hi_s] - tie
        out["竞价空间_mid_pressure"] = out[mid_l] - out[mid_w] - out[mid_s] - tie
        out["竞价空间_high_pressure"] = out[hi_l] - out[lo_w] - out[lo_s] - tie
        out["bidding_space_pressure_width"] = (
            out["竞价空间_high_pressure"] - out["竞价空间_low_pressure"]
        )

        is_midday = out["hour"].isin([10, 11, 12, 13, 14, 15]).astype(float)
        is_peak = out["hour"].isin([18, 19, 20, 21]).astype(float)
        is_valley = out["hour"].isin([0, 1, 2, 3, 4, 5]).astype(float)

        out["load_high_wind_low_inter"] = out[hi_l] * out[lo_w]
        out["load_high_solar_low_inter"] = out[hi_l] * out[lo_s]
        out["load_low_wind_high_inter"] = out[lo_l] * out[hi_w]
        out["load_low_solar_high_inter"] = out[lo_l] * out[hi_s]
        out["wind_low_solar_low_inter"] = out[lo_w] * out[lo_s]
        out["wind_high_solar_high_inter"] = out[hi_w] * out[hi_s]
        out["load_width_wind_width_inter"] = out["系统负荷_width"] * out["风电_width"]
        out["load_width_solar_width_inter"] = out["系统负荷_width"] * out["光伏_width"]
        out["renewable_width_load_width_inter"] = out["renewable_width"] * out["系统负荷_width"]
        out["load_low_renewable_high_gap"] = out[lo_l] - out[hi_w] - out[hi_s]
        out["load_high_renewable_low_gap"] = out[hi_l] - out[lo_w] - out[lo_s]

        for alpha in a:
            suf = q_suffix(alpha)
            pq = target_q_col("光伏", alpha)
            out[f"solar_q{suf}_midday"] = out[pq] * is_midday
            wq = target_q_col("风电", alpha)
            out[f"wind_q{suf}_peak"] = out[wq] * is_peak
            lq = target_q_col("系统负荷", alpha)
            out[f"load_q{suf}_peak"] = out[lq] * is_peak

        out["solar_width_midday"] = out["光伏_width"] * is_midday
        out["renewable_width_midday"] = out["renewable_width"] * is_midday
        out["wind_width_peak"] = out["风电_width"] * is_peak
        out["load_width_peak"] = out["系统负荷_width"] * is_peak

        out["pressure_low_midday"] = out["竞价空间_low_pressure"] * is_midday
        out["pressure_mid_midday"] = out["竞价空间_mid_pressure"] * is_midday
        out["pressure_high_midday"] = out["竞价空间_high_pressure"] * is_midday
        out["pressure_high_peak"] = out["竞价空间_high_pressure"] * is_peak
        out["pressure_width_peak"] = out["bidding_space_pressure_width"] * is_peak
        out["pressure_width_midday"] = out["bidding_space_pressure_width"] * is_midday

        r_lo = target_q_col("新能源", a[i0])
        r_mid = target_q_col("新能源", a[im])
        r_hi = target_q_col("新能源", a[i1])
        out["renewable_penetration_low_pressure"] = out[r_hi] / out[lo_l].clip(lower=eps)
        out["renewable_penetration_mid_pressure"] = out[r_mid] / out[mid_l].clip(lower=eps)
        out["renewable_penetration_high_pressure"] = out[r_lo] / out[hi_l].clip(lower=eps)
        out["renewable_penetration_spread"] = (
            out["renewable_penetration_low_pressure"] - out["renewable_penetration_high_pressure"]
        )
        out["solar_width_valley"] = out["光伏_width"] * is_valley
        out["wind_width_valley"] = out["风电_width"] * is_valley

        # 新增高阶/交互特征
        # 1. 竞价空间压力（非线性）
        # 使用 mid_pressure 作为基准，加上 eps 避免除零，100MW 是一个合理的平滑常数
        out["bidding_space_inv"] = 1.0 / (out["竞价空间_mid_pressure"].clip(lower=0) + 100.0)
        out["bidding_space_sq"] = (out["竞价空间_mid_pressure"] / 1000.0) ** 2  # 归一化以防数值爆炸

        # 2. 净负荷交互
        out["net_load_mid"] = out[mid_l] - out[mid_w] - out[mid_s]
        out["net_load_peak_inter"] = out["net_load_mid"] * is_peak

        # 3. 极端供应紧张指数 (最差情况模拟)
        out["tight_supply_index"] = out[hi_l] - out[lo_w] - out[lo_s] - tie

        # 4. 市场“沉底”与信心指标
        # 当竞价空间很小且先验电价很低时，模型应该更有信心给出窄区间
        if "realtime_price_prior" in out.columns:
            prior = pd.to_numeric(out["realtime_price_prior"], errors="coerce").fillna(0.0)
            out["is_sink_price"] = (prior < 300).astype(float)
            out["is_sink_space"] = (out["竞价空间_mid_pressure"] < 15000).astype(float)
            out["sink_confidence"] = out["is_sink_price"] * out["is_sink_space"]
            
            # 先验曲线的形态特征：波动率与动量
            out["prior_volatility_4h"] = prior.rolling(16, min_periods=1).std().fillna(0.0)
            out["prior_diff_1h"] = prior.diff(4).fillna(0.0)
            out["prior_smooth_1h"] = prior.rolling(4, min_periods=1).mean().fillna(0.0)

            # 5. 尖峰信心指标
            out["is_spike_price"] = (prior > 400).astype(float)
            out["is_spike_space"] = (out["竞价空间_mid_pressure"] > 18000).astype(float)
            # 波动率越小，信心越高。10.0 是平滑项
            out["spike_confidence"] = out["is_spike_price"] * out["is_spike_space"] * (10.0 / (out["prior_volatility_4h"] + 10.0))

            # 6. 趋势一致性：负荷变动与先验变动方向是否一致
            load_diff = out[mid_l].diff(4).fillna(0.0)
            out["slope_match_idx"] = (np.sign(load_diff) == np.sign(out["prior_diff_1h"])).astype(float)
            
            # 7. 先验信任度（默认逻辑，如果 main.py 没注入则给中值）
            if "prior_trust_score" not in out.columns:
                out["prior_trust_score"] = 0.5
        else:
            for c in ["is_sink_price", "is_sink_space", "sink_confidence", 
                      "prior_volatility_4h", "prior_diff_1h", "prior_smooth_1h",
                      "is_spike_price", "is_spike_space", "spike_confidence",
                      "prior_trust_score", "slope_match_idx"]:
                out[c] = 0.0

        out["系统负荷_pred"] = out[mid_l]
        out["风电_pred"] = out[mid_w]
        out["光伏_pred"] = out[mid_s]
        out["新能源_pred"] = out[r_mid]
        out["竞价空间_pred"] = out["竞价空间_mid_pressure"]

        # 仅对本函数新增的衍生特征做 0 填充，避免把原始输入缺失一律污染为 0。
        derived_cols = [c for c in out.columns if c not in original_cols]
        for c in derived_cols:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
        return out

    @staticmethod
    def attach_physical_quantiles(
        price_pred_df: pd.DataFrame,
        physical_quantile_df: pd.DataFrame,
        target_date: pd.Timestamp,
        alphas: Iterable[float],
    ) -> pd.DataFrame:
        """为电价预测集注入物理量全分位特征与兼容 _pred 列（分位网格由 ``alphas`` 决定）。"""
        a = normalize_alphas(alphas)
        D = pd.Timestamp(target_date).normalize()
        sub = physical_quantile_df[
            pd.to_datetime(physical_quantile_df["date"]) == D
        ].sort_values("period")

        out = price_pred_df.sort_values("period").reset_index(drop=True).copy()
        if len(sub) != len(out):
            raise ValueError(
                f"物理量分位行数 ({len(sub)}) 与电价预测集 ({len(out)}) 不匹配"
            )

        required_cols: list[str] = []
        for base in ("系统负荷", "风电", "光伏"):
            required_cols.extend(target_q_cols(base, a))
        miss = [c for c in required_cols if c not in sub.columns]
        if miss:
            raise ValueError(f"physical_quantile_df 缺少必要列: {miss}")

        for c in required_cols:
            out[c] = pd.to_numeric(sub[c].values, errors="coerce")

        if "联络线" not in out.columns or out["联络线"].isna().all():
            out["联络线"] = 0.0
        out["联络线"] = pd.to_numeric(out["联络线"], errors="coerce").fillna(0.0)

        return DataProcessor.augment_price_physical_features(out, a)

    @staticmethod
    def attach_physical_median(
        price_pred_df: pd.DataFrame,
        physical_quantile_df: pd.DataFrame,
        target_date: pd.Timestamp,
        alphas: Iterable[float],
    ) -> pd.DataFrame:
        """兼容旧接口：内部复用 attach_physical_quantiles。"""
        return DataProcessor.attach_physical_quantiles(
            price_pred_df=price_pred_df,
            physical_quantile_df=physical_quantile_df,
            target_date=target_date,
            alphas=alphas,
        )
