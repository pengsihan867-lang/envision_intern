import numpy as np
import pandas as pd
from loguru import logger
from .base_forecaster import BaseForecaster
from src.utils import HolidayHelper


class LoadForecaster(BaseForecaster):
    """
    系统负荷预测器：双模型架构（稳定时段 + 白昼光伏时段），自定义训练/推理流程。
    白昼时段由 period 32~71 硬编码（通用定义，非地域相关）。
    """

    _SOLAR_PERIOD_START = 32
    _SOLAR_PERIOD_END = 72

    def __init__(self, config):
        super().__init__(config, "xgb_load")
        self.params_solar = config['model_params'].get('xgb_load_solar', {})
        self._SOLAR_PERIODS = range(self._SOLAR_PERIOD_START, self._SOLAR_PERIOD_END)

        self.FEATURES = [
            self._col_temp, self._col_poai, 'tmp_sq', 'tmp_rolling_mean_1h', 'tmp_diff_1h', 'tmp_cubed',
            'is_peak', 'peak_tmp_inter', 'period_sin', 'period_cos', 'month_num',
            'trend_progress', 'tmp_trend_inter',
            'poai_sq_mean',
            'poai_sq', 'poai_cubed', 'poai_tmp_inter', 'poai_tmp_inter_sq', 'poai_is_peak',
            'poai_trend_inter', 'poai_trend_inter_sq',
            'poai_month_inter',
            'is_spring', 'is_summer', 'spring_tmp_inter', 'summer_tmp_inter',
            'is_cny_month', 'abs_days_to_cny', 'cny_impact_decay', 'cny_holiday_ratio', 'cny_diff_lag12',
            'is_nd_month', 'nd_holiday_ratio', 'nd_diff_lag12', 'lag12_is_cny', 'lag12_holiday_ratio',
            'lag1', 'lag12',
        ]

    def _add_features(self, df):
        """
        系统负荷特征工程:
        温度多项式 + 滚动/差分
        辐照多项式 + 交互
        节假日体系（春节、国庆）
        季节标记
        """
        X = self._add_time_features(df.copy())
        t = X[self._col_temp]
        poai = X.get(self._col_poai, pd.Series(0.0, index=X.index))
        m_col = X['month']
        unique_months = m_col.unique()

        X['is_peak'] = ((X['period'] >= 32) & (X['period'] <= 87)).astype(int)

        # ── 节假日 ──
        X['is_cny_month'] = m_col.map({m: HolidayHelper.is_cny_month(m) for m in unique_months})
        X['days_to_cny'] = m_col.map({m: HolidayHelper.get_days_to_cny(m) for m in unique_months})
        X['abs_days_to_cny'] = X['days_to_cny'].abs()
        X['cny_impact_decay'] = np.exp(-0.15 * X['abs_days_to_cny'])
        X['cny_holiday_ratio'] = m_col.map({m: HolidayHelper.get_cny_holiday_ratio(m) for m in unique_months})
        X['nd_holiday_ratio'] = m_col.map({m: HolidayHelper.get_nd_holiday_ratio(m) for m in unique_months})
        X['is_nd_month'] = (X['nd_holiday_ratio'] > 0).astype(int)

        # ── 温度 ──
        X['tmp_sq'] = t ** 2
        X['tmp_cubed'] = t ** 3
        X['tmp_rolling_mean_1h'] = t.rolling(window=4, min_periods=1).mean()
        X['tmp_diff_1h'] = t - t.shift(4).fillna(t)
        X['tmp_trend_inter'] = t * X['trend_progress']
        X['peak_tmp_inter'] = t * X['is_peak']

        # ── 辐照度 ──
        X['poai_sq'] = poai ** 2
        X['poai_cubed'] = poai ** 3
        if 'poai_sq_mean' not in X.columns:
            X['poai_sq_mean'] = X['poai_sq']
        X['poai_tmp_inter'] = poai * t
        X['poai_is_peak'] = poai * X['is_peak']
        X['poai_tmp_inter_sq'] = X['poai_tmp_inter'] ** 2
        X['poai_month_inter'] = poai * X['month_num']
        X['poai_trend_inter'] = poai * X['trend_progress']
        X['poai_trend_inter_sq'] = X['poai_trend_inter'] ** 2

        # ── 季节 ──
        X['is_spring'] = X['month_num'].isin([3, 4, 5]).astype(int)
        X['is_summer'] = X['month_num'].isin([7, 8]).astype(int)
        X['spring_tmp_inter'] = X['is_spring'] * t
        X['summer_tmp_inter'] = X['is_summer'] * t

        # 去年同月节假日对比（捕捉节假日位移对负荷的年间差异）
        def _lag12_holiday(m_str):
            prev = (pd.to_datetime(m_str) - pd.DateOffset(years=1)).strftime('%Y-%m')
            return (
                HolidayHelper.is_cny_month(prev),
                HolidayHelper.get_cny_holiday_ratio(prev) + HolidayHelper.get_nd_holiday_ratio(prev),
            )

        lag_map = {m: _lag12_holiday(m) for m in unique_months}
        X['lag12_is_cny'] = m_col.map(lambda x: lag_map[x][0])
        X['lag12_holiday_ratio'] = m_col.map(lambda x: lag_map[x][1])
        X['cny_diff_lag12'] = X['is_cny_month'] - X['lag12_is_cny']
        X['nd_diff_lag12'] = X['nd_holiday_ratio'] - m_col.map(
            lambda x: HolidayHelper.get_nd_holiday_ratio(
                (pd.to_datetime(x) - pd.DateOffset(years=1)).strftime('%Y-%m')
            )
        )

        return X.fillna(0)

    # 双模型（稳定时段 + 白昼时段）

    def train(self, train_df, target_col):
        """
        双模型训练:
        """
        X_all = self._add_features(train_df)
        self._validate_features(X_all)
        y = train_df[target_col]

        is_solar = X_all['period'].isin(self._SOLAR_PERIODS)

        self.model = self._build_xgb()
        self.model.fit(
            X_all[~is_solar][self.FEATURES], y[~is_solar],
            sample_weight=self._calc_weights(X_all[~is_solar]),
        )

        self._model_solar = self._build_xgb(self.params_solar)
        self._model_solar.fit(
            X_all[is_solar][self.FEATURES], y[is_solar],
            sample_weight=self._calc_weights(X_all[is_solar]),
        )

    def predict(self, pred_input):
        """
        双模型推理后拼接
        """
        X_all = self._add_features(pred_input)
        self._validate_features(X_all)
        is_solar = X_all['period'].isin(self._SOLAR_PERIODS).values

        preds = np.zeros(len(X_all))
        if any(~is_solar):
            preds[~is_solar] = self.model.predict(X_all[~is_solar][self.FEATURES])
        if any(is_solar):
            preds[is_solar] = self._model_solar.predict(X_all[is_solar][self.FEATURES])

        return np.clip(np.nan_to_num(preds, nan=0.0), 0, None)

    def _calc_weights(self, X_all):
        """
        样本权重:
        冷/热月份（7/8/1/12）权重 × 1.5
        春节月 × 10，春节前后 30 天 × 2
        """
        weights = np.ones(len(X_all))

        month_val = pd.to_datetime(X_all['month']).dt.month.values
        weights[np.isin(month_val, [7, 8, 1, 12])] *= 1.5
        weights = np.where(X_all['is_cny_month'].values == 1, weights * 10.0, weights)
        weights = np.where(X_all['abs_days_to_cny'].values <= 30, weights * 2.0, weights)

        return np.clip(weights, 0.5, 30.0)
