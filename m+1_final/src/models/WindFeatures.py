import numpy as np
import pandas as pd
import lightgbm as lgb
from loguru import logger
from .base_forecaster import BaseForecaster


class WindForecaster(BaseForecaster):
    """
    风电预测器：基于风速物理特征 + XGBoost/LightGBM 加权融合。
    利用率归一化与容量外推由基类完成。
    """

    def __init__(self, config):
        super().__init__(config, "xgb_wind")
        self.USE_RATIO_MODEL = True

        self.FEATURES = [
            self._col_ws, self._col_temp,'ws_sq_mean', 'ws_cubed_mean', 'ws_max', 'ws_std',
            'ws_q10', 'ws_q90', 'ws_cv',
            'weibull_k', 
            'ws_rolling_mean_1h', 'ws_rolling_std_1h', 'ws_rolling_mean_3h',
            'ws_rolling_std_3h', 'ws_rolling_mean_6h', 'ws_diff_1h', 'ws_accel_1h',
            'period_sin', 'period_cos',
            'ws_period_inter', 'ws_norm_in_month', 'month_num', 'trend_progress',
            'ws_trend_inter', 'ws_solar_inter',
            'lag1', 'lag12', 'lag2', 'lag3', 'lag1_yoy_ratio',
            'ws_hist_mean', 'ws_zscore',
            'season', 'ws_season_inter',
            'is_spring_wind', 'ws_spring_inter',
            'is_summer_wind', 'ws_summer_inter',
            'is_transition', 'ws_transition_inter',
            'load_lag1', 'net_load_ratio_lag1',
        ]

    def _add_features(self, df):
        """
        风电特征工程
        """
        X = self._add_time_features(df.copy())
        v = X[self._col_ws]
        temp = X[self._col_temp].fillna(20)
        poai = X.get(self._col_poai, pd.Series(0.0, index=X.index)).fillna(0)

        # ── 月级统计 ──
        g = X.groupby('month')[self._col_ws]

        if 'ws_std' not in X.columns:
            X['ws_std'] = g.transform('std').fillna(0.1)
        if 'ws_max' not in X.columns:
            X['ws_max'] = g.transform('max')

        X['ws_q10'] = g.transform(lambda s: s.quantile(0.1))
        X['ws_q90'] = g.transform(lambda s: s.quantile(0.9))
        X['ws_hist_mean'] = g.transform('mean')
        X['ws_zscore'] = (v - X['ws_hist_mean']) / X['ws_std'].clip(lower=0.1)
        X['ws_norm_in_month'] = v / X['ws_max'].clip(lower=0.1)

        cv = X['ws_std'] / (v + 0.1)
        X['ws_cv'] = cv
        X['weibull_k'] = (cv.clip(lower=1e-3) ** (-1.086)).clip(0.5, 5.0)

        # ── 滑动窗口 & 差分 ──
        X['ws_rolling_mean_1h'] = g.transform(lambda s: s.rolling(4, min_periods=1).mean())
        X['ws_rolling_std_1h'] = g.transform(lambda s: s.rolling(4, min_periods=1).std())
        X['ws_diff_1h'] = g.transform(lambda s: s - s.shift(4))
        X['ws_rolling_mean_3h'] = g.transform(lambda s: s.rolling(12, min_periods=1).mean())
        X['ws_rolling_std_3h'] = g.transform(lambda s: s.rolling(12, min_periods=1).std())
        X['ws_rolling_mean_6h'] = g.transform(lambda s: s.rolling(24, min_periods=1).mean())
        X['ws_accel_1h'] = X['ws_diff_1h'] - X.groupby('month')['ws_diff_1h'].transform(
            lambda s: s.shift(4)
        )

        # ── 交互 & 季节 ──
        X['ws_trend_inter'] = v * X['trend_progress']
        X['ws_period_inter'] = v * X['period'] / self._PERIODS_PER_DAY
        X['ws_solar_inter'] = v * poai

        X['season'] = np.select(
            [X['month_num'].isin([12, 1, 2]),
             X['month_num'].isin([3, 4, 5]),
             X['month_num'].isin([6, 7, 8])],
            [0, 1, 2], default=3,
        ).astype(float)
        X['ws_season_inter'] = v * X['season']
        X['is_spring_wind'] = X['month_num'].isin([3, 4, 5]).astype(float)
        X['ws_spring_inter'] = v * X['is_spring_wind']
        X['is_summer_wind'] = X['month_num'].isin([6, 7, 8]).astype(float)
        X['ws_summer_inter'] = v * X['is_summer_wind']
        X['is_transition'] = X['month_num'].isin([4, 5, 10, 11]).astype(float)
        X['ws_transition_inter'] = v * X['is_transition']

        # ── 滞后项衍生 ──
        lag1 = X.get('lag1', pd.Series(0.0, index=X.index)).astype(float)
        lag12 = X.get('lag12', pd.Series(0.0, index=X.index)).astype(float)
        X['lag1_yoy_ratio'] = lag1 / (lag12.abs() + 1e-3)

        # ── 负荷代理 ──
        X['load_lag1'] = X.get('系统负荷', pd.Series(0.0, index=X.index)).fillna(0).astype(float)
        X['net_load_ratio_lag1'] = X['load_lag1'] / (
            X['load_lag1'] + lag1 * X['ws_max'].clip(lower=1) + 1e-3
        )

        return X.fillna(0)

    @staticmethod
    def _merge_lgb_params(config):
        """
        从 config 中读取 LightGBM 超参并返回
        """
        raw = (config.get('model_params') or {}).get('lgb_wind') or {}
        merged = {**raw}

        merged['n_jobs'] = int(merged['n_jobs'])
        return merged

    def train(self, train_df, target_col):
        """
        训练 XGBoost 主模型 + LightGBM 辅助模型作模型融合
        """
        super().train(train_df, target_col)

        lgb_params = self._merge_lgb_params(self.config)
        self._lgb_model = lgb.LGBMRegressor(**lgb_params)
        self._lgb_model.fit(
            self._last_X_train, self._last_y_train, sample_weight=self._last_weight
        )
    def _predict_ratio(self, X_pred, X_all):
        """
        XGBoost + LightGBM 加权融合预测
        """
        xgb_p = self.model.predict(X_pred)
        if getattr(self, '_lgb_model', None) is not None:
            w = self.params.get('ensemble_xgb_weight', 1.0)
            return w * xgb_p + (1 - w) * self._lgb_model.predict(X_pred)
        return xgb_p

    def _get_sample_weight(self, X_train, y_train):
        """
        时间衰减权重：越近的样本权重越大
        """
        n = len(X_train)
        if n <= 1:
            return np.ones(n)
        decay = self.params.get('time_decay_factor', 1.2)
        w = np.exp(np.linspace(0.0, decay, n))
        return w / w.mean()
