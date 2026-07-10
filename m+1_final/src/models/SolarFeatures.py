import pandas as pd
import numpy as np
from .base_forecaster import BaseForecaster


class SolarForecaster(BaseForecaster):
    """
    光伏预测器：基于辐照利用率建模，通过基类完成归一化与容量外推。
    """

    def __init__(self, config):
        super().__init__(config, "xgb_solar")
        self.USE_RATIO_MODEL = True

        self.FEATURES = [
            self._col_poai, 'poai_sq_mean',
            self._col_temp,
            'poai_temp_inter',
            'poai_diff_1h',
            'period', 'month_num',
            'poai_sq', 'poai_cubed',
            'trend_progress',
            'poai_trend_inter',
            'is_daylight',
            'lag1', 'lag12',
        ]

    def _add_features(self, df):
        """
        光伏特征工程:
        辐照多项式: sq / cubed（捕捉非线性饱和效应）
        温度交互:   高温降低组件转换效率
        趋势交互:   装机增长趋势 × 辐照
        日光标记:   period 24~72 为白天有效时段
        """
        X = self._add_time_features(df.copy())
        p = X[self._col_poai]
        t = X.get(self._col_temp, pd.Series(20.0, index=X.index))

        X['poai_trend_inter'] = p * X['trend_progress']
        X['poai_temp_inter'] = p * t
        X['poai_diff_1h'] = (p - p.shift(4)).fillna(0)
        X['poai_sq'] = p ** 2
        X['poai_cubed'] = p ** 3
        if 'poai_sq_mean' not in X.columns:
            X['poai_sq_mean'] = X['poai_sq']
        X['is_daylight'] = ((X['period'] >= 24) & (X['period'] <= 72)).astype(int)

        return X.fillna(0)
