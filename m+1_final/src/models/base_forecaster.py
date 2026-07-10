import xgboost as xgb
import pandas as pd
import numpy as np
from loguru import logger
from datetime import datetime
from dateutil.relativedelta import relativedelta
from .similar_space import SimilarSpacePredictor
from src.utils import HolidayHelper, parse_month_range

class BaseForecaster:
    """
    基准预测器：定义统一的训练与预测流程。
    """

    _XGB_KEYS = {
        'n_estimators', 'learning_rate', 'max_depth', 'subsample',
        'colsample_bytree', 'reg_alpha', 'reg_lambda',
        'min_child_weight', 'gamma',
        # 'objective','quantile_alpha'
    }

    _LAG_CONFIGS = [
        ('lag1', 1, False),
        ('lag2', 2, False),
        ('lag3', 3, False),
        ('lag12', 1, True),
    ]

    _CAP_FLOOR_RATIO = 0.9
    _RECENT_CAP_MONTHS = 6
    _RATIO_CLIP_UPPER = 1.2

    def __init__(self, config, model_name):
        self.config = config
        self.model_name = model_name
        self.params = config['model_params'].get(model_name, {})
        self.model = None
        self.FEATURES = []

        self.USE_RATIO_MODEL = False
        self.capacity_proxy = None
        self._cap_map = {}

        bp = config['business_params']
        self._BASE_YEAR = bp.get('base_year', 2022)
        self._PERIODS_PER_DAY = bp.get('periods_per_day', 96)

        fc = config.get('feature_columns', {})
        self._col_temp = fc.get('temperature', 'ENS_AVG.TMP')
        self._col_ws = fc.get('wind_speed', 'ENS_AVG.WS')
        self._col_poai = fc.get('solar_irradiance', 'ENS_AVG.poai')

    # 子类钩子（由子类覆写）
    def _add_features(self, df):
        """
        特征工程入口，返回包含 FEATURES 中所有列的 DataFrame
        """
        raise NotImplementedError

    def _postprocess(self, preds, df):
        """预测后处理（默认不做任何操作）"""
        return preds

    def _get_sample_weight(self, X_train, y_train):
        """返回训练样本权重，None 表示等权"""
        return None

    def _predict_ratio(self, X_pred, X_all):
        """单模型预测（子类可覆写为多模型融合）"""
        return self.model.predict(X_pred)

    def _prepare_data(self, builder, month, target_col):
        """准备某月的 train/pred 数据（默认走物理量路径）"""
        return builder.prepare_physical_train_data(month, target_col)


    # 通用工具
    def _add_time_features(self, X):
        """所有预测器共享的时间/趋势特征"""
        dt = pd.to_datetime(X['month'])
        X['month_num'] = dt.dt.month
        X['trend_progress'] = (dt.dt.year - self._BASE_YEAR) + (X['month_num'] - 1) / 12.0
        X['period_sin'] = np.sin(2 * np.pi * X['period'] / self._PERIODS_PER_DAY)
        X['period_cos'] = np.cos(2 * np.pi * X['period'] / self._PERIODS_PER_DAY)
        return X

    def _build_xgb(self, params=None):
        """
        根据超参构建 XGBRegressor 实例
        """
        source = params or self.params
        kwargs = {k: v for k, v in source.items() if k in self._XGB_KEYS}
        kwargs.update(random_state=42, n_jobs=-1)
        return xgb.XGBRegressor(**kwargs)

    def _ensure_float_features(self, X_df):
        """
        强制将所有特征列转为 float
        """
        out = X_df.copy()
        for col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce')
        return out

    def _normalize_lag_column(self, df, col_name, month_offset, is_years=False):
        """
        滞后项归一化：历史 MW → 标幺值（除以对应月装机容量）
        """
        months = pd.to_datetime(df['month'])
        offset = pd.DateOffset(years=month_offset) if is_years else pd.DateOffset(months=month_offset)
        lag_months = (months - offset).dt.strftime('%Y-%m')
        default_cap = float(self.capacity_proxy.max())
        caps = lag_months.map(self._cap_map).fillna(default_cap).clip(lower=1.0)
        df[col_name] = df[col_name] / caps
        return df

    def _extrapolate_capacity(self, ratio_preds, X_feat, raw_lag1_max=0):
        """
        容量外推：
        1. 用近 _RECENT_CAP_MONTHS 个月装机做线性回归
        2. 外推到目标月并 clip 到合理范围
        3. 将利用率预测还原为 MW
        """
        cap_series = self.capacity_proxy

        if raw_lag1_max > 0:
            last_month = (pd.to_datetime(X_feat['month'].iloc[0])
                          - relativedelta(months=1)).strftime('%Y-%m')
            cap_series[last_month] = max(cap_series.get(last_month, 0), raw_lag1_max)
            cap_series = cap_series.sort_index().cummax()
            self.capacity_proxy = cap_series

        cap_values = np.array(cap_series.values, dtype=float)
        cap_months = pd.to_datetime(cap_series.index)
        cap_trends = (cap_months.year - self._BASE_YEAR) + (cap_months.month - 1) / 12.0
        target_trend = (
            X_feat['trend_progress'].iloc[0]
            if 'trend_progress' in X_feat.columns
            else cap_trends.max()
        )

        if len(cap_values) >= 3:
            recent_n = min(self._RECENT_CAP_MONTHS, len(cap_values))
            recent_caps = cap_values[-recent_n:]
            recent_trends = np.array(cap_trends[-recent_n:], dtype=float)
            slope = max(np.polyfit(recent_trends, recent_caps, 1)[0], 0)
            pred_cap = cap_values[-1] + slope * (target_trend - cap_trends.max())
            max_growth = self.params.get('max_capacity_growth', 1.2)
            recent_cap = float(np.mean(cap_values[-3:]))
            pred_cap = float(np.clip(
                pred_cap,
                recent_cap * self._CAP_FLOOR_RATIO,
                cap_values.max() * max_growth,
            ))
        else:
            pred_cap = float(cap_series.max())

        return ratio_preds * pred_cap

    # 训练 / 预测
    def _validate_features(self, X_all):
        """校验 _add_features 产出是否覆盖 FEATURES 声明"""
        missing = set(self.FEATURES) - set(X_all.columns)
        assert not missing, f"[{self.model_name}] _add_features 产出缺失特征列: {missing}"

    def train(self, train_df, target_col):
        """
        训练流程:
        1. 若 USE_RATIO_MODEL → 将 target 和 lag 列归一化为标幺值
        2. _add_features → 特征工程
        3. fit XGBRegressor
        """
        if self.USE_RATIO_MODEL:
            train_df = train_df.copy()
            self.capacity_proxy = (
                train_df.groupby('month')[target_col].max()
                .sort_index().cummax().clip(lower=1.0)
            )
            self._cap_map = self.capacity_proxy.to_dict()

            cap = train_df['month'].map(self._cap_map).fillna(1.0).clip(lower=1.0)
            train_df[target_col] = train_df[target_col] / cap

            for col, offset, is_year in self._LAG_CONFIGS:
                train_df = self._normalize_lag_column(train_df, col, offset, is_year)
            if 'lag12' in train_df.columns:
                train_df['lag12'] = train_df['lag12'].fillna(train_df.get('lag1', 0))

        X_all = self._add_features(train_df)
        self._validate_features(X_all)
        X_train = self._ensure_float_features(X_all[self.FEATURES])

        y_train = (
            X_all[target_col].replace([np.inf, -np.inf], 0).fillna(0)
            if self.USE_RATIO_MODEL
            else train_df[target_col]
        )

        self.model = self._build_xgb()
        sample_weight = self._get_sample_weight(X_train, y_train)
        self.model.fit(X_train, y_train, sample_weight=sample_weight)

        self._last_X_train = X_train
        self._last_y_train = y_train
        self._last_weight = sample_weight

    def predict(self, pred_input):
        """
        预测流程:
        1. 若 USE_RATIO_MODEL → lag 归一化
        2. _add_features → 特征工程
        3. model.predict → _postprocess
        4. 若 USE_RATIO_MODEL → clip + 容量外推还原 MW
        """
        if self.model is None:
            raise ValueError("模型未训练")

        raw_lag1_max = 0
        if self.USE_RATIO_MODEL:
            pred_input = pred_input.copy()
            if 'lag1' in pred_input.columns:
                raw_lag1_max = float(pred_input['lag1'].max())

            for col, offset, is_year in self._LAG_CONFIGS:
                pred_input = self._normalize_lag_column(pred_input, col, offset, is_year)
            if 'lag12' in pred_input.columns:
                pred_input['lag12'] = pred_input['lag12'].fillna(pred_input.get('lag1', 0))

        X_all = self._add_features(pred_input)
        self._validate_features(X_all)
        X_pred = self._ensure_float_features(X_all[self.FEATURES])

        preds = self._predict_ratio(X_pred, X_all)

        if self.USE_RATIO_MODEL:
            preds = np.clip(np.nan_to_num(preds, nan=0.0), 0, self._RATIO_CLIP_UPPER)
            preds = self._extrapolate_capacity(preds, X_all, raw_lag1_max)

        return self._postprocess(preds, pred_input)

    def run_period(self, builder, start_month, end_month, target_col):
        """
        滚动预测：遍历 [start_month, end_month] 每个月执行 train + predict
        """
        month_list = parse_month_range(start_month, end_month)

        all_results = []
        for month in month_list:
            try:
                train_df, pred_df = self._prepare_data(builder, month, target_col)
                self.train(train_df, target_col)
                prediction_96 = self.predict(pred_df)
                all_results.append(pd.DataFrame({
                    'month': month,
                    'period': range(self._PERIODS_PER_DAY),
                    'predicted_value': prediction_96,
                }))
            except Exception as e:
                logger.error(f"月份 {month} 预测异常: {e}")
                continue

        return pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()


class PriceForecaster(BaseForecaster):
    """
    电价预测器:
    常规月份: XGBoost 回归
    patch_months 指定月份: 收非市场供需性影响较大的省份使用相似空间方法作补丁

    predict() 入口自动将 _pred 后缀列 rename 为原列名，区分训练集和预测集
    """

    def __init__(self, config):
        super().__init__(config, "xgb_price")
        self.patch_model = SimilarSpacePredictor(config)
        self._patch_months = self.params.get('patch_months') or []

        self.FEATURES = [
            'month_num', 'hour', 'net_load_ratio', 'zero_barrier_pressure',
            'net_load_ramp', 're_ramp',
            'renewable_penetration', 'renewable_penetration_squared',
            'renewable_penetration_cubed', 'log_renewable_penetration',
            'bidding_space_ratio', 'log_bidding_space_ratio',
            'midday_re_stress', 'space_net_load_inter',
            'transitional_risk_idx', 'feb_low_support_idx',
            'holiday_type', 'solar_pressure',
            'peak_premium_idx',
            'lag1', 'lag12',
        ]

    def _add_features(self, df):
        """
        从供需物理量构造竞价空间、渗透率等非线性电价特征
        """
        X = df.copy()
        m_dt = pd.to_datetime(X['month'])
        X['month_num'] = m_dt.dt.month
        X['hour'] = X['period'] // 4

        load = X['系统负荷']
        renew = X['新能源']
        space = X['竞价空间']

        X['net_load'] = load - renew
        X['net_load_ratio'] = X['net_load'] / (load + 1e-8)
        X['zero_barrier_pressure'] = 1.0 / (X['net_load_ratio'] + 0.15) ** 2
        X['net_load_ramp'] = X['net_load'].diff(4).fillna(0)
        X['re_ramp'] = renew.diff(4).fillna(0) / (load + 1e-8)

        X['renewable_penetration'] = renew / (load + 1e-8)
        X['renewable_penetration_squared'] = X['renewable_penetration'] ** 2
        X['renewable_penetration_cubed'] = X['renewable_penetration'] ** 3
        X['log_renewable_penetration'] = np.log(X['renewable_penetration'] + 1e-8)

        X['bidding_space_ratio'] = space / (load + 1e-8)
        X['log_bidding_space_ratio'] = np.log(X['bidding_space_ratio'] + 1e-8)

        is_midday = X['hour'].isin([11, 12, 13, 14]).astype(int)
        X['midday_re_stress'] = X['renewable_penetration'] * is_midday
        X['space_net_load_inter'] = X['bidding_space_ratio'] * X['net_load_ratio']

        is_heating = X['month_num'].isin([11, 12, 1, 2, 3]).astype(int)
        X['transitional_risk_idx'] = (
            X['month_num'].isin([4, 5, 10]).astype(int)
            * (1 - is_heating)
            * X['midday_re_stress']
        )
        X['feb_low_support_idx'] = (
            (X['month_num'] == 2).astype(int) * (1.0 / (X['net_load_ratio'] + 0.2))
        )

        unique_months = X['month'].unique()
        weight_map = {m: HolidayHelper.get_price_holiday_weight(m) for m in unique_months}
        X['holiday_type'] = X['month'].map(weight_map).fillna(0).astype(int)

        X['solar_pressure'] = X['hour'].apply(
            lambda h: 1 if 10 <= h <= 15 else 0
        ) * X['renewable_penetration']

        X['peak_premium_idx'] = (
            X['hour'].isin([18, 19, 20, 21]).astype(int) * X['net_load_ratio']
        )

        return X.fillna(0)

    def _prepare_data(self, builder, month, target_col):
        train, pred, _ = builder.prepare_price_train_data(month, target_col)
        return train, pred

    def train(self, train_df, target_col):
        super().train(train_df, target_col)
        self.patch_model.train(self._add_features(train_df), target_col)

    def predict(self, pred_input):
        """
        电价预测入口:
        自动检测 _pred 后缀列确认预测集
        根据月份选择 XGBoost 或 SimilarSpace预测
        """
        df = pred_input.copy()
        rename_map = {c: c.replace('_pred', '') for c in df.columns if c.endswith('_pred')}
        if rename_map:
            conflicts = [v for v in rename_map.values() if v in df.columns]
            if conflicts:
                df = df.drop(columns=conflicts)
            df = df.rename(columns=rename_map)

        month_num = pd.to_datetime(df['month'].iloc[0]).month
        if month_num in self._patch_months:
            return self.patch_model.predict(self._add_features(df))
        return super().predict(df)
