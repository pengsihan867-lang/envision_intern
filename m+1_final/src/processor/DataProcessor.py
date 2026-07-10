import pandas as pd
import numpy as np
from loguru import logger
from datetime import datetime
from dateutil.relativedelta import relativedelta


class DataProcessor:
    """
    数据处理器：接收外部 DataFrame，聚合为月典型曲线（96 点/月）。
    不直接读 CSV，所有数据通过构造函数注入。

    Args:
        config:     完整配置字典
        weather_df: 气象原始 DataFrame（15min 分辨率）
        load_df:    负荷/电价原始 DataFrame（15min 分辨率）
    """

    def __init__(self, config, weather_df, load_df):
        self.config = config
        self.cutoff_day = config['business_params']['feature_days_cutoff']

        fc = config.get('feature_columns', {})
        self._col_ws = fc.get('wind_speed', 'ENS_AVG.WS')
        self._col_temp = fc.get('temperature', 'ENS_AVG.TMP')
        self._col_poai = fc.get('solar_irradiance', 'ENS_AVG.poai')

        self._weather_raw = self._parse_raw(weather_df)
        self._load_raw = self._parse_raw(load_df)
        self._cache = {}

    def _parse_raw(self, df):
        """
        解析时间列，附加 month / period / day 辅助列，
        按 config.features 声明的列做过滤保留。
        """
        df = df.copy()
        t_col = df.columns[0]
        df[t_col] = pd.to_datetime(df[t_col])
        df['month'] = df[t_col].dt.strftime('%Y-%m')
        df['period'] = df[t_col].dt.hour * 4 + df[t_col].dt.minute // 15
        df['day'] = df[t_col].dt.day

        cols_to_keep = set(
            self.config['features']['load_raw']
            + self.config['features']['weather_raw']
            + ['month', 'day', 'period']
        )
        return df[[c for c in df.columns if c in cols_to_keep]]

    def process_m1_data(self, file_type='load', feature_mode=True):
        """
        聚合原始数据为月典型曲线（groupby month+period 取 mean）。

        Args:
            file_type:    'weather' 或 'load'
            feature_mode: True → 仅取前 cutoff_day 天（半月数据），False → 全月

        Returns:
            DataFrame 含 month, period 及各数值列的月典型值
        """
        cache_key = (file_type, feature_mode)
        if cache_key in self._cache:
            return self._cache[cache_key].copy()

        df = self._weather_raw.copy() if file_type == 'weather' else self._load_raw.copy()

        if feature_mode:
            df = df[df['day'] <= self.cutoff_day]

        # 原始粒度预计算非线性量（先算再聚合，避免 Jensen 不等式偏差）
        if self._col_ws in df.columns:
            df['_ws_sq'] = df[self._col_ws] ** 2
            df['_ws_cubed'] = df[self._col_ws] ** 3
        if self._col_poai in df.columns:
            df['_poai_sq'] = df[self._col_poai] ** 2

        numeric_cols = df.select_dtypes(include=['number']).columns.drop(
            ['day', 'period'], errors='ignore'
        )
        typical = df.groupby(['month', 'period'])[numeric_cols].mean().reset_index()

        name_map = {
            '_ws_sq': 'ws_sq_mean',
            '_ws_cubed': 'ws_cubed_mean',
            '_poai_sq': 'poai_sq_mean',
        }
        typical.rename(columns=name_map, inplace=True)

        # 追加 max/std 统计（从原始 15min 数据按 month+period 聚合）
        extra_agg = {}
        if self._col_ws in df.columns:
            extra_agg[self._col_ws] = ['max', 'std']
        if self._col_temp in df.columns:
            extra_agg[self._col_temp] = ['max', 'std']
        if extra_agg:
            extra = df.groupby(['month', 'period']).agg(extra_agg).reset_index()
            extra.columns = ['_'.join(c).strip('_') for c in extra.columns.values]
            rename_extra = {}
            if self._col_ws in df.columns:
                rename_extra[f'{self._col_ws}_max'] = 'ws_max'
                rename_extra[f'{self._col_ws}_std'] = 'ws_std'
            if self._col_temp in df.columns:
                rename_extra[f'{self._col_temp}_max'] = 'tmp_max'
                rename_extra[f'{self._col_temp}_std'] = 'tmp_std'
            extra.rename(columns=rename_extra, inplace=True)
            typical = typical.merge(extra, on=['month', 'period'])
            for col in ['ws_std', 'tmp_std']:
                if col in typical.columns:
                    typical[col] = typical[col].fillna(0)
            for col in ['ws_max', 'tmp_max']:
                mean_col = self._col_ws if 'ws' in col else self._col_temp
                if col in typical.columns and mean_col in typical.columns:
                    typical[col] = typical[col].fillna(typical[mean_col])

        result = typical.sort_values(['month', 'period'])
        self._cache[cache_key] = result
        return result.copy()


class XGBBuilder:
    """
    数据集构建器：基于 DataProcessor 产出的典型曲线，构建训练 / 预测样本。

    核心方法:
      prepare_physical_train_data(): 物理量（负荷/风电/光伏）
      build_physical_forecast_df():  物理量预测表（notebook / 脚本一行调用）
      build_price_forecast_df():     电价预测表（依赖 physical_df）
      prepare_price_train_data():    电价
    """

    def __init__(self, processor: DataProcessor):
        self.processor = processor

    def _add_lags(self, base_df, source_df, target_col, lags=(1, 12)):
        """
        通用滞后项合并: 将 source_df 中 target_col 按月偏移后 left join 到 base_df。
        lag=12 表示同比（去年同月），其余为环比。
        """
        res = base_df.copy()
        for lag in lags:
            tmp = source_df.copy()
            offset = relativedelta(years=1) if lag == 12 else relativedelta(months=lag)
            tmp['merge_month'] = tmp['month'].apply(
                lambda x: (datetime.strptime(x, '%Y-%m') + offset).strftime('%Y-%m')
            )
            res = pd.merge(
                res,
                tmp[['merge_month', 'period', target_col]].rename(
                    columns={target_col: f'lag{lag}'}
                ),
                left_on=['month', 'period'],
                right_on=['merge_month', 'period'],
                how='left',
            ).drop(columns=['merge_month'])
        return res

    def _get_train_test_split(self, full_df, target_month, target_col):
        """
        训练/预测分割:
        - 训练集: month <= prev_month，按 train_month_length 截断
        - 预测集: month == target_month
        """
        prev_month = (
            datetime.strptime(target_month, '%Y-%m') - relativedelta(months=1)
        ).strftime('%Y-%m')
        train = full_df[full_df['month'] <= prev_month]

        tml = self.processor.config['business_params'].get(
            'train_month_length', {}
        ).get(target_col, 24)
        unique_m = sorted(train['month'].unique())
        if len(unique_m) > tml:
            train = train[train['month'] >= unique_m[-tml]]

        pred = full_df[full_df['month'] == target_month]
        return train, pred

    def prepare_physical_train_data(self, target_month, target_col='系统负荷'):
        """
        物理量预测数据集:
        - 气象 (weather full) + 负荷半月 lag1~3 + 负荷全月 lag12
        - inner merge 真实值列
        """
        weather = self.processor.process_m1_data(file_type='weather', feature_mode=False)
        load_half = self.processor.process_m1_data(file_type='load', feature_mode=True)
        load_full = self.processor.process_m1_data(file_type='load', feature_mode=False)

        X = self._add_lags(weather, load_half, target_col, lags=[1, 2, 3])
        X = self._add_lags(X, load_full, target_col, lags=[12])
        full = pd.merge(X, load_full[['month', 'period', target_col]], on=['month', 'period'])
        return self._get_train_test_split(full, target_month, target_col)

    def build_physical_forecast_df(
        self, config, month_list, *, weather_df=None, load_df=None
    ):
        """
        对 month_list 中每个月依次训练负荷 / 风电 / 光伏并预测，
        合并为 build_price_pred_input 所需的 DataFrame（列：month, period, 负荷预测, 风电预测, 光伏预测）。

        Args:
            weather_df, load_df: 可选。若同时传入，则用其重新构造 DataProcessor 并写回 self.processor，
                便于在调用处显式写出 physical_df 的数据血缘；须与构造 XGBBuilder 时使用的表一致。
            若均省略，则使用当前 self.processor（默认行为）。
        """
        if (weather_df is not None) ^ (load_df is not None):
            raise ValueError('weather_df 与 load_df 须同时传入或同时省略')
        if weather_df is not None:
            self.processor = DataProcessor(config, weather_df, load_df)

        from src.models.LoadFeatures import LoadForecaster
        from src.models.WindFeatures import WindForecaster
        from src.models.SolarFeatures import SolarForecaster

        targets = [
            ('系统负荷', LoadForecaster),
            ('风电预测', WindForecaster),
            ('光伏预测', SolarForecaster),
        ]
        n_periods = int(config['business_params'].get('periods_per_day', 96))

        blocks = []
        for month in month_list:
            month_preds = {}
            for target_col, ForecasterCls in targets:
                train_df, pred_df = self.prepare_physical_train_data(month, target_col)
                if pred_df.empty:
                    raise ValueError(
                        f"物理量预测集为空: month={month}, target={target_col}。"
                        "请检查：(1) 气象 DataFrame 经聚合后是否包含该月 96 个 period；"
                        "(2) 负荷表是否已用 pad_load_df_for_months 补全该月；"
                        "(3) prepare_physical_train_data 的 inner merge 是否因缺列/缺月而无行。"
                    )
                forecaster = ForecasterCls(config)
                forecaster.train(train_df, target_col)
                month_preds[target_col] = forecaster.predict(pred_df)

            blocks.append(
                pd.DataFrame(
                    {
                        'month': month,
                        'period': range(n_periods),
                        '负荷预测': month_preds['系统负荷'],
                        '风电预测': month_preds['风电预测'],
                        '光伏预测': month_preds['光伏预测'],
                    }
                )
            )

        return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()

    def prepare_price_train_data(self, target_month, target_col='实时电价'):
        """
        电价预测数据集:
        - 负荷全月 + 电价半月 lag1 + 全月 lag12
        - 补丁模型所需的「上月前 15 天均价」特征
        - 联络线外推（去年同月 × tie_line_multiplier）
        """
        load_full = self.processor.process_m1_data(file_type='load', feature_mode=False)
        load_half = self.processor.process_m1_data(file_type='load', feature_mode=True)

        X = self._add_lags(load_full, load_half, target_col, lags=[1])
        X = self._add_lags(X, load_full, target_col, lags=[12])

        patch_df = load_half.rename(columns={target_col: f'{target_col}_last_half'})
        patch_df['m'] = patch_df['month'].apply(
            lambda x: (datetime.strptime(x, '%Y-%m') + relativedelta(months=1)).strftime('%Y-%m')
        )
        X = pd.merge(
            X, patch_df[['m', 'period', f'{target_col}_last_half']],
            left_on=['month', 'period'], right_on=['m', 'period'], how='left',
        ).drop(columns=['m'])

        if target_col in X.columns:
            X = X.drop(columns=[target_col])
        full = pd.merge(X, load_full[['month', 'period', target_col]], on=['month', 'period'])
        train, pred = self._get_train_test_split(full, target_month, target_col)

        multiplier = self.processor.config['business_params'].get('tie_line_multiplier', 1.08)
        last_year = (
            datetime.strptime(target_month, '%Y-%m') - relativedelta(years=1)
        ).strftime('%Y-%m')
        ref = full[full['month'] == last_year]
        transmission = (
            ref['联络线'].values * multiplier
            if '联络线' in ref.columns and len(ref) > 0
            else None
        )
        return train, pred, transmission

    def build_price_pred_input(self, target_month, physical_df, target_col='实时电价'):
        """
        从物理量预测结果构造电价预测集输入。

        将 notebook 中的预测集构造逻辑封装于此，notebook 只需一行调用。
        输出 DataFrame 包含 _pred 后缀的预测物理量列，
        PriceForecaster.predict() 入口会自动 rename 并覆盖原列。

        Args:
            target_month: 预测目标月 'YYYY-MM'
            physical_df:  物理量预测结果（含 month, period, 负荷预测, 风电预测, 光伏预测）
            target_col:   电价列名

        Returns:
            (train_price_df, pred_price_df, price_forecaster_ready_pred)
            其中 price_forecaster_ready_pred 已包含 _pred 后缀列
        """
        train_price_df, pred_price_df, transmission = self.prepare_price_train_data(
            target_month, target_col
        )

        sub = physical_df[physical_df['month'] == target_month].sort_values('period')
        pred = pred_price_df.copy()
        pred['系统负荷_pred'] = sub['负荷预测'].values
        pred['新能源_pred'] = sub['风电预测'].values + sub['光伏预测'].values
        pred['联络线'] = transmission if transmission is not None else 0.0
        pred['竞价空间_pred'] = pred['系统负荷_pred'] - pred['新能源_pred'] - pred['联络线']

        return train_price_df, pred

    def build_price_forecast_df(self, config, month_list, physical_df, target_col='实时电价'):
        """
        对 month_list 中每个月：build_price_pred_input → PriceForecaster 训练 / 预测，
        合并为含 month, period, 实时电价预测 的 DataFrame（与原先 notebook 循环一致）。
        """
        from src.models.base_forecaster import PriceForecaster

        n_periods = int(config['business_params'].get('periods_per_day', 96))
        blocks = []
        for month in month_list:
            train_price_df, pred_price_df = self.build_price_pred_input(
                month, physical_df, target_col
            )
            price_forecaster = PriceForecaster(config)
            price_forecaster.train(train_price_df, target_col)
            price_preds = price_forecaster.predict(pred_price_df)
            blocks.append(
                pd.DataFrame(
                    {
                        'month': month,
                        'period': range(n_periods),
                        '实时电价预测': price_preds,
                    }
                )
            )

        return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
