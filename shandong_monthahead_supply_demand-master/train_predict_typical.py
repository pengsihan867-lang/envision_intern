import time
import numpy as np
import pandas as pd
from loguru import logger
from dateutil.relativedelta import relativedelta

from load_data import LoadTypicalData
from models.xgb_typical import optimize_xgb, load_model, save_model, xgb_predict
from feature_engineering import typical_demand_fe, typical_transmit_fe
from utils import log_execution_time

# from utils import my_plot_importance
from evaluation import long_term_evaluation


class XGBTypicalForecast(object):

    def __init__(self, target, forecast_type, train_len, model_path, data_granularity):
        """
        :param target: 预测目标 demand,transmit,local,etc
        :param forecast_type: 预测类型,支持每天96点（moment）,日均（day）,月均（month）
        :param train_len:  训练天数
        :param model_path: 模型保存路径
        :param data_granularity: 每个预测周期的颗粒度
        """
        self.target = target
        self.forecast_type = forecast_type
        self.train_len = train_len
        self.model_path = model_path
        self.history_data_path = f'data/{target}_history_data.csv'
        self.time_period = data_granularity
        # 设置固定的输入、预测目标、特征列
        self.time_col = 'timestamp'
        self.input_col = 'input'
        self.feat_col = 'feat'
        self.target_col = 'target'

    def train(self, train_end, save_data=False):
        """
        :param train_end: 训练数据截止日期
        :param save_data: 是否保存历史训练数据
        :return: 训练完成的模型
        """
        # 获取数据
        data_src = LoadTypicalData(self.target, self.forecast_type, train_end, self.train_len, self.time_period)
        train_data = data_src.create_typical_train_data().dropna()

        # 保存训练数据
        if save_data:
            train_data.to_csv(self.history_data_path, index=False, encoding='utf-8-sig')

        # 特征工程
        if self.target == 'transmit':
            train_df, feats = typical_transmit_fe(train_data, self.feat_col, self.time_col)
        else:
            train_df, feats = typical_demand_fe(train_data, self.feat_col, self.time_col)

        feats = self.input_col + feats if isinstance(self.input_col, list) else [self.input_col] + feats

        # 模型训练
        x_train = train_df[feats]
        y_train = train_df[self.target_col]
        model = optimize_xgb(x_train, y_train)

        # 保存特征重要性图
        # my_plot_importance(model, 'figures/model_importance.png')

        # 模型保存
        if self.model_path is None:
            self.model_path = f'weights/{self.target}_predict.pkl'
        save_model(model, self.model_path)

        # logger.info('模型训练完成！')

        return model

    def predict(self, pred_start, pred_len=1, use_today=None):
        """
        直接预测指定长度数据
        :param pred_start: 预测起始日期
        :param pred_len: 单次预测长度
        :param use_today: 是否使用当天的发布数据
        :return: 预测结果（dataframe）
        """
        # 获取数据
        data_src = LoadTypicalData(self.target, self.forecast_type, pred_start, self.train_len, self.time_period)
        input_data = data_src.create_typical_train_data(training=False)

        # 载入模型
        model = load_model(self.model_path)

        # 特征工程
        if self.target == 'transmit':
            input_df, feats = typical_transmit_fe(input_data, self.feat_col, self.time_col)
        else:
            input_df, feats = typical_demand_fe(input_data, self.feat_col, self.time_col)

        feats = self.input_col + feats if isinstance(self.input_col, list) else [self.input_col] + feats
        x_test = input_df
        model_input = x_test[feats].iloc[-pred_len:, :]

        # 预测
        results = xgb_predict(model, model_input)

        # 结果转为df
        curr_month = pd.to_datetime(pred_start.strftime('%Y-%m'))
        pred_month = curr_month + relativedelta(months=1)
        time_freq = f'{24 * 60 * 60 // self.time_period}s'
        pred_dates = pd.date_range(pred_month, periods=pred_len, freq=time_freq)

        result_df = pd.DataFrame(pred_dates, columns=['timestamp'])
        result_df[f'{self.target}_pred'] = results
        result_df['forecast_time'] = pred_start

        '根据统计在6月和7月进行负荷形态切换'
        if (curr_month.month == 6) or (curr_month.month == 7):
            '采用历史同月典型曲线进行处理'
            last_year = pd.to_datetime(f'{pred_start.year - 1}-{pred_start.month + 1}')
            history_curve = input_data.loc[input_data['timestamp'] == last_year, 'target'].values
            pred_mean, history_mean = np.mean(results), np.mean(history_curve)
            result_df[f'{self.target}_pred'] = (pred_mean / history_mean) * history_curve
        else:
            '采用M月已有数据的负荷形态'
            history_curve = model_input['input'].values
            pred_mean, history_mean = np.mean(results), np.mean(history_curve)
            result_df[f'{self.target}_pred'] = (pred_mean / history_mean) * history_curve

        logger.info('模型预测完成！')

        return result_df

    def train_predict(self, pred_start, pred_end, train_freq, pred_len):
        """
        模型评估（按指定周期训练、预测并评估）
        :param pred_start: 预测起始日期
        :param pred_end: 预测结束日期
        :param train_freq: 训练频率
        :param pred_len: 每天的预测长度
        :return:
        """
        data_src = LoadTypicalData(self.target, self.forecast_type,
                                   pred_end + pd.Timedelta('130d'), self.train_len + 300)
        true_df = data_src.create_typical_train_data()
        true_df = true_df.rename(columns={'target': f'{self.target}_true'})
        true_df['timestamp'] += true_df['period'] * pd.Timedelta('15min')

        '获取日期间的所有评估月'
        all_dates = pd.date_range(pred_start, pred_end, freq='1d')
        all_dates = all_dates.strftime('%Y-%m').drop_duplicates()
        pred_months = pd.to_datetime(all_dates)

        pred_df = pd.DataFrame()
        for i, pred_month in enumerate(pred_months):
            for days in [14]:  # , 19, 24, 29
                '定义训练和预测时间'
                train_end = pred_month + relativedelta(days=days)   # 训练至当前月
                pred_date = pred_month + relativedelta(days=days)  # 预测用15号前的数据
                '训练部分'
                if train_freq > 0 and i % train_freq == 0:
                    self.train(train_end=train_end)
                '预测部分'
                daily_pred_df = self.predict(pred_date, pred_len=pred_len)
                pred_df = pd.concat([pred_df, daily_pred_df], ignore_index=True)

        # 评估部分
        result_path = f'results/xgb_typical/{self.target}_true_pred_update.csv'
        metric_path = f'results/xgb_typical/{self.target}_metric_update.csv'
        long_term_evaluation(pred_df, true_df, eval_col=self.target, save_path=[result_path, metric_path])

        logger.info('模型评估完成！')

        return pred_df

    @log_execution_time
    def monthahead_typical_predict(self, pred_start=None):
        """
        预测M+1典型曲线
        :param pred_start: 预测起始时间
        :return:
        """
        '确定预测时间'
        if pred_start is None:
            pred_start = pd.to_datetime(time.strftime('%Y-%m-%d'))
        # next_month = pred_start + relativedelta(months=1)
        # pred_month = pd.to_datetime(next_month.strftime('%Y-%m')) + pd.Timedelta('15d')

        '预测下个月典型曲线'
        pred_df = self.predict(pred_start, pred_len=96)
        pred_df[f'{self.target}_pred'] = pred_df[f'{self.target}_pred'].astype('float').round(2)
        pred_df = pred_df[['timestamp', 'forecast_time', f'{self.target}_pred']]

        return pred_df

