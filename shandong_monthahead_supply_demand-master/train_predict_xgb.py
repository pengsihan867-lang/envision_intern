import time
import numpy as np
import pandas as pd
from loguru import logger
from dateutil.relativedelta import relativedelta

from load_data import LoadData
from models.xgb_avg import optimize_xgb, load_model, save_model, xgb_predict
from feature_engineering import demand_fe
from utils import log_execution_time
# from utils import my_plot_importance
from evaluation import evaluation


class XGBLoadForecast(object):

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
        data_src = LoadData(self.target, self.forecast_type, train_end, self.train_len, self.time_period)
        train_data = data_src.create_train_data()

        # 保存训练数据
        if save_data:
            train_data.to_csv(self.history_data_path, index=False, encoding='utf-8-sig')

        # 特征工程
        train_df, feats = demand_fe(train_data, self.feat_col, self.time_col)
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

    # def predict(self, pred_start, pred_len=1, use_today=None):
    #     """
    #     直接预测指定长度数据
    #     :param pred_start: 预测起始日期
    #     :param pred_len: 单次预测长度
    #     :param use_today: 是否使用当天的发布数据
    #     :return: 预测结果（dataframe）
    #     """
    #     # 获取数据
    #     data_src = LoadData(self.target, self.forecast_type, pred_start, self.train_len, self.time_period)
    #     input_data = data_src.create_train_data(training=False)
    #
    #     if use_today is not None:
    #         '拼接最新数据'
    #         api_input = data_src.get_date_publish(pred_start)
    #         api_input = api_input[[self.time_col, self.target]].rename(columns={self.target: self.target_col})
    #         input_data = pd.concat([input_data, api_input], ignore_index=True)
    #         input_data[self.input_col] = input_data[self.target_col]
    #         input_data[self.feat_col] = input_data[self.target_col]
    #
    #     # 载入模型
    #     model = load_model(self.model_path)
    #
    #     # 特征工程
    #     input_df, feats = demand_fe(input_data, self.feat_col, self.time_col)
    #
    #     feats = self.input_col + feats if isinstance(self.input_col, list) else [self.input_col] + feats
    #     x_test = input_df
    #     model_input = x_test[feats].iloc[-pred_len:, :]
    #
    #     # 预测
    #     results = xgb_predict(model, model_input)
    #
    #     # 结果转为df
    #     if use_today is not None:
    #         res_start_date = input_data[self.time_col].dt.date.max() + pd.Timedelta('1d')
    #     else:
    #         res_start_date = pred_start
    #     time_freq = f'{24 * 60 * 60 // self.time_period}s'
    #     pred_dates = pd.date_range(res_start_date, periods=pred_len, freq=time_freq)
    #     result_df = pd.DataFrame(pred_dates, columns=['timestamp'])
    #     result_df[f'{self.target}_pred'] = results
    #     result_df['forecast_time'] = pred_start - pd.Timedelta('2d')
    #
    #     # logger.info('模型预测完成！')
    #
    #     return result_df

    def iterative_predict(self, pred_start, pred_len=1, use_today=None):
        """
        每天迭代预测指定长度数据
        :param pred_start: 预测起始日期
        :param pred_len: 单次预测长度
        :param use_today: 是否使用当天的发布数据
        :return: 预测结果（dataframe）
        """
        # 获取数据
        data_src = LoadData(self.target, self.forecast_type, pred_start, self.train_len, self.time_period)
        input_data = data_src.create_train_data(training=False)

        if use_today is not None:
            '拼接最新数据'
            api_input = data_src.get_date_publish(pred_start)
            api_input = api_input[[self.time_col, self.target]].rename(columns={self.target: self.target_col})
            input_data = pd.concat([input_data, api_input], ignore_index=True)
            input_data[self.input_col] = input_data[self.target_col]
            input_data[self.feat_col] = input_data[self.target_col]

        # 载入模型
        model = load_model(self.model_path)

        # 设置历史数据
        cache_data = input_data.copy()
        results = []

        for i in range(pred_len // self.time_period):
            # 特征工程
            test_df, feats = demand_fe(cache_data, self.feat_col, self.time_col, use_len=30 * self.time_period)
            feats = self.input_col + feats if isinstance(self.input_col, list) else [self.input_col] + feats

            # 模型预测
            x_test = test_df[feats]
            model_input = x_test.iloc[-1 * self.time_period:, :]
            preds = xgb_predict(model, model_input)

            # 迭代中间量[timestamp, input, feat, target]
            today_pred = cache_data.iloc[-1 * self.time_period:, :].copy()  # 默认数据颗粒度为1
            today_pred[self.time_col] += pd.Timedelta('1d')
            for col in [self.input_col, self.feat_col]:
                today_pred[col] = preds
            cache_data = pd.concat([cache_data, today_pred], ignore_index=True)
            cache_data = cache_data.iloc[self.time_period:, :]

            # 迭代结果
            results = preds if i == 0 else np.concatenate((results, preds), axis=0)

        # 结果转为df
        if use_today is not None:
            res_start_date = input_data[self.time_col].dt.date.max() + pd.Timedelta('1d')
        else:
            res_start_date = pred_start
        time_freq = f'{24 * 60 * 60 // self.time_period}s'
        pred_dates = pd.date_range(res_start_date, periods=pred_len, freq=time_freq)
        result_df = pd.DataFrame(pred_dates, columns=['timestamp'])
        result_df[f'{self.target}_pred'] = results
        result_df['forecast_time'] = pred_start

        # logger.info('模型迭代预测完成！')

        return result_df

    def train_predict(self, pred_start, pred_end, train_freq, pred_len, update_15=False):
        """
        模型评估（按指定周期训练、预测并评估）
        :param pred_start: 预测起始日期
        :param pred_end: 预测结束日期
        :param train_freq: 训练频率
        :param pred_len: 每天的预测长度
        :return:
        """
        data_src = LoadData(self.target, self.forecast_type,
                            pred_end + pd.Timedelta('45d'), self.train_len + 120, self.time_period)
        true_df = data_src.create_train_data()
        true_df = true_df.rename(columns={'target': f'{self.target}_true'})

        pred_dates = pd.date_range(pred_start, pred_end, freq='1d')
        pred_df = pd.DataFrame()
        eval_list = ['D+0']

        '每月15号8点前更新'
        if update_15:
            pred_dates = pred_dates[pred_dates.day == 15]

        for i, pred_date in enumerate(pred_dates):
            '训练部分'
            if train_freq > 0 and i % train_freq == 0:
                self.train(train_end=(pred_date - pd.Timedelta('1d')))  # 训练至预测前一日
            '预测部分'
            daily_pred_df = self.iterative_predict(pred_date, pred_len=pred_len)
            pred_df = pd.concat([pred_df, daily_pred_df], ignore_index=True)
            '每日评估'
            evaluation(daily_pred_df, true_df, eval_col=self.target, eval_list=eval_list)

        # MAPE评估
        true_pred_path = f'results/xgb/{self.target}_true_pred.csv'
        demand_mape_path = f'results/xgb/{self.target}_metric.csv'
        evaluation(pred_df, true_df, self.target, eval_list, save_path=[true_pred_path, demand_mape_path])

        logger.info('模型评估完成！')

        return pred_df

    @log_execution_time
    def monthahead_predict(self, pred_start=None):
        """
        预测M+1月均值
        :param pred_start: 预测起始时间
        :return:
        """
        '确定预测时间'
        if pred_start is None:
            pred_start = pd.to_datetime(time.strftime('%Y-%m-%d'))
        next_month = pred_start + relativedelta(months=1)
        pred_month = pd.to_datetime(next_month.strftime('%Y-%m'))

        '预测未来D+62天数据并筛选下个月数据'
        pred_df = self.iterative_predict(pred_start, pred_len=62)
        pred_df = pred_df.loc[(pred_df['timestamp'] >= next_month) &
                              (pred_df['timestamp'] < next_month + relativedelta(months=1))]

        '打印相关输入'
        month_avg_pred = round(float(pred_df[f'{self.target}_pred'].mean()), 2)
        '储存预测结果'
        res_dict = {'pred_month': pred_month, 'forecast_time': pred_start, f'{self.target}_pred': month_avg_pred}
        res_df = pd.DataFrame([res_dict])

        return res_df
