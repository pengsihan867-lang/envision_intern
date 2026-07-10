import os
import numpy as np
import pandas as pd
from loguru import logger

from load_data import LoadData
from evaluation import evaluation, long_term_evaluation
from dateutil.relativedelta import relativedelta


class NaiveModel(object):

    def __init__(self, target, forecast_type):
        self.target = target
        self.forecast_type = forecast_type
        self.time_period = 1
        self.time_col = 'timestamp'
        '默认拉取所有数据'
        self.data_end = pd.to_datetime('2022-03-15')
        self.train_len = 10000

    def use_past_year(self, pred_start, pred_end, use_year=1):
        """
        采用上一年的同月份的数据
        :param pred_start: 预测起始日期
        :param pred_end: 预测结束
        :return: 预测结果
        """
        # 获取数据
        data_src = LoadData(self.target, self.forecast_type, self.data_end, self.train_len, self.time_period)
        train_data = data_src.create_train_data()
        train_data = train_data.rename(columns={f'target': self.target})
        # 设置日期
        pred_dates = pd.date_range(pred_start, pred_end, freq='1d')
        use_start = pred_start + relativedelta(years=-use_year)
        use_end = pred_end + relativedelta(years=-use_year)
        # 采用指定日期数据
        pred_df = pd.DataFrame(pred_dates, columns=[self.time_col])
        filter_data = train_data.loc[(train_data[self.time_col] >= use_start) &
                                     (train_data[self.time_col] <= use_end), self.target].values
        # 判断数据长度
        pred_len, filter_len = len(pred_df), len(filter_data)
        if filter_len >= pred_len:
            pred_df[self.target] = filter_data[:pred_len]
        else:
            pred_df[self.target] = np.nan
            pred_df.loc[0:filter_len - 1, self.target] = filter_data
        # 线性填充
        pred_df = pred_df.interpolate('linear').fillna(method='bfill').fillna(method='ffill')
        return pred_df

    def use_past_month(self, pred_start, pred_end, use_month=1):
        """
        采用上最近几个月的平均
        :param pred_start: 预测起始日期
        :param pred_end: 预测结束日期
        :param use_month: 设置使用最近几个月的数据
        :return: 预测结果
        """
        # 获取数据
        data_src = LoadData(self.target, self.forecast_type, self.data_end, self.train_len, self.time_period)
        train_data = data_src.create_train_data()
        train_data = train_data.rename(columns={f'target': self.target})
        # 获取预测日期
        pred_dates = pd.date_range(pred_start, pred_end, freq='1d')
        pred_len = len(pred_dates)
        # 获取最近数据
        pred_df = pd.DataFrame(pred_dates, columns=[self.time_col])
        for i in range(use_month):
            use_start = pred_start + relativedelta(months=-(i + 1))
            use_end = pred_end + relativedelta(months=-(i + 1))
            filter_data = train_data.loc[(train_data[self.time_col] >= use_start) &
                                         (train_data[self.time_col] <= use_end), self.target].values
            # 判断截断长度
            if len(filter_data) >= pred_len:
                pred_df[f'data{i}'] = filter_data[:pred_len]
            else:
                pred_df[f'data{i}'] = np.nan
                filter_len = len(filter_data)
                pred_df.loc[0:filter_len - 1, f'data{i}'] = filter_data
        # 空值填充
        pred_df = pred_df.interpolate('linear').fillna(method='bfill').fillna(method='ffill')
        # 取均值
        pred_df[self.target] = pred_df[[f'data{i}' for i in range(use_month)]].mean(axis=1).values
        pred_df = pred_df[[self.time_col, self.target]]

        return pred_df

    def use_past_days(self, pred_start, pred_end, use_day=1):
        """
        使用最近几天的数据
        :param pred_start: 预测起始日期
        :param pred_end: 预测结束
        :return: 预测结果
        """
        # 获取数据
        data_src = LoadData(self.target, self.forecast_type, self.data_end, self.train_len, self.time_period)
        train_data = data_src.create_train_data()
        train_data = train_data.rename(columns={f'target': self.target})
        # 设置日期
        time_freq = f'{24 * 60 * 60 // self.time_period}s'
        pred_dates = pd.date_range(pred_start, pred_end + pd.Timedelta('1d'), freq=time_freq, closed='left')
        # 获取最近数据
        pred_len = len(pred_dates)
        pred_df = pd.DataFrame(pred_dates, columns=[self.time_col])
        for i in range(use_day):
            '只有历史2天前的数据'
            use_start = pred_start + relativedelta(days=-(i + 2))
            use_end = pred_end + relativedelta(days=-(i + 1))
            filter_data = train_data.loc[(train_data[self.time_col] >= use_start) &
                                         (train_data[self.time_col] < use_end), self.target].values
            # 判断截断长度
            if len(filter_data) >= pred_len:
                pred_df[f'data{i}'] = filter_data[:pred_len]
            else:
                pred_df[f'data{i}'] = np.nan
                filter_len = len(filter_data)
                pred_df.loc[0:filter_len - 1, f'data{i}'] = filter_data
        # 空值填充
        pred_df = pred_df.interpolate('linear').fillna(method='bfill').fillna(method='ffill')
        # 取均值
        pred_df[self.target] = pred_df[[f'data{i}' for i in range(use_day)]].mean(axis=1).values
        pred_df = pred_df[[self.time_col, self.target]]
        return pred_df

    def pred_eval(self, pred_start, pred_end, model_type=1, eval=True):
        """
        预测并评估,预测日期左闭右闭
        :param eval:
        :param pred_start: 预测起始日期
        :param pred_end:  预测结束日期
        :param model_type: 1为过去一年的，2为过去一个月的
        :return:
        """
        # 获取数据
        data_src = LoadData(self.target, self.forecast_type, self.data_end, self.train_len, self.time_period)
        train_data = data_src.create_train_data()
        train_data = train_data.rename(columns={f'target': self.target})
        # 获取真值
        true_df = train_data.loc[(train_data[self.time_col] >= pred_start) &
                                 (train_data[self.time_col] <= pred_end), [self.time_col, self.target]]
        # 获取预测值
        if model_type == 1:
            pred_df = self.use_past_year(pred_start, pred_end, use_year=1)
        elif model_type == 2:
            pred_df = self.use_past_month(pred_start, pred_end, use_month=1)
        elif model_type == 3:
            pred_df = self.use_past_days(pred_start, pred_end, use_day=3)
        # 设置预测时间
        pred_df['month'] = pred_df[self.time_col].dt.month
        pred_df['forecast_time'] = pred_start
        for i in range(len(pred_df['month'].unique())):
            forecast_start = pred_start + relativedelta(months=i)
            forecast_end = pred_start + relativedelta(months=i + 1)
            forecast_date = forecast_start - pd.Timedelta('1d')
            pred_df.loc[(pred_df[self.time_col] >= forecast_start) &
                        (pred_df[self.time_col] < forecast_end), 'forecast_time'] = forecast_date
        # 评估模型
        true_df = true_df.rename(columns={self.target: f'{self.target}_true'})
        pred_df = pred_df.rename(columns={self.target: f'{self.target}_pred'})
        pred_df = pred_df.drop(columns=['month'])
        pred_df = pred_df.dropna()
        if eval:
            res_df, month_df = long_term_evaluation(pred_df, true_df, self.target, silent=True)
            logger.info('naive模型评估完成！')
            return res_df, month_df
        else:
            return pred_df


if __name__ == "__main__":
    '检查路径'
    res_path = f'results/use_past_year'
    if not os.path.exists(res_path):
        os.makedirs(res_path)
    # '使用去年同月'
    # targets = ['demand', 'transmit', 'renew']
    # month_metric = pd.DataFrame()
    # for target in targets:
    #     model = NaiveModel(target=target, forecast_type='day')
    #     res_df, month_df = model.pred_eval(pred_start=pd.to_datetime('2021-11-01'),
    #                                        pred_end=pd.to_datetime('2021-12-31'),
    #                                        model_type=1)
    #     res_df.to_csv(f'{res_path}/{target}_true_pred.csv', index=False, encoding='utf-8-sig')
    #     if target == targets[0]:
    #         month_metric = month_df
    #     else:
    #         month_metric = pd.merge(month_metric, month_df, on='forecast_time')
    # month_metric.to_csv(f'{res_path}/metric.csv', index=False, encoding='utf-8-sig')

    '使用最近月份'
    targets = ['demand']
    month_metric = pd.DataFrame()
    for target in targets:
        model = NaiveModel(target=target, forecast_type='day')
        res_df, month_df = model.pred_eval(pred_start=pd.to_datetime('2021-11-01'),
                                           pred_end=pd.to_datetime('2022-01-31'),
                                           model_type=1)
        res_df.to_csv(f'{res_path}/{target}_true_pred.csv', index=False, encoding='utf-8-sig')
        if target == targets[0]:
            month_metric = month_df
        else:
            month_metric = pd.merge(month_metric, month_df, on='forecast_time')
    month_metric.to_csv(f'{res_path}/metric.csv', index=False, encoding='utf-8-sig')

    pass
