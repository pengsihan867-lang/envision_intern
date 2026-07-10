import numpy as np
import pandas as pd
from loguru import logger
from edp_db_operator import EdpDatabaseOperator
from dateutil.relativedelta import relativedelta
from utils import log_execution_time


class LoadData(object):

    def __init__(self, target, forecast_type, end_date, train_len, data_granularity=1):
        """
        :param target: 预测目标 demand,transmit,local,etc
        :param forecast_type: 预测类型,支持每天96点（moment）,日均（day）,月均（month）
        :param end_date: 训练数据截止日期
        :param train_len:  训练天数
        :param data_granularity: 每个预测周期的颗粒度
        """
        self.use_db = False
        self.local_path = 'data/shandong_gongxu.csv'
        self.site_name = '张家产风电场'
        self.forecast_type = forecast_type  # 预测周期
        self.data_granularity = data_granularity  # 一个周期内的预测点个数
        self.target = target

        '电网在d日发布d+1日前，因此减去一天'
        self.end_date = end_date - pd.Timedelta('1d')
        self.train_len = train_len
        self.start_date = self.end_date - pd.Timedelta(f'{self.train_len}d')

    def get_publish_data(self, start_date=None):
        """
        获取电网发布数据
        :param start_date: 起始发布日期
        :return:
        """
        if self.use_db:  # 数据库读取
            try:
                edp_db = EdpDatabaseOperator()
                gongxu = edp_db.get_shandong_publish_data(self.start_date, self.site_name)
                edp_db.close_conn()
                logger.info('EDP数据库读取完成！')
            except:
                gongxu = None
                logger.info('EDP数据库读取失败！')
        else:  # 本地读取
            gongxu = pd.read_csv(self.local_path, parse_dates=['timestamp', '发布时间'])
            if start_date is not None:
                gongxu = gongxu.loc[gongxu['发布时间'] >= self.start_date]

        return gongxu

    def get_date_publish(self, publish_date):
        """
        获取最近的发布数据,用于API输入测试
        :param publish_date: 数据发布发布日期
        :return:
        """
        publish_data = self.get_publish_data(start_date=publish_date)
        rename_dict = {'直调负荷': 'demand', '地方电厂发电总加': 'local', '联络线受电负荷': 'transmit',
                       '试验机组总加': 'test_unit', '自备机组总加': 'standby_unit',
                       '风电总加': 'wind', '光伏总加': 'solar', '发布时间': 'publish_time'}
        publish_data = publish_data.rename(columns=rename_dict)
        '筛选输入数据'
        # 山东预测日前负荷
        date_publish = publish_data.loc[(publish_data['publish_time'] == publish_date) &
                                        (publish_data['timestamp'] > publish_date)].copy()
        date_publish['date'] = date_publish['timestamp'].dt.date

        '时间颗粒度更改，目前支持每天96点/每日'
        if self.forecast_type != 'moment':
            date_publish = date_publish.groupby('date').mean()
            date_publish = date_publish.reset_index().rename(columns={'date': 'timestamp'})
            date_publish['timestamp'] = pd.to_datetime(date_publish['timestamp'])
        else:
            date_publish = date_publish.drop(columns=['publish_time'])

        return date_publish

    def load_publish_data(self, save_path=None):
        """
        将电网原始发布数据处理为出清前/实时,同时改变训练数据颗粒度
        :param save_path: 保存路径
        :return:
        """
        publish_data = self.get_publish_data(self.start_date)
        # 更换列名
        rename_dict = {'直调负荷': 'demand', '地方电厂发电总加': 'local', '联络线受电负荷': 'transmit',
                       '试验机组总加': 'test_unit', '自备机组总加': 'standby_unit',
                       '风电总加': 'wind', '光伏总加': 'solar', '发布时间': 'publish_time'}
        publish_data = publish_data.rename(columns=rename_dict)

        '筛选发布时间,定义数据类型'
        if self.start_date is not None:
            publish_data = publish_data.loc[(publish_data['publish_time'] >= self.start_date) &
                                            (publish_data['publish_time'] <= self.end_date)]

        publish_data['date'] = publish_data['timestamp'].dt.date
        publish_data['data_type'] = publish_data.apply(lambda x: (x['date'] - x['publish_time'].date()).days, axis=1)
        save_cols = ['timestamp', 'demand', 'transmit', 'local', 'wind', 'solar', 'test_unit', 'standby_unit']

        # '增加竞价空间'
        # publish_data['renew'] = publish_data['wind'] - publish_data['solar']
        # publish_data['space'] = publish_data['demand'] - publish_data['transmit'] - publish_data['renew']
        # save_cols += ['renew', 'space']

        '出清后和出清前,出清后为真值'  # 山东实时为真值
        df1 = publish_data.loc[publish_data['data_type'] == -1, save_cols].reset_index(drop=True)
        df2 = publish_data.loc[publish_data['data_type'] == 1, save_cols].reset_index(drop=True)
        merge_df = pd.merge(df1, df2, on='timestamp', suffixes=['_true', '_pred'], how='outer')
        merge_df = merge_df.sort_values('timestamp')

        '时间颗粒度更改，目前支持每天96点/每日/每月'
        if self.forecast_type == 'day':
            merge_df[self.forecast_type] = merge_df['timestamp'].dt.date
            merge_df = merge_df.groupby(self.forecast_type).mean()
            merge_df = merge_df.reset_index().rename(columns={self.forecast_type: 'timestamp'})
            merge_df['timestamp'] = pd.to_datetime(merge_df['timestamp'])
        elif self.forecast_type == 'month':
            merge_df[self.forecast_type] = merge_df['timestamp'].dt.month
            merge_df = merge_df.groupby(self.forecast_type).mean()
            merge_df = merge_df.reset_index().rename(columns={self.forecast_type: 'timestamp'})
            year = df1['timestamp'].dt.year.min()
            month = df1['timestamp'].dt.month.min()
            start_date = pd.to_datetime(f'{year}-{month}-01')
            merge_df['timestamp'] = pd.date_range(start_date, freq='M', periods=len(merge_df))

        '保存数据'
        if save_path is not None:
            merge_df.to_csv(save_path, index=False, encoding='utf-8-sig')

        return merge_df

    def create_train_data(self, training=True):
        """
        创建训练指定颗粒度数据/预测
        :return:
        """
        train_data = self.load_publish_data()
        '对于山东负荷,出清前缺失的部分用实时替代'
        cond = (train_data['timestamp'] < pd.to_datetime('2021-12-01'))
        train_data.loc[cond, f'{self.target}_pred'] = train_data.loc[cond, f'{self.target}_true'].values
        '移除日均值为0的日期'
        if self.target != 'solar':
            cond1 = (train_data[f'{self.target}_pred'] == 0)
            train_data = train_data.drop(train_data[cond1].index)

        '预测目标为采用D+1输入预测D+2负荷'
        train_data['input'] = train_data[f'{self.target}_pred'].shift(self.data_granularity * 1)
        train_data['feat'] = train_data['input']
        train_data['target'] = train_data[f'{self.target}_pred']

        '是否训练'
        if training:
            train_data = train_data[['timestamp', 'input', 'feat', 'target']]
        else:
            '增加最后一行输入'
            last_row = train_data.iloc[-1:, ].copy()
            last_row['timestamp'] += pd.Timedelta('1d')
            last_row['input'] = last_row['target']
            last_row['feat'] = last_row['target']

            train_data = pd.concat([train_data, last_row], ignore_index=True)
            train_data = train_data[['timestamp', 'input', 'feat']]

            '日期设置'
            train_end = self.end_date + pd.Timedelta('1d')
            train_data = train_data.loc[train_data['timestamp'].dt.date <= train_end]

        '保存指定项'
        train_data = train_data.dropna()

        return train_data


class LoadTypicalData(LoadData):

    def create_typical_data(self):
        """
        获取每月典型曲线
        :return:
        """
        data_src = self.load_publish_data()
        '对于山东负荷,出清前缺失的部分用实时替代'
        cond = (data_src['timestamp'] < pd.to_datetime('2021-12-02'))
        data_src.loc[cond, f'{self.target}_pred'] = data_src.loc[cond, f'{self.target}_true'].values

        '移除日均值为0的日期'
        if self.target != 'solar':
            cond1 = (data_src[f'{self.target}_pred'] == 0)
            data_src = data_src.drop(data_src[cond1].index)
        data_src = data_src[['timestamp', f'{self.target}_pred']]

        '加上时间戳'
        use_df = data_src.copy()
        use_df['month'] = use_df['timestamp'].dt.strftime('%Y-%m')
        use_df['date'] = use_df['timestamp'].dt.date
        use_df['period'] = use_df['timestamp'].apply(lambda x: x.hour * 4 + x.minute // 15)

        '加上节假日'
        # use_df['is_workday'] = use_df['timestamp'].apply(lambda x: int(is_workday(x)))
        # use_df['holiday_name'] = use_df['timestamp'].apply(lambda x: calendar.get_holiday_detail(x)[1]).fillna(0)
        # use_df.loc[(use_df['holiday_name'] != 0) & (use_df['is_workday'] == 1), 'holiday_name'] = 0

        '每个月前15天曲线作为输入'
        use_df['day'] = use_df['timestamp'].dt.day
        use_df[f'{self.target}_input'] = use_df[f'{self.target}_pred'].values
        '除预测月外,其他月均只保留15天'
        last_month = pd.to_datetime(use_df['month'].iloc[-1])
        use_df.loc[((use_df['day'] >= 16) & (use_df['date'] < last_month)), f'{self.target}_input'] = np.nan
        use_df = use_df.drop(columns=['day'])

        '当月天数少于15天将目标值置为空'
        for month, group in use_df.groupby('month'):
            year = int(month[:4])
            month_date = group['date'].unique()
            if len(month_date) < 12:
                # use_df = use_df.drop(group.index)
                use_df.loc[use_df['month'] == month, f'{self.target}_pred'] = np.nan
            '前半月天数少于10天将预测输入值置为空'
            this_month = month_date[0].strftime('%Y-%m')
            half_month = pd.to_datetime(f'{this_month}-16')
            half_month_len = len(month_date[month_date < half_month])
            if (year < 2022) & (half_month_len < 10):
                use_df.loc[use_df['month'] == month, f'{self.target}_input'] = np.nan

        '月典型曲线'
        typical_df = use_df.groupby(['month', 'period']).mean().reset_index()
        typical_df = typical_df.sort_values(by=['month', 'period'])

        return typical_df

    @log_execution_time
    def create_typical_train_data(self, training=True):
        """
        创建典型曲线训练数据,山东预测出清前
        :param training:
        :return:
        """
        train_df = self.create_typical_data()
        train_df = train_df.rename(columns={'month': 'timestamp'})

        '默认预测下个月'
        train_df['timestamp'] = pd.to_datetime(train_df['timestamp'])
        train_df['input'] = train_df[f'{self.target}_input'].shift(96)
        train_df['feat'] = train_df['input'].values
        train_df['target'] = train_df[f'{self.target}_pred']

        '是否训练'
        if training:
            train_data = train_df[['timestamp', 'period', 'input', 'feat', 'target']]
        else:
            '增加最后一行输入,时间颗粒度为月'
            last_row = train_df.iloc[-96:, ].copy()
            last_row['timestamp'] = last_row['timestamp'].apply(lambda x: x + relativedelta(months=1))
            last_row['input'] = last_row[f'{self.target}_input']
            last_row['feat'] = last_row[f'{self.target}_input']
            last_row['target'] = last_row[f'{self.target}_input']

            train_data = pd.concat([train_df, last_row], ignore_index=True)
            train_data = train_data[['timestamp', 'period', 'input', 'feat', 'target']]

        '保存指定项'
        # train_data = train_data.dropna()

        return train_data
