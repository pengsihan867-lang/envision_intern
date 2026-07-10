import pandas as pd
import numpy as np
from loguru import logger
from chinese_calendar import is_workday
import chinese_calendar as calendar
from dateutil.relativedelta import relativedelta
from utils import log_execution_time


def get_time_feature(df_data, time_col, use_high=False):
    """
    获取时间特征
    :param df_data: 输入数据
    :param time_col: 时间列名
    :param use_high: 使用高分辨率特征
    :return: feat_df, 特征名
    """
    feat_df = df_data.copy()

    '低分辨率'
    feat_df['year'] = feat_df[time_col].dt.year
    feat_df['month'] = feat_df[time_col].dt.month
    feat_df['day'] = feat_df[time_col].dt.day
    feat_df['dayofweek'] = feat_df[time_col].dt.dayofweek
    feat_df['date'] = feat_df[time_col].dt.date
    # feat_df['dayofyear'] = feat_df[time_col].dt.dayofyear
    features = ['year', 'month', 'day', 'dayofweek']

    '高分辨率'
    if use_high:
        feat_df['hour'] = feat_df[time_col].dt.hour
        feat_df['minute'] = feat_df[time_col].dt.minute
        feat_df['moment'] = feat_df['hour'].values * 4 + feat_df['minute'].values // 15
        features += ['hour', 'minute', 'moment']

    return feat_df, features


def get_event_feature(df_data, time_col):
    """
    采用chinese_calendar获取节假日事件特征
    :param df_data: 输入数据
    :param time_col: 时间列名
    :return: feat_df, 特征名

    """
    feat_df = df_data.copy()
    feat_df['is_workday'] = feat_df[time_col].apply(lambda x: int(is_workday(x)))

    '修正节前和节后的误报'
    feat_df['holiday_name'] = feat_df[time_col].apply(lambda x: calendar.get_holiday_detail(x)[1]).fillna(0)
    feat_df.loc[(feat_df['holiday_name'] != 0) & (feat_df['is_workday'] == 1), 'holiday_name'] = 0

    '节日类型'
    holiday_types = ["New Year's Day", "Spring Festival", "Tomb-sweeping Day", "Labour Day",
                     "Dragon Boat Festival", "Mid-autumn Festival", "National Day"]
    holiday_dict = {0: 0}
    for i, name in enumerate(holiday_types):
        holiday_dict[name] = i + 1
    feat_df['holiday_name'] = feat_df['holiday_name'].apply(lambda x: holiday_dict[x])

    feat_df['is_holiday'] = 1
    feat_df.loc[feat_df['holiday_name'] == 0, 'is_holiday'] = 0

    features = ['is_workday', 'holiday_name', 'is_holiday']
    # features = ['is_workday']

    return feat_df, features


def get_hist_period_statis(df, pred_col, period_type):
    """
    获取历史96点统计信息
    :param df: 输入数据
    :param pred_col: 预测列名
    :param period_type: groupby类型,date(每日),moment(每时刻)
    :return: feat_df, 特征名
    """
    feat_df = df.copy()
    features = []
    aggs = ['max', 'min', 'mean', 'std']

    '统计特征'
    for s in aggs:
        feat_name = f'{period_type}_{s}'
        feat_df[feat_name] = feat_df.groupby(period_type).apply(lambda x: x[pred_col].agg(s)).repeat(96).values
        features.append(feat_name)

    # '每日差分'
    # feat_df['daily_diff_1'] = feat_df[f'{period_type}_mean'].diff(periods=96)
    # feat_df['daily_diff_2'] = feat_df[f'{period_type}_mean'].diff(periods=96).diff(periods=96)
    # features += ['daily_diff_1', 'daily_diff_2']

    return feat_df, features


def get_same_moment_window_statis(df, pred_col, period_type='moment', window=7):
    """
    获取同时刻指定窗口统计特征
    :param df: 输入数据
    :param pred_col: 预测列名
    :param period_type: groupby类型
    :param window: 窗口大小
    :return: feat_df, 特征名
    """
    feat_df = df.copy()
    features = []

    '窗口统计'
    aggs = ['max', 'min', 'mean', 'median', 'std']
    for s in aggs:
        feat_name = f'{period_type}_w{window}_{s}'
        feat_df[feat_name] = feat_df.groupby(period_type).apply(
            lambda x: x[pred_col].rolling(window, min_periods=1).agg(s)).sort_index(level=[1]).values
        features.append(feat_name)

    '窗口差分特征'
    feat_df[f'window_diff_1'] = feat_df.groupby(period_type).apply(lambda x: x[pred_col].diff()).sort_index(
        level=[1]).values
    features += ['window_diff_1']
    # feat_df[f'window_diff_2'] = feat_df.groupby(period_type).apply(lambda x: x[pred_col].diff().diff()).sort_index(level=[1]).values
    # features += ['window_diff_1']

    return feat_df, features


def get_rolling_statis(df, pred_col, steps=4):
    """
    获取滑动窗口统计信息
    :param df: 输入数据
    :param pred_col: 预测列名
    :param steps: 滑动步长
    :return: feat_df, 特征名
    """
    feat_df = df.copy()
    features = []
    '滚动统计特征'
    statis_list = ['max', 'min', 'mean', 'std']
    for s in statis_list:
        feat_df[f'rolling_{steps}_{s}'] = feat_df[pred_col].rolling(steps, min_periods=1).agg(s).values
        features.append(f'rolling_{steps}_{s}')
    '滚动差分'
    feat_df['rolling_diff_1'] = feat_df[pred_col].diff()
    feat_df['rolling_diff_2'] = feat_df[pred_col].diff().diff()
    features += ['rolling_diff_1', 'rolling_diff_2']

    return feat_df, features


def get_month_holiday(df, time_col, use_holiday=None, spring_judge=False):
    """
    获取每个月的工作日/周末/节假日的数量和占比
    支持的节假日类型: "New Year's Day", "Spring Festival", "Tomb-sweeping Day", "Labour Day", "Dragon Boat Festival",
    "Mid-autumn Festival", "National Day"
    :param df:
    :param time_col:
    :param use_holiday: 评估的节假日类型
    :param spring_judge: 春节只采用后半月
    :return:
    """

    feat_df = df.copy()

    '所有数据情况'
    first_month = feat_df[time_col].iloc[0]
    last_month = feat_df[time_col].iloc[-1] + relativedelta(months=1)
    pred_date = pd.date_range(first_month, last_month, freq='1d', closed='left')

    '根据预测时间建立dataframe'
    date_df = pd.DataFrame(pred_date, columns=[time_col]).copy()
    date_df['month'] = date_df[time_col].dt.strftime("%Y-%m")

    '获取节假日类型,修复误报'
    date_df['is_workday'] = date_df[time_col].apply(lambda x: calendar.is_workday(x))
    date_df['holiday_name'] = date_df[time_col].apply(lambda x: calendar.get_holiday_detail(x)[1]).fillna(0)
    date_df.loc[(date_df['holiday_name'] != 0) & (date_df['is_workday'] == 1), 'holiday_name'] = 0

    '节假日从字符串映射到数字,只支持以下节假日'
    holiday_dict = {0: 0, "New Year's Day": 1, "Spring Festival": 2, "Tomb-sweeping Day": 3, "Labour Day": 4,
                    "Dragon Boat Festival": 5, "Mid-autumn Festival": 6, "National Day": 7}
    if use_holiday is None:
        use_holiday = ["New Year's Day", "Spring Festival", "Tomb-sweeping Day", "Labour Day", "Dragon Boat Festival",
                       "Mid-autumn Festival", "National Day"]
    for key, value in holiday_dict.items():
        if key not in use_holiday:
            holiday_dict[key] = 0
    date_df['holiday_name'] = date_df['holiday_name'].apply(lambda x: holiday_dict[x])

    '获取各种日期类型'
    date_df['is_holiday'] = 0
    date_df.loc[date_df['holiday_name'] != 0, 'is_holiday'] = 1
    date_df['is_weekend'] = 0
    date_df.loc[(date_df['is_workday'] == 0) & (date_df['is_holiday'] == 0), 'is_weekend'] = 1

    '根据月份统计节假日时间'
    month_df = pd.DataFrame()
    for name, group in date_df.groupby('month'):
        group_holiday = group['holiday_name'].unique().tolist()
        group_holiday.remove(0)
        '春节只保留主要月'
        if spring_judge:
            spring_days = group.loc[group['holiday_name'] == 2].shape[0]
            if (spring_days > 0) & (spring_days < 3):
                group_holiday.remove(2)
                group.loc[group['holiday_name'] == 2, 'is_holiday'] = 0
        '各类型数据和比例'
        group['exist_holiday'] = group_holiday[-1] if len(group_holiday) > 0 else 0
        group['workday_count'] = group.loc[group['is_workday'] == 1].shape[0]
        group['weekend_count'] = group.loc[group['is_weekend'] == 1].shape[0]
        group['holiday_count'] = group.loc[group['is_holiday'] == 1].shape[0]
        '工作日比例'
        group['workday_ratio'] = group['workday_count'] / (group.shape[0])
        group['weekend_ratio'] = group['weekend_count'] / (group.shape[0])
        group['holiday_ratio'] = group['holiday_count'] / (group.shape[0])
        month_df = pd.concat([month_df, group])
    '结果处理'
    month_df = month_df[['month', 'exist_holiday', 'holiday_count', 'workday_count', 'weekend_count',
                         'workday_ratio', 'weekend_ratio', 'holiday_ratio']]
    month_df = month_df.groupby('month').mean().reset_index()
    '合并结果'
    month_df['month'] = pd.to_datetime(month_df['month'])
    month_df = month_df.rename(columns={'month': time_col})

    '与输入特征合并'
    res_df = pd.merge(df, month_df, on=time_col).dropna()
    '下个月的节假日数量'
    # features = ['exist_holiday', 'holiday_count', 'workday_count', 'weekend_count',
    #             'workday_ratio', 'weekend_ratio', 'holiday_ratio']
    features = ['exist_holiday', 'holiday_count', 'holiday_ratio']

    return res_df, features


def demand_fe(df, pred_col, time_col, use_len=None):
    """
    获取特征
    :param df: 输入数据
    :param pred_col: 预测列名
    :param time_col: 时间列名
    :param use_len: 预测使用数据长度
    :return: feat_df, 特征名
    """
    feat_list = []
    feat_df = df.copy()

    '预测日时间特征'
    feat_df, time_feat = get_time_feature(feat_df, time_col, use_high=False)
    feat_list += time_feat  # 6维

    if use_len is not None:
        feat_df = feat_df.iloc[-use_len:, :]

    '节假日特征'
    feat_df, feat = get_event_feature(feat_df, time_col)
    feat_list += feat

    # '最近3天滚动统计特征'
    # feat_df, feat = get_rolling_statis(feat_df, pred_col, steps=3)   # 5维
    # feat_list += feat

    # '最近3天的同时刻变化趋势'
    # feat_df, feat = get_same_moment_window_statis(feat_df, pred_col, 'moment', window=3)
    # feat_list += feat

    # '最近3天的每天统计特征'
    # feat_df, feat = get_hist_period_statis(feat_df, pred_col, 'date')
    # feat_list += feat

    # '删去特征工程造成的nan行'
    feat_df = feat_df.dropna(axis=0, how="any").reset_index(drop=True)

    return feat_df, feat_list


@log_execution_time
def typical_demand_fe(df, pred_col, time_col, use_len=None):
    """
    获取典型月曲线特征
    :param df: 输入
    :param pred_col: 预测列名
    :param time_col: 时间列名
    :param use_len: 特征长度
    :return:
    """
    '先提取D-1日特征和时间特征便于后续提取周期特征'
    feat_df = df.copy()
    feat_df['year'] = feat_df[time_col].dt.year
    feat_df['month'] = feat_df[time_col].dt.month
    feat_df['date'] = feat_df[time_col].dt.strftime('%Y-%m')
    feat_list = ['year', 'month', 'period']

    '特征数据长度设置'
    if use_len is not None:
        feat_df = feat_df.iloc[-use_len * 96:, :]

    '节假日天数特征'
    # feat_df, feat = get_month_holiday(feat_df, time_col)
    feat_df, feat = get_month_holiday(feat_df, time_col,
                                      use_holiday=["Spring Festival", "National Day"], spring_judge=True)
    feat_list += feat

    '历史每日统计特征'
    feat_df, feat = get_hist_period_statis(feat_df, pred_col, 'date')
    feat_list += feat

    '最近2天的同时刻变化趋势'
    feat_df, feat = get_same_moment_window_statis(feat_df, pred_col, 'period', window=2)
    feat_list += feat

    # 删去特征工程造成的nan行
    feat_df.dropna(axis=0, how="any", inplace=True)
    feat_df = feat_df.reset_index(drop=True)

    return feat_df, feat_list


@log_execution_time
def typical_transmit_fe(df, pred_col, time_col, use_len=None):
    """
    获取典型月联络线曲线特征
    :param df: 输入
    :param pred_col: 预测列名
    :param time_col: 时间列名
    :param use_len: 特征长度
    :return:
    """
    '先提取D-1日特征和时间特征便于后续提取周期特征'
    feat_df = df.copy()
    feat_df['year'] = feat_df[time_col].dt.year
    feat_df['month'] = feat_df[time_col].dt.month
    feat_df['date'] = feat_df[time_col].dt.strftime('%Y-%m')
    feat_list = ['year', 'month', 'period']

    '特征数据长度设置'
    if use_len is not None:
        feat_df = feat_df.iloc[-use_len * 96:, :]

    '节假日天数特征'
    # feat_df, feat = get_month_holiday(feat_df, time_col)
    feat_df, feat = get_month_holiday(feat_df, time_col, use_holiday=["Spring Festival"])
    feat_list += feat

    '历史每日统计特征'
    feat_df, feat = get_hist_period_statis(feat_df, pred_col, 'date')
    feat_list += feat

    '最近2天的同时刻变化趋势'
    feat_df, feat = get_same_moment_window_statis(feat_df, pred_col, 'period', window=2)
    feat_list += feat

    # 删去特征工程造成的nan行
    feat_df.dropna(axis=0, how="any", inplace=True)
    feat_df = feat_df.reset_index(drop=True)

    return feat_df, feat_list


def demand_96_fe(df, pred_col, time_col, use_len=None):
    """
    获取特征
    :param df: 输入数据
    :param pred_col: 预测列名
    :param time_col: 时间列名
    :param use_len: 预测使用数据长度
    :return: feat_df, 特征名
    """
    feat_list = []
    feat_df = df.copy()

    '预测日时间特征'
    feat_df, time_feat = get_time_feature(feat_df, time_col, use_high=True)
    feat_list += time_feat  # 6维

    if use_len is not None:
        feat_df = feat_df.iloc[-use_len:, :]

    '节假日特征'
    feat_df, feat = get_event_feature(feat_df, time_col)
    feat_list += feat

    # '最近3天滚动统计特征'
    # feat_df, feat = get_rolling_statis(feat_df, pred_col, steps=3)   # 5维
    # feat_list += feat

    '最近3天的同时刻变化趋势'
    feat_df, feat = get_same_moment_window_statis(feat_df, pred_col, 'moment', window=3)
    feat_list += feat

    '最近3天的每天统计特征'
    feat_df, feat = get_hist_period_statis(feat_df, pred_col, 'date')
    feat_list += feat

    # '删去特征工程造成的nan行'
    feat_df = feat_df.dropna(axis=0, how="any").reset_index(drop=True)

    return feat_df, feat_list


if __name__ == "__main__":

    'check train data'
    # input_data = pd.read_csv(f'data/typical_train.csv', parse_dates=['timestamp'])
    # # input_data = input_data.loc[input_data['timestamp'] >= pd.to_datetime('2022-01-01')]
    # test_df, feat = get_month_holiday(input_data, 'timestamp', use_holiday=["Spring Festival"])
    # test_df, feat = get_time_feature(input_data, 'timestamp')
    # test_df, feat = get_hist_period_statis(test_df, 'feat', 'date')
    # test_df, feat = get_same_moment_window_statis(test_df, 'feat', 'period', window=2)

    # df = pd.DataFrame(pd.date_range('2022-09-01', '2023-02-01', freq='1d'), columns=['timestamp'])
    # test_df, feat = get_event_feature(df, 'timestamp')

    logger.info('处理完成！')
