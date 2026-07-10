import numpy as np
import pandas as pd
from loguru import logger
from dateutil.relativedelta import relativedelta

from load_data import LoadData
from load_data import LoadTypicalData
from train_predict_xgb import XGBLoadForecast
from train_predict_typical import XGBTypicalForecast
from train_predict_monthin import XGBLoadForecast96
from evaluation import long_term_evaluation


def month_avg_dataloader(target):
    """
    月均值数据读取测试
    :return:
    """
    '供需'
    test_end = pd.to_datetime('2022-03-10')
    data_loader = LoadData(target=target,
                           forecast_type='day',
                           end_date=test_end,
                           train_len=400,
                           data_granularity=1)

    df0 = data_loader.load_publish_data()
    df1 = data_loader.create_train_data(training=True)

    # df0.to_csv('data/processed_data.csv', index=False, encoding='utf-8-sig')
    df1.to_csv('data/avg_train.csv', index=False, encoding='utf-8-sig')

    pass


def month_avg_test(target):
    """
    月均值测试
    :return:
    """
    test_model = XGBLoadForecast(target=target,
                                 forecast_type='day',
                                 train_len=400,
                                 model_path=f'weights/{target}_xgb.m',
                                 data_granularity=1)
    # '模型训练(bayes参数寻优)'
    # test_model.train(train_end=pd.to_datetime('2022-03-11'))

    # '迭代预测'
    # demand_preds = test_model.iterative_predict(pred_start=pd.to_datetime('2022-01-02'),
    #                                             pred_len=30)

    '滚动更新评估'
    demand_preds = test_model.train_predict(pred_start=pd.to_datetime('2021-11-01'),
                                            pred_end=pd.to_datetime('2022-01-31'),
                                            train_freq=1,
                                            pred_len=62,
                                            update_15=True)

    '均值预测'
    # demand_preds = test_model.monthahead_predict(pred_start=pd.to_datetime('2022-03-09'))
    # demand_preds.to_csv('data/month_avg.csv', index=False)

    # logger.info(f'预测结果:\n{demand_preds}')
    logger.info('预测完成！')


def month_avg_evaluation(target):
    """
    月均值预测值评估
    :return:
    """
    '读取真值'
    test_end = pd.to_datetime('2022-03-22')
    data_loader = LoadData(target=target,
                           forecast_type='day',
                           end_date=test_end,
                           train_len=400,
                           data_granularity=1)
    true_df = data_loader.create_train_data()
    true_df = true_df.rename(columns={'target': f'{target}_true'})
    '读取预测值'
    pred_df = pd.read_csv(f'results/xgb/{target}_true_pred.csv', parse_dates=['timestamp', 'forecast_time'])
    pred_df = pred_df.drop(columns=[f'{target}_true'])
    for date, group in pred_df.groupby('forecast_time'):
        now_month = pd.to_datetime(f'{date.year}-{date.month}')
        next_month = now_month + relativedelta(months=1)
        next_2_month = now_month + relativedelta(months=2)
        # cond = ((group['timestamp'].dt.date < next_month) & (group['timestamp'].dt.date >= next_2_month))
        index = group.loc[
            (group['timestamp'].dt.date < next_month) | (group['timestamp'].dt.date >= next_2_month)].index
        pred_df = pred_df.drop(index)
    '评估'
    eval_df, metric_df = long_term_evaluation(pred_df, true_df, target)
    metric_df.to_csv(f'results/{target}_month_avg_metric.csv', index=False, encoding='utf-8-sig')


def month_typical_dataloader(target):
    """
    月典型曲线读取测试
    :return:
    """
    '供需'
    test_end = pd.to_datetime('2022-06-15')
    typical_loader = LoadTypicalData(target=target,
                                     forecast_type='moment',
                                     end_date=test_end,
                                     train_len=5000,
                                     data_granularity=96)

    df2 = typical_loader.create_typical_data()
    df3 = typical_loader.create_typical_train_data(training=True)

    df2.to_csv('data/typical.csv', index=False, encoding='utf-8-sig')
    # df3.to_csv('data/typical_train.csv', index=False, encoding='utf-8-sig')

    # plot_df = df3.loc[df3['timestamp'] >= pd.to_datetime('2022-01')].copy()
    # plot_df = plot_df.set_index(['timestamp', 'period'])
    # plot_df[['input', 'target']].plot()


def month_typical_test(target):
    """
    月典型曲线测试
    :return:
    """
    test_model = XGBTypicalForecast(target=target,
                                    forecast_type='moment',
                                    train_len=5000,
                                    model_path=f'weights/{target}_typical_xgb.m',
                                    data_granularity=96)

    # '模型训练(bayes参数寻优)'
    # test_model.train(train_end=pd.to_datetime('2022-04-15'), save_data=False)

    # '直接预测'
    # demand_preds = test_model.predict(pred_start=pd.to_datetime('2022-01-15'),
    #                                   pred_len=96)

    '滚动更新评估'
    # demand_preds = test_model.train_predict(pred_start=pd.to_datetime('2022-03-01'),
    #                                         pred_end=pd.to_datetime('2022-05-31'),
    #                                         train_freq=1,
    #                                         pred_len=96)

    # '典型曲线预测'
    # test_model.train(train_end=pd.to_datetime('2022-05-15'), save_data=False)
    # demand_preds_1 = test_model.monthahead_typical_predict(pred_start=pd.to_datetime('2022-05-15'))
    # test_model.train(train_end=pd.to_datetime('2022-06-15'), save_data=False)
    # demand_preds_2 = test_model.monthahead_typical_predict(pred_start=pd.to_datetime('2022-06-15'))
    test_model.train(train_end=pd.to_datetime('2022-07-15'), save_data=False)
    demand_preds_1 = test_model.monthahead_typical_predict(pred_start=pd.to_datetime('2022-07-15'))
    test_model.train(train_end=pd.to_datetime('2022-08-15'), save_data=False)
    demand_preds_2 = test_model.monthahead_typical_predict(pred_start=pd.to_datetime('2022-08-15'))
    demand_preds = pd.concat([demand_preds_1, demand_preds_2], ignore_index=True)
    # demand_preds = pd.concat([demand_preds, demand_preds_3], ignore_index=True)
    demand_preds.to_csv(f'results/xgb_typical/month_typical_{target}.csv', index=False)

    '典型曲线预测'
    # test_model.train(train_end=pd.to_datetime('2022-06-30'), save_data=False)
    # demand_preds = test_model.monthahead_typical_predict(pred_start=pd.to_datetime('2022-06-30'))
    # demand_preds.to_csv(f'results/xgb_typical/month_typical_{target}.csv', index=False)

    logger.info(f'预测结果:\n{demand_preds}')
    logger.info('预测完成！')


def month_typical_evaluation(merge_pred=False):
    """
    月典型曲线竞价空间评估,采用真值renew
    :return:
    """
    targets = ['demand', 'transmit']
    model_name = 'xgb_typical'
    '合并数据'
    pred_df = pd.DataFrame()
    for i, target in enumerate(targets):
        res_df = pd.read_csv(f'results/{model_name}/{target}_true_pred_update.csv',
                             parse_dates=['timestamp', 'forecast_time'])
        temp_df = res_df[['timestamp', 'forecast_time', f'{target}_true', f'{target}_pred',
                          f'{target}_MAPE', f'{target}_MAE']].copy()
        pred_df = pd.merge(pred_df, temp_df, on=['timestamp', 'forecast_time']) if i > 0 else temp_df
    '获取新能源'
    renew_cols = ['wind', 'solar']
    test_end = pd.to_datetime('2022-07-01')
    renew_df = pd.DataFrame()
    for i, col in enumerate(renew_cols):
        data_loader = LoadTypicalData(col, 'moment', test_end, 5000, 96)
        temp_df = data_loader.create_typical_train_data()
        temp_df['timestamp'] += temp_df['period'].apply(lambda x: pd.Timedelta(value=15 * x, unit='min'))
        temp_df = temp_df.drop(columns=['period', 'input', 'feat']).rename(columns={'target': f'{col}_true'})
        renew_df = pd.merge(renew_df, temp_df, on=['timestamp']) if i > 0 else temp_df
    '合并所有数据,评估竞价空间'
    eval_df = pd.merge(pred_df, renew_df, on=['timestamp']).copy()
    eval_df['space_true'] = eval_df['demand_true'] - eval_df['transmit_true'] - eval_df['wind_true'] - eval_df['solar_true']
    eval_df['space_pred'] = eval_df['demand_pred'] - eval_df['transmit_pred'] - eval_df['wind_true'] - eval_df['solar_true']
    eval_df, metric_df = long_term_evaluation(eval_df, eval_df, 'space')
    metric_df.to_csv(f'results/typical_space_metric.csv', index=False, encoding='utf-8-sig')
    eval_df.to_csv(f'results/typical_space_true_pred.csv', index=False, encoding='utf-8-sig')

    '合并最新预测文件'
    if merge_pred:
        new_pred_df = pd.DataFrame()
        for i, target in enumerate(targets):
            temp_df = pd.read_csv(f'results/{model_name}/month_typical_{target}.csv',
                                  parse_dates=['timestamp', 'forecast_time'])
            new_pred_df = pd.merge(new_pred_df, temp_df, on=['timestamp', 'forecast_time']) if i > 0 else temp_df
        eval_df = pd.concat([eval_df, new_pred_df], ignore_index=True)
        eval_df.to_csv('results/shandong_typical_pred.csv', index=False, encoding='utf-8-sig')


def monthin_curve_test():
    """
    月内96点曲线预测
    :return:
    """
    pred_target = 'demand'

    test_model = XGBLoadForecast96(target=pred_target,
                                   forecast_type='moment',
                                   train_len=90,
                                   model_path=f'weights/{pred_target}_xgb_monthin.m',
                                   data_granularity=96)
    '模型训练(bayes参数寻优)'
    test_model.train(train_end=pd.to_datetime('2022-03-15'), save_data=False)

    # '直接预测'
    # demand_preds = test_model.predict(pred_start=pd.to_datetime('2022-01-15'),
    #                                   pred_len=96)

    # '滚动更新评估'
    # demand_preds = test_model.train_predict(pred_start=pd.to_datetime('2021-11-15'),
    #                                         pred_end=pd.to_datetime('2022-02-15'),
    #                                         train_freq=1,
    #                                         pred_len=96 * 21)

    '典型曲线预测'
    demand_preds = test_model.monthin_predict(pred_start=pd.to_datetime('2022-03-16'))
    demand_preds.to_csv(f'data/monthin_curve.csv', index=False)

    logger.info(f'预测结果:\n{demand_preds}')
    logger.info('预测完成！')


def monthin_curve_evaluation():
    """
    月均值预测值评估
    :return:
    """
    '读取真值'
    target = 'demand'
    test_end = pd.to_datetime('2022-03-15')
    data_loader = LoadData(target=target,
                           forecast_type='moment',
                           end_date=test_end,
                           train_len=400,
                           data_granularity=96)
    true_df = data_loader.create_train_data()
    true_df = true_df.rename(columns={'target': f'{target}_true'})
    '读取预测值'
    pred_df = pd.read_csv(f'results/xgb_96/{target}_true_pred.csv', parse_dates=['timestamp', 'forecast_time'])
    pred_df = pred_df.drop(columns=[f'{target}_true'])
    for date, group in pred_df.groupby('forecast_time'):
        eval_end = date + pd.Timedelta('15d')
        index = group.loc[(group['timestamp'].dt.date > eval_end)].index
        pred_df = pred_df.drop(index)
    '评估'
    eval_df, metric_df = long_term_evaluation(pred_df, true_df, target)
    metric_df.to_csv('results/monthin_curve_df.csv', index=False, encoding='utf-8-sig')


def local_split_pred():
    """
    分割预测数据
    :return:
    """
    pred_df = pd.read_csv('results/typical_space_true_pred.csv', parse_dates=['timestamp', 'forecast_time']).copy()
    pred_df['day'] = pred_df['forecast_time'].dt.day
    pred_df = pred_df[['timestamp', 'forecast_time', 'demand_pred', 'transmit_pred', 'day']]

    for day in [15, 20, 25, 30]:
        filter_df = pred_df.loc[pred_df['day'] == day]
        filter_df = filter_df.drop(columns=['day'])
        filter_df.to_csv(f'results/shandong_typical_pred_{day}.csv', index=False, encoding='utf-8-sig')

    logger.info('数据分割完成！')


if __name__ == "__main__":

    '月均值评估'
    # month_avg_dataloader('demand')
    # for target in ['demand', 'transmit']:
    #     month_avg_test(target)
    #     month_avg_evaluation(target)

    '月典型曲线评估'
    # month_typical_dataloader('transmit')
    month_typical_test('demand')
    month_typical_test('transmit')
    # month_typical_evaluation(merge_pred=False)
    # local_split_pred()

    '旬曲线评估'
    # monthin_curve_test()
    # monthin_curve_evaluation()

    pass
