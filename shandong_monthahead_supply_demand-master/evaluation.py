import pandas as pd
import numpy as np
from loguru import logger
from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import mean_absolute_percentage_error as mape


def smape(y_true, y_pred):
    """
    计算smape
    :param y_true:
    :param y_pred:
    :return:
    """
    epsilon = np.finfo(np.float64).eps
    sape = np.abs(y_pred - y_true) / np.maximum(((np.abs(y_true) + np.abs(y_pred)) / 2), epsilon)

    # 删除Nan值
    sape = sape[~np.isnan(sape)]
    smape = np.mean(sape)

    return min(smape, 1)


def evaluation(pred_df, true_df, eval_col, eval_list, save_path=None):
    """
    pred_df列名：[timestamp, demand, transmit, forecast_time]
    true_df列名：[timestamp, publish_time, demand, transmit]
    """
    true_pred_df = pd.DataFrame()
    metric_df = pd.DataFrame()
    for pred_date, pred_group in pred_df.groupby('forecast_time'):
        # 评测每个指标
        daily_metric = pd.DataFrame([{'forecast_time': pred_date}])
        for mape_type in eval_list:
            '确定预测时间'
            mape_day = int(mape_type.split('+')[-1])
            mape_date = pred_date + pd.Timedelta(f'{mape_day}d')
            y_pred = pred_group.loc[pred_group['timestamp'].dt.date == mape_date, f'{eval_col}_pred'].values
            y_true = true_df.loc[true_df['timestamp'].dt.date == mape_date, f'{eval_col}_true'].values
            # 计算每日mape和mae
            daily_metric[f'{mape_type}_MAPE'] = (1 - mape(y_true, y_pred)) * 100
            daily_metric[f'{mape_type}_SMAPE'] = (1 - smape(y_true, y_pred)) * 100
            daily_metric[f'{mape_type}_MAE'] = mae(y_true, y_pred)
            # 存储预测与真值文件
            pred_group.loc[pred_group['timestamp'].dt.date == mape_date, f'{eval_col}_true'] = y_true

        # 存储真值结果文件
        true_pred_df = pd.concat([true_pred_df, pred_group], ignore_index=True)
        # 存储每日MAPE文件
        metric_df = pd.concat([metric_df, daily_metric], ignore_index=True)

    # 打印所有预测日期平均MAPE
    start_date = metric_df['forecast_time'].min().date()
    end_date = metric_df['forecast_time'].max().date()
    print_str = f'{start_date}_{end_date} {eval_col} '
    for mape_type in eval_list:
        mean_mape = round(metric_df[f'{mape_type}_MAPE'].mean(), 1)
        mean_mae = round(metric_df[f'{mape_type}_MAE'].mean(), 0)
        mean_smape = round(metric_df[f'{mape_type}_SMAPE'].mean(), 1)
        print_str += f'{mape_type} MAPE: {mean_mape: 0.2f}%  SMAPE: {mean_smape: 0.1f}% MAE: {mean_mae: 0.1f}   '
    logger.info(print_str)

    # 保存文件
    if save_path is not None:
        true_pred_df.to_csv(save_path[0], index=False)
        metric_df.to_csv(save_path[1], index=False)

    return true_pred_df, metric_df


def long_term_evaluation(pred_df, true_df, eval_col, save_path=None, silent=False):
    """
    对中长期预测的评估
    :param pred_df: 预测值
    :param true_df: 真值
    :param eval_col: 评估的列名
    :param save_path: 保存位置
    :param silent: 是否打印
    :return:
    """
    '合并数据'
    if pred_df.shape == true_df.shape:
        eval_df = pred_df
    else:
        eval_df = pd.merge(pred_df, true_df[['timestamp', f'{eval_col}_true']], on=['timestamp']).copy()
    '指标计算'
    eval_df[f'{eval_col}_MAPE'] = eval_df.apply(
        lambda x: (1 - mape(x[[f'{eval_col}_true']], x[[f'{eval_col}_pred']])) * 100, axis=1).round(2)
    eval_df[f'{eval_col}_MAE'] = eval_df.apply(
        lambda x: (mae(x[[f'{eval_col}_true']], x[[f'{eval_col}_pred']])), axis=1).round()
    # eval_df[f'{eval_col}_SMAPE'] = eval_df.apply(
    #     lambda x: (1 - smape(x[f'{eval_col}_true'], x[f'{eval_col}_pred'])) * 100, axis=1).round(2)
    '打印精度'
    if not silent:
        for pred_date, group in eval_df.groupby('forecast_time'):
            mean_mape = round(group[f'{eval_col}_MAPE'].mean(), 2)
            mean_mae = round(group[f'{eval_col}_MAE'].mean(), 0)
            # mean_smape = round(group['SMAPE'].mean(), 2)
            # logger.info(f'{pred_date.date()} {eval_col} MAPE: {mean_mape}%  SMAPE: {mean_smape}% MAE: {mean_mae}')
            logger.info(f'{pred_date.date()} {eval_col} MAPE: {mean_mape}% MAE: {mean_mae}')
    '保存每月精度文件'
    eval_df = eval_df.sort_values(['forecast_time', 'timestamp'])
    month_df = eval_df.copy()
    month_df['timestamp'] = month_df['timestamp'].dt.strftime('%Y-%m')
    month_df = month_df.groupby(['timestamp', 'forecast_time']).mean().round(2)
    # month_df = month_df.groupby(['forecast_time']).mean().round(2)
    month_df[f'{eval_col}_MAE'] = month_df[f'{eval_col}_MAE'].round(0)
    month_df = month_df.reset_index()
    # month_df = month_df[[f'{eval_col}_MAPE', f'{eval_col}_MAE']]
    '保存文件'
    if save_path is not None:
        eval_df.to_csv(save_path[0], index=False, encoding='utf-8-sig')
        month_df.to_csv(save_path[1], index=False, encoding='utf-8-sig')

    return eval_df, month_df



