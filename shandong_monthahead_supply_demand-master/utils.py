import time
import json
import functools
import pandas as pd
from loguru import logger
# from dateutil.relativedelta import relativedelta
# from xgboost import plot_importance
# import matplotlib.pyplot as plt


def log_execution_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        res = func(*args, **kwargs)
        end = time.perf_counter()
        logger.debug(f'{func.__name__} took {end - start:0.3f}s')
        return res
    return wrapper


# def my_plot_importance(xgb_model, save_path=None, show=False):
#     """
#     绘制特征重要性图
#     """
#     plot_importance(xgb_model)
#     if save_path is not None:
#         plt.tight_layout()
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     if show:
#         plt.show()
#     plt.close('all')


# def find_loss_date():
#     """
#     检查数据中缺失的天数
#     :return:
#     """
#     df = pd.read_csv(f'data/shandong_gongxu.csv', parse_dates=['timestamp'])
#
#     '用空值填充0值'
#     cond1 = (df['直调负荷'] == 0)
#     df = df.drop(df[cond1].index)
#
#     '统计每月缺失天数'
#     df['month'] = df['timestamp'].dt.strftime('%Y-%m')
#     df['date'] = df['timestamp'].dt.date
#
#     loss_df = pd.DataFrame()
#     for month, group in df.groupby(['month']):
#         current_month = pd.to_datetime(month)
#         next_month = current_month + relativedelta(months=1)
#
#         date_list = pd.date_range(current_month, next_month, freq='1d', closed='left')
#         date_list = date_list.drop(group['date'].unique())
#         loss_dict = {'time': current_month,
#                      'loss_num': date_list.shape[0],
#                      'loss_date': date_list.strftime('%Y-%m-%d').tolist()}
#         loss_df = pd.concat([loss_df, pd.DataFrame([loss_dict])])
#
#     loss_df.to_csv(f'results/loss_date.csv', index=False)
#
#     return loss_df


# def generate_api_input(pred_start):
#     """
#     生成M+1的测试用例
#     :param pred_start: 预测起始日期
#     :return:
#     """
#     if pred_start is None:
#         pred_start = time.strftime('%Y-%m-%d')
#     else:
#         pred_start = pred_start.strftime('%Y-%m-%d')
#
#     api_body = {"data": {"names": ['predStart'], "ndarray": [pred_start]}}
#
#     json.dump(api_body, open('api_sample/input.json', 'w'))
#
#     return api_body
#
#


if __name__ == "__main__":

    # find_loss_date()

    # input_json = generate_api_input(pd.to_datetime('2022-03-15'))
    # input_df = pd.DataFrame(input_json['data']['ndarray'], columns=input_json['data']['names'])
    # logger.info('测试用例生成完成！')

    # load_model_history()

    pass
