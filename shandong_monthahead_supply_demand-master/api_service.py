import json
import os
import time
import traceback
import pandas as pd
import numpy as np
from apscheduler.executors.pool import ThreadPoolExecutor, ProcessPoolExecutor
from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, request, jsonify
from flask_apscheduler import APScheduler
from loguru import logger
from utils import log_execution_time
from dateutil.relativedelta import relativedelta
from get_shandong_data import get_local_data, update_shandong_gongxu

from train_predict_typical import XGBTypicalForecast

'初始化全局变量'
app = Flask(__name__)
month_typical_df = None
'配置月典型预测模型'
demand_typical_model = XGBTypicalForecast(target='demand',
                                          forecast_type='moment',
                                          train_len=5000,
                                          model_path=f'weights/demand_typical_xgb.m',
                                          data_granularity=96)
transmit_typical_model = XGBTypicalForecast(target='transmit',
                                            forecast_type='moment',
                                            train_len=5000,
                                            model_path=f'weights/transmit_typical_xgb.m',
                                            data_granularity=96)


@log_execution_time
def typical_model_train(train_end=None):
    """
    月典型曲线模型训练
    :param train_end: 训练截止日期
    :return:
    """
    global demand_typical_model, transmit_typical_model
    global month_typical_df

    if train_end is None:
        train_end = pd.to_datetime(time.strftime('%Y-%m-%d'))
    '更新数据'
    update_shandong_gongxu(train_end)

    try:
        '直调负荷'
        demand_typical_model.train(train_end, save_data=False)
        pred_df = demand_typical_model.monthahead_typical_predict(train_end)
        merge_df = pred_df.copy()
        logger.info(f'{train_end.date()}月典型负荷模型训练及预测完成!')

        '联络线受电负荷'
        transmit_typical_model.train(train_end, save_data=False)
        pred_df = transmit_typical_model.monthahead_typical_predict(train_end)
        merge_df = pd.merge(merge_df, pred_df, on=['timestamp', 'forecast_time'])
        logger.info(f'{train_end.date()}月典型联络线模型训练及预测完成!')

        '整理预测结果'
        month_typical_df = merge_df.copy()
        logger.info(f'月典型供需预测结果:\n{month_typical_df}')

    except:
        logger.warning(f'{train_end.date}典型曲线模型训练失败!')
        logger.warning(traceback.print_exc())


@app.route('/v1/shandong/monthahead_supply_demand/train', methods=['POST'])
@log_execution_time
def manually_test():
    """
    手动训练示例 {"train_end": "2022-03-15"}
    :return:
    """
    try:
        request_json = request.json
        train_end = pd.to_datetime(request_json['train_end'])

        typical_model_train(train_end)

        logger.info('模型训练完成！')
        return jsonify({"code": 200, "Message": "模型训练完成！"})
    except:
        logger.warning('模型训练失败！')
        return jsonify({"code": 500, "Message": "模型训练失败！"})


@app.route('/v1/shandong/monthahead_supply_demand/predict', methods=['POST'])
@log_execution_time
def shandong_monthahead_supply_demand_forecast():
    """
    预测示例 {"data": {"names": ["predStart"], "ndarray": ["2022-03-15"]}}
    :return:
    """
    global demand_typical_model, transmit_typical_model
    global month_typical_df
    try:
        '解析输入数据'
        request_json = request.json
        pred_start = pd.to_datetime(request_json['data']['ndarray'][0])
        logger.info(f'预测起始时间:{pred_start.date()}')

        '获取月典型曲线'
        if month_typical_df is None:
            pred_df1 = demand_typical_model.monthahead_typical_predict(pred_start)
            pred_df2 = transmit_typical_model.monthahead_typical_predict(pred_start)
            month_typical_df = pd.merge(pred_df1, pred_df2, on=['timestamp', 'forecast_time'])

        next_month_str = (pred_start + relativedelta(months=1)).strftime('%Y-%m')

        if (pred_start >= pd.to_datetime('2023-06-15')) & (pred_start <= pd.to_datetime('2023-06-25')):
            month_typical_df = pd.read_csv('data/山东月典型负荷_7月预测.csv')
            month_typical_df[['demand_pred', 'transmit_pred']] = month_typical_df[['demand_pred', 'transmit_pred']].round(2)
            month_typical_df['forecast_time'] = pred_start
        logger.info(f'{next_month_str}月典型供需预测结果为:\n{month_typical_df}')

        '计算月均值'
        month_avg_df = month_typical_df.drop(columns=['timestamp', 'forecast_time']).mean()
        logger.info(f'{next_month_str}月均供需预测结果为:\n{month_avg_df}')

        '格式化输出,每种结果转为列表'
        output = {"data": {"names": ['month_typical_demand', 'month_typical_transmit'],
                           "ndarray": [month_typical_df['demand_pred'].tolist(),
                                       month_typical_df['transmit_pred'].tolist()]}}
        return output

    except:
        logger.error(traceback.print_exc())
        return jsonify({"code": 500, "Message": "月典型曲线预测失败"})


if __name__ == '__main__':

    '设置日志信息'
    logger.add('logs/{time:YYYY-MM-DD}.log', level='DEBUG', encoding="utf-8", rotation='00:00')
    # logger.add('logs/info.log', level='INFO', encoding="utf-8", rotation="1 day")
    logger.add('logs/warning.log', level='WARNING', encoding="utf-8")
    logger.add('logs/error.log', level='ERROR', encoding="utf-8")

    '模型初始化'
    get_local_data()
    typical_model_train()

    '设置定时任务'
    scheduler = APScheduler(BackgroundScheduler(timezone='Asia/Shanghai'))
    scheduler.add_job(id='0', func=typical_model_train, trigger='cron', hour=7, minute=45)
    scheduler.init_app(app)
    scheduler.start()

    '开启flask框架'
    logger.info('Flask服务启动')
    app.run(host='0.0.0.0', port=8080, debug=False)
