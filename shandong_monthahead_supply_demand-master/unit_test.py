import json
import time
import pandas as pd
import numpy as np
import unittest as ut

from utils import log_execution_time
from api_service import app
from edp_db_operator import EdpDatabaseOperator


class TestCase(ut.TestCase):

    def __init__(self, methodName):
        super(TestCase, self).__init__(methodName)
        self.url_train = '/v1/shandong/monthahead_supply_demand/train'
        self.train_end = '2022-04-15'

        self.url_pred = '/v1/shandong/monthahead_supply_demand/predict'
        self.pred_start = '2022-04-15'

    def setUp(self):
        """
        启动flask应用（注意全局变量初始化）
        :return:
        """
        app.testing = True
        self.client = app.test_client()

    # @log_execution_time
    # def test_db(self):
    #     """
    #     测试项目: EDP数据库读取（需要在cn5上测试）
    #     :return:
    #     """
    #     edp_db = EdpDatabaseOperator()
    #     now_time = pd.to_datetime(time.strftime('%Y-%m-%d'))
    #     start_time = now_time - pd.Timedelta('10d')
    #     '通用'
    #     edp_db.show_tables()
    #     edp_db.show_province_site('山东')
    #     '甘肃'
    #     gansu_gongxu = edp_db.get_gansu_publish_data(start_time, 'HY2')
    #     gansu_clear = edp_db.create_gansu_clear_data(start_time, 'HY2', save_pred=True)
    #     '山西'
    #     shanxi_gongxu = edp_db.get_shanxi_publish_data(start_time, '岔口')
    #     shanxi_clear = edp_db.create_shanxi_clear_data(start_time, '岔口', save_pred=True)
    #     '山东'
    #     shandong_gongxu = edp_db.get_shandong_publish_data(start_time, '张家产风电场')
    #     shandong_clear = edp_db.create_shandong_clear_data(start_time, '张家产风电场')
    #     '关闭数据库连接'
    #     edp_db.close_conn()

    @log_execution_time
    def test_train(self):
        """
        测试项目: 月均值和月典型曲线训练
        :return:
        """
        input_json = {"train_end": self.train_end}

        headers = {'content-type': 'application/json'}
        r = self.client.post(self.url_train, data=json.dumps(input_json), headers=headers)

        self.assertTrue(r.status_code, 200)

    @log_execution_time
    def test_predict(self):
        """
        测试项目: 月均值和月典型曲线预测
        :return:
        """
        input_json = {"data": {"names": ["pred_start"], "ndarray": [self.pred_start]}}

        headers = {'content-type': 'application/json'}
        r = self.client.post(self.url_pred, data=json.dumps(input_json), headers=headers)
        json.dump(r.json, open('test_sample/output.json', 'w'))

        self.assertTrue(r.status_code, 200)


if __name__ == '__main__':

    # 全部执行命令 python -m unittest discover
    ut.main()

    # coverge 命令
    # coverage run unit_test.py
    # coverage report -m
    # coverage html -d report
    # coverage run --source=C:/Users/feng.xiong/Documents/long_term_project/shandong_supply_demand_m1 unit_test.py
    # coverage run --source=/home/jovyan/coverage_test/gansu_gongxu unit_test.py
