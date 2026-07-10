import pymysql
import traceback
import pandas as pd
from dbutils.pooled_db import PooledDB
from loguru import logger


class EdpDatabaseOperator(object):

    def __init__(self):
        """
        数据库连接参数初始化

        Parameters
        -----------
        database : str
            数据库名, 默认'metric_calculation_service'
        host : str
            主机地址，分别是beta和cn5, '10.65.101.249', '10.65.30.16'
        port : int
            端口号，默认3306
        user : str
            用户名，默认'metric_calc_service_user', 'metric_calculation_user'
        password : str
            用户密码，默认'Metric_calc_service_user_1234', 'Metric_calculation_service123!'
        charset : str
            编码格式，默认为'utf8'
        creator : Object
            mysql驱动，默认为pymysql，线程不安全，无法连接共享
        maxconnections : int
            连接池允许的最大连接数，默认为10
        mincached : int
            初始化时，连接池中至少创建的空闲的连接，默认为2
        maxshared : int
            连接池中最多共享的连接数量，默认为3
        maxusage : int or Object
            一个连接最多被重复使用的次数，None表示无限制，默认为None
        """
        self.pool = PooledDB(
            database='metric_calculation_service',
            host='10.65.30.16',
            port=3306,
            user='metric_calculation_user',
            password='Metric_calculation_service123!',
            charset='utf8',
            creator=pymysql,
            maxconnections=10,
            mincached=2,
            maxshared=3,
            maxusage=None,
            blocking=True
        )
        self.connect, self.cursor = None, None
        self.get_conn()

        self.site_df = None
        self.group_num_dict, self.site_num_dict = None, None
        self.get_site_info()

    def get_conn(self):
        """
        获取数据库连接及游标
        """
        self.connect = self.pool.connection()
        self.cursor = self.connect.cursor(cursor=pymysql.cursors.DictCursor)

    def close_conn(self):
        """
        关闭数据库连接
        """
        try:
            self.connect.close()
            self.cursor.close()
        except:
            logger.error(traceback.print_exc())

    def get_site_info(self):
        """
        获取所有场站相关字段
        """
        self.cursor.execute('select * from tt_ods_site')
        self.connect.commit()
        self.site_df = pd.DataFrame(self.cursor.fetchall())

        self.group_num_dict = self.site_df.set_index(['SITE_NAME'])['GROUP_NUM'].to_dict()
        self.site_num_dict = self.site_df.set_index(['SITE_NAME'])['SITE_NUM'].to_dict()

    def reformate_data_to_df(self, sql):
        """
        查询数据库中的数据，并返回dataframe的格式
        """
        self.cursor.execute(sql)
        self.connect.commit()
        data = self.cursor.fetchall()
        df = pd.DataFrame(data)
        return df

    def show_tables(self):
        """
        展示所有table
        """
        self.cursor.execute('show tables')
        self.connect.commit()
        table_list = self.cursor.fetchall()
        return table_list

    def show_province_site(self, province=None):
        """
        获取指定省的场站信息
        """
        if province is not None:
            df = self.site_df.loc[self.site_df['GROUP_NAME'] == province]
            return df
        else:
            return self.site_df

    def get_shanxi_publish_data(self, start_date, site_name):
        """
        获取山西指定场站的供需，山西电网在D-2日9点以后会发布D-1电网出清后和D日与D+1日电网出清前
        start_date: 电网发布日期
        site_name: 场站名称
        """
        GROUP_NUM = self.group_num_dict[site_name]

        table = 'tt_ods_group_supply_demand'
        start_date = start_date.strftime("%Y-%m-%d")

        query = f"select * from {table} where GROUP_NUM = '{GROUP_NUM}' and PUBLISH_DAY >= '{start_date}'"
        df = self.reformate_data_to_df(query)

        'UTC时间转为北京时间，第一个点为00：00'
        df['PUBLISH_DAY'] = pd.to_datetime(df['PUBLISH_DAY'])
        df['TRADE_TIME'] = pd.to_datetime(df['TRADE_TIME'])
        df['TRADE_TIME'] += pd.Timedelta('8h') - pd.Timedelta('15min')
        df = df.sort_values(by=['PUBLISH_DAY', 'TRADE_TIME'])

        '数据类型转换'
        save_cols = ['TRADE_TIME', 'LOAD_REGULATION', 'TIE_LINE_LOAD', 'NEW_ENERGY', 'PUBLISH_DAY']
        change_cols = save_cols[1: -1]
        df[change_cols] = df[change_cols].astype('float')

        '只保留指定列'
        df = df[save_cols]
        df.columns = ['timestamp', '系统负荷', '日前联络线计划', '新能源预测', '发布时间']

        return df

    def get_shanxi_forecast_data(self, start_date, site_name):
        """
        获取山西指定场站的预测供需，甘肃电网在D-2日19点以后会发布D-1电网出清后和D日电网出清前,根据节点id获取
        start_date: 电网发布日期
        site_name: 场站名称
        """
        GROUP_NUM = self.group_num_dict[site_name]

        time_gap = pd.Timedelta('8h') - pd.Timedelta('15min')
        start_date = (start_date - time_gap).strftime("%Y-%m-%d %H-%M-%S")

        table = 'tt_ods_group_supply_demand_forecast'
        query = f"select * from {table} where GROUP_NUM = '{GROUP_NUM}' and PUBLISH_DAY >= '{start_date}'"
        df = self.reformate_data_to_df(query)

        'UTC时间转为北京时间，第一个点为00：00'
        df['TRADE_TIME'] = pd.to_datetime(df['TRADE_TIME'])
        df['TRADE_TIME'] += pd.Timedelta('8h') - pd.Timedelta('15min')
        df = df.sort_values(by=['TRADE_TIME'])

        '数据类型转换'
        save_cols = ['TRADE_TIME', 'LOAD_REGULATION', 'TIE_LINE_LOAD', 'NEW_ENERGY', 'PUBLISH_DAY']
        change_cols = save_cols[1: -1]
        df[change_cols] = df[change_cols].astype('float')

        '只保留指定列'
        df = df[save_cols]
        df.columns = ['timestamp', '系统负荷', '日前联络线计划', '新能源预测', '发布时间']

        return df

    def create_shanxi_clear_data(self, start_date, site_name, save_path=None, save_pred=False):
        """
        整理山西的出清前后负荷与预测负荷
        """
        df = self.get_shanxi_publish_data(start_date, site_name)

        clear_gongxu = pd.DataFrame()
        before_clear_gongxu = pd.DataFrame()
        for publish_date, publish_group in df.groupby('发布时间'):
            clear_date = publish_date + pd.Timedelta('1d')
            group1 = publish_group.loc[publish_group['timestamp'].dt.date == clear_date]
            clear_gongxu = pd.concat([clear_gongxu, group1], ignore_index=True)

            before_clear_date = publish_date + pd.Timedelta('2d')
            group2 = publish_group.loc[publish_group['timestamp'].dt.date == before_clear_date]
            before_clear_gongxu = pd.concat([before_clear_gongxu, group2], ignore_index=True)

        merge_data = pd.merge(before_clear_gongxu, clear_gongxu, on='timestamp',
                              how='inner', suffixes=['_出清前', '_出清后'])
        if save_pred:
            pred_df = self.get_shanxi_forecast_data(start_date + pd.Timedelta('1d'), site_name)
            pred_df = pred_df.set_index('timestamp').add_suffix('_预测')
            pred_df = pred_df.reset_index()
            merge_data = pd.merge(merge_data, pred_df, on='timestamp', how='inner')
            merge_data = merge_data.sort_values(by='timestamp')

        if save_path is not None:
            merge_data.to_excel(save_path, index=False, encoding='utf-8-sig')

        return merge_data

    def get_gansu_publish_data(self, start_date, site_name, rename=False):
        """
        获取甘肃指定场站的供需，甘肃电网在D-2日19点以后会发布D-1电网出清后和D日电网出清前,根据节点id获取
        start_date: 电网发布日期
        site_name: 场站名称
        """
        GROUP_NUM = self.group_num_dict[site_name]

        table = 'tt_ods_group_supply_demand'
        start_date = start_date.strftime("%Y-%m-%d")

        query = f"select * from {table} where GROUP_NUM = '{GROUP_NUM}' and PUBLISH_DAY >= '{start_date}'"
        df = self.reformate_data_to_df(query)

        'UTC时间转为北京时间，第一个点为00：00'
        df['PUBLISH_DAY'] = pd.to_datetime(df['PUBLISH_DAY'])
        df['TRADE_TIME'] = pd.to_datetime(df['TRADE_TIME'])
        df['TRADE_TIME'] += pd.Timedelta('8h') - pd.Timedelta('15min')
        df = df.sort_values(by=['PUBLISH_DAY', 'TRADE_TIME'])

        '数据类型转换'
        save_cols = ['TRADE_TIME', 'TIE_LINE_LOAD', 'WATER_POWER_PLAN', 'NEW_ENERGY',
                     'THE_LEAST_THERMAL_POWER', 'ADJUSTABLE_THERMAL_POWER', 'PUBLISH_DAY']
        change_cols = save_cols[1: -1]
        df[change_cols] = df[change_cols].astype('float')

        '只保留指定列'
        df = df[save_cols]
        if rename:
            df.columns = ['timestamp', 'Demand', 'Hydro', 'Renew', 'Firemin', 'Fireadap', '发布时间']
        else:
            df.columns = ['timestamp', '系统负荷-联络线', '水电计划', '新能源预测', '火电最小', '火电可调', '发布时间']

        return df

    def get_gansu_forecast_data(self, start_date, site_name, rename=False):
        """
        获取甘肃指定场站的供需，甘肃电网在D-2日19点以后会发布D-1电网出清后和D日电网出清前,根据节点id获取
        start_date: 真实预测日期
        site_name: 场站名称
        """
        GROUP_NUM = self.group_num_dict[site_name]

        time_gap = pd.Timedelta('8h') - pd.Timedelta('15min')
        start_date = (start_date - time_gap).strftime("%Y-%m-%d %H-%M-%S")

        table = 'tt_ods_group_supply_demand_forecast'
        query = f"select * from {table} where GROUP_NUM = '{GROUP_NUM}' and TRADE_TIME >= '{start_date}'"
        df = self.reformate_data_to_df(query)

        'UTC时间转为北京时间，第一个点为00：00'
        df['TRADE_TIME'] = pd.to_datetime(df['TRADE_TIME'])
        df['TRADE_TIME'] += pd.Timedelta('8h') - pd.Timedelta('15min')
        df = df.sort_values(by=['TRADE_TIME'])

        '数据类型转换'
        save_cols = ['TRADE_TIME', 'TIE_LINE_LOAD', 'WATER_POWER_PLAN', 'NEW_ENERGY',
                     'THE_LEAST_THERMAL_POWER', 'ADJUSTABLE_THERMAL_POWER']
        change_cols = save_cols[1: -1]
        df[change_cols] = df[change_cols].astype('float')

        '只保留指定列'
        df = df[save_cols]
        if rename:
            df.columns = ['timestamp', 'Demand', 'Hydro', 'Renew', 'Firemin', 'Fireadap']
        else:
            df.columns = ['timestamp', '系统负荷-联络线', '水电计划', '新能源预测', '火电最小', '火电可调']

        return df

    def create_gansu_clear_data(self, start_date, site_name, save_path=None, save_pred=False, rename=False):
        """
        整理甘肃的出清前后供需与预测负荷
        start_date: 电网发布日期
        """
        df = self.get_gansu_publish_data(start_date, site_name)

        clear_gongxu = pd.DataFrame()
        before_clear_gongxu = pd.DataFrame()
        for publish_date, publish_group in df.groupby('发布时间'):
            clear_date = publish_date + pd.Timedelta('1d')
            group1 = publish_group.loc[publish_group['timestamp'].dt.date == clear_date]
            clear_gongxu = pd.concat([clear_gongxu, group1], ignore_index=True)

            before_clear_date = publish_date + pd.Timedelta('2d')
            group2 = publish_group.loc[publish_group['timestamp'].dt.date == before_clear_date]
            before_clear_gongxu = pd.concat([before_clear_gongxu, group2], ignore_index=True)

        merge_data = pd.merge(before_clear_gongxu, clear_gongxu, on='timestamp',
                              how='outer', suffixes=['_出清前', '_出清后'])
        merge_data = merge_data.sort_values(by='timestamp')
        '保存预测供需'
        if save_pred:
            pred_df = self.get_gansu_forecast_data(start_date + pd.Timedelta('1d'), site_name)
            pred_df = pred_df.set_index('timestamp').add_suffix('_预测')
            pred_df = pred_df.reset_index()
            merge_data = pd.merge(merge_data, pred_df, on='timestamp', how='outer')
            merge_data = merge_data.sort_values(by='timestamp')
        '重命名'
        if rename:
            name_dict = {'系统负荷-联络线': 'Demand', '水电计划': 'Hydro',
                         '新能源预测': 'Renew', '火电最小': 'Firemin', '火电可调': 'Fireadap'}
            rename_dict = {}
            for key, value in name_dict.items():
                rename_dict[f'{key}_出清前'] = f'noClear{value}'
                rename_dict[f'{key}_出清后'] = f'clear{value}'
            merge_data = merge_data.rename(columns=rename_dict)
            save_cols = ['timestamp'] + list(rename_dict.values())
            merge_data = merge_data[save_cols]

        if save_path is not None:
            merge_data.to_excel(save_path, index=False, encoding='utf-8-sig')

        return merge_data

    def get_shandong_publish_data(self, start_date, site_name):
        """
        获取甘肃指定场站的供需，甘肃电网在D-2日19点以后会发布D-1电网出清后和D日电网出清前,根据节点id获取
        start_date: 电网发布日期
        site_name: 场站名称
        """
        GROUP_NUM = self.group_num_dict[site_name]

        table = 'tt_ods_group_supply_demand'
        start_date = start_date.strftime("%Y-%m-%d")

        query = f"select * from {table} where GROUP_NUM = '{GROUP_NUM}' and PUBLISH_DAY >= '{start_date}'"
        df = self.reformate_data_to_df(query)

        'UTC时间转为北京时间，第一个点为00：00'
        df['PUBLISH_DAY'] = pd.to_datetime(df['PUBLISH_DAY'])
        df['TRADE_TIME'] = pd.to_datetime(df['TRADE_TIME'])
        df['TRADE_TIME'] += pd.Timedelta('8h') - pd.Timedelta('15min')
        df = df.sort_values(by=['PUBLISH_DAY', 'TRADE_TIME'])

        '数据类型转换'
        save_cols = ['TRADE_TIME', 'LOAD_REGULATION', 'LOCAL_POWER_PLANT', 'TIE_LINE_LOAD',
                     'WIND', 'SOLAR', 'TEST_UNIT', 'STAND_BY_UNIT', 'PUBLISH_DAY']
        change_cols = save_cols[1: -1]
        df[change_cols] = df[change_cols].astype('float')

        '只保留指定列'
        df = df[save_cols]
        df.columns = ['timestamp', '直调负荷', '地方电厂发电总加', '联络线受电负荷', '风电总加', '光伏总加',
                      '试验机组总加', '自备机组总加', '发布时间']

        return df

    def create_shandong_clear_data(self, start_date, site_name):
        """
        获取山东的实时和出清前负荷
        start_date: 电网发布日期
        site_name: 场站名称
        """
        df = self.get_shandong_publish_data(start_date, site_name)

        '获取数据类型'
        df['date'] = df['timestamp'].dt.date
        df['data_type'] = df.apply(lambda x: (x['date'] - x['发布时间'].date()).days, axis=1)
        save_cols = ['timestamp', '直调负荷', '地方电厂发电总加', '联络线受电负荷', '风电总加', '光伏总加', '试验机组总加', '自备机组总加', '发布时间']

        'df1为实时,df2为出清前'  # 山东实时为真值
        df1 = df.loc[df['data_type'] == -1, save_cols].reset_index(drop=True)
        df2 = df.loc[df['data_type'] == 1, save_cols].reset_index(drop=True)
        merge_df = pd.merge(df1, df2, on='timestamp', suffixes=['_实时', '_出清前'], how='outer')
        merge_df = merge_df.sort_values('timestamp')

        return merge_df

    # def get_node_price(self, start_date, site_name, reduce=False):
    #     """
    #     获取场站对应的节点电价,根据场站id获取
    #     start_date: 开始时间
    #     site_name:场站名
    #     """
    #     SITE_NUM = self.site_num_dict[site_name]
    #
    #     time_gap = pd.Timedelta('8h') - pd.Timedelta('15min')
    #     start_date = (start_date - time_gap).strftime("%Y-%m-%d %H-%M-%S")
    #
    #     '日前电价'
    #     table = 'tt_ods_site_day_ahead_price'
    #     query = f"select * from {table} where SITE_NUM = '{SITE_NUM}' and TRADE_TIME >= '{start_date}'"
    #     if reduce:
    #         df = self.reformate_data_to_df(query)[['TRADE_TIME', 'DA_CLEARING_PRICE_BEFORE_REDUCE']]
    #     else:
    #         df = self.reformate_data_to_df(query)[['TRADE_TIME', 'DA_CLEARING_PRICE']]
    #
    #     '日内电价'
    #     table = 'tt_ods_site_day_within_price'
    #     query = f"select * from {table} where SITE_NUM = '{SITE_NUM}' and TRADE_TIME >= '{start_date}'"
    #     if reduce:
    #         df1 = self.reformate_data_to_df(query)[['TRADE_TIME', 'ID_CLEARING_PRICE_BEFORE_REDUCE']]
    #     else:
    #         df1 = self.reformate_data_to_df(query)[['TRADE_TIME', 'ID_CLEARING_PRICE']]
    #
    #     '数据合并'
    #     df = pd.merge(df, df1, on='TRADE_TIME')
    #
    #     'UTC时间转为北京时间，第一个点为00：00'
    #     df['TRADE_TIME'] = pd.to_datetime(df['TRADE_TIME']) + time_gap
    #     df = df.sort_values(by=['TRADE_TIME'])
    #
    #     '数据类型转换'
    #     if reduce:
    #         save_cols = ['TRADE_TIME', 'DA_CLEARING_PRICE_BEFORE_REDUCE', 'ID_CLEARING_PRICE_BEFORE_REDUCE']
    #     else:
    #         save_cols = ['TRADE_TIME', 'DA_CLEARING_PRICE', 'ID_CLEARING_PRICE']
    #     change_cols = save_cols[1:]
    #     df[change_cols] = df[change_cols].astype('float')
    #
    #     '只保留指定列'
    #     df = df[save_cols]
    #     df.columns = ['timestamp', '日前电价', '日内电价']
    #     return df
    #
    # def get_data_template(self, table, start_date, filed='*', site_name=None, group_name=None):
    #     """
    #     数据库读取模板
    #     :param start_date:
    #     :param table:
    #     :param filed:
    #     :param site_name:
    #     :param group_name:
    #     :return:
    #     """
    #     if site_name is not None:
    #         SITE_NUM = self.site_num_dict[site_name]
    #     if group_name is not None:
    #         GROUP_NUM = self.group_num_dict[site_name]
    #
    #     use_trade_time = True
    #     if use_trade_time:  # 使用交易时间
    #         time_gap = pd.Timedelta('8h') - pd.Timedelta('15min')
    #         start_date = (start_date - time_gap).strftime("%Y-%m-%d %H-%M-%S")
    #         query = f"select {filed} from {table} where SITE_NUM = '{SITE_NUM}' and TRADE_TIME >= '{start_date}'"
    #         df = self.reformate_data_to_df(query)
    #     else:  # 使用发布时间
    #         query = f"select {filed} from {table} where SITE_NUM = '{SITE_NUM}' and PUBLISH_DAY >= '{start_date}'"
    #         df = self.reformate_data_to_df(query)
    #
    #     if 'TRADE_TIME' in df.columns:
    #         df['TRADE_TIME'] += pd.Timedelta('8h') - pd.Timedelta('15min')
    #         df = df.sort_values(by=['TRADE_TIME'])
    #
    #     return df

# if __name__ == '__main__':
#
#     edp_db = EdpDatabaseOperator()
#     print(edp_db.show_province_site('甘肃')['SITE_NAME'].values)
#     shanxi_gongxu = edp_db.get_shanxi_publish_data(pd.to_datetime('2021-10-01'), 'HY2')
