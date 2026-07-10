import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pandas as pd
from kong_sdk.forecast_platform import get_joint_alg_forecast
from kong_sdk.sequence import get_wtg_status
from kong_sdk.weather_source import get_nwp_start_time, get_weather_sequence
from kong_sdk.wtg import Farm, to_frequency

logger = logging.getLogger(__name__)
EXECUTOR = ThreadPoolExecutor(max_workers=8)


def load_farm_data(farm_id, start_time, ndays):
    """
    获取实际功率
    :param farm_id:
    :param start_time:
    :param ndays:
    :return:
    """
    farm = Farm(farm_id)
    power = farm.get_wtg_data(start_time, number_of_days=ndays, parameter='CLEAN_FILL_ACTIVE_POWER', freq='15min')
    tids = list(farm._load_wtg().index)
    status = {}
    status_gen = EXECUTOR.map(lambda param: get_wtg_status(param, start_time, start_time + timedelta(days=ndays)), tids)
    for tid, stts in zip(tids, status_gen):
        status[tid] = to_frequency(
            pd.Series(stts,
                      index=pd.date_range(start_time, start_time + timedelta(days=ndays, minutes=-10), freq='10min')),
            '15min').values
    status = pd.DataFrame(status, index=power.index)
    theo = farm.get_theory_power_data(start_time, number_of_days=ndays, freq='15min')
    power[status == 0] = theo[status == 0]

    power[power < 0] = 0
    power_farm = power.sum(1)
    power_farm[power.median(1).isnull()] = np.nan
    power_farm.index = power_farm.index.tz_localize('UTC')

    return power_farm


def load_upload_data(farm_id, st, ndays):
    """
    获取算法选优拼接后的预报结果
    """
    ori = []
    for j in range(ndays):
        ori.extend(
            get_joint_alg_forecast(farm_id, 'WIND', st + timedelta(days=j), 192)[
                'projectResults']['POWER'][64:160])
    return pd.Series(ori, index=pd.date_range(st+timedelta(hours=16), periods=len(ori), freq='15min'))


def load_nwp_data(lat, lon, start_time, ndays, nwp='HRES_ICE2', parm='MICE'):
    """
    获取气象源预测数据
    """

    horizon_hour = 24
    nwp_start_time = get_nwp_start_time(start_time, nwp)
    delayed_hour = int((start_time - nwp_start_time).total_seconds() / 3600)
    data_mat = get_weather_sequence(lat, lon, nwp, parm, nwp_start_time,
                                    ndays, hours=horizon_hour,
                                    offset=delayed_hour)
    if ndays != 1:
        data_mat = pd.DataFrame(data_mat.flatten(),
                                index=pd.date_range(start_time, start_time + timedelta(days=ndays, hours=-1),
                                                    freq='1H'), columns=[nwp + '_' + parm])
        data_mat = data_mat.reindex(
            pd.date_range(start_time, start_time + timedelta(days=ndays), freq='15min')).interpolate()
    else:
        data_mat = pd.DataFrame(data_mat.flatten(),
                                index=pd.date_range(start_time, start_time + timedelta(hours=horizon_hour - 1),
                                                    freq='1H'), columns=[nwp + '_' + parm])
        data_mat = data_mat.reindex(
            pd.date_range(start_time, start_time + timedelta(hours=horizon_hour - 1), freq='15min')).interpolate()
    data_mat.index = data_mat.index.tz_localize('UTC')
    return data_mat
