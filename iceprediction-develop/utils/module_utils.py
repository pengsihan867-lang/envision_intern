import logging
import operator
from datetime import timedelta

import numpy as np
import pandas as pd
from kong_sdk.forecast_server import get_turbines_by_farm_id
from kong_sdk.wtg import Farm

from utils.load_data import load_farm_data, load_upload_data, load_nwp_data

logger = logging.getLogger(__name__)


def get_farm_pos(farm_id):
    turbines = sorted(get_turbines_by_farm_id(farm_id), key=operator.itemgetter('masterId'))
    pos = np.array([[turbine['point']['x'], turbine['point']['y']] for turbine in turbines])
    dist_eul = ((pos - pos.mean(axis=0)) ** 2).sum(axis=1)
    lon, lat = pos[np.argmin(dist_eul), :]
    return lat, lon


class FreezeParams:
    def __init__(self, farm_id, horizon_hour):
        self.farm_id = farm_id
        self.cap = Farm(farm_id).get_capacity() * 1000
        self.lat, self.lon = get_farm_pos(farm_id)
        self.horizon_hour = horizon_hour
        self.params = None
        self.thrs = [0.4, 0.5, 0.6, 0.7, 0.8]
        self.fronts = [1, 2, 3, 4]
        self.backs = [2, 3, 4, 5, 6, 7]

    def pick_params(self, farm_id, eval_time, ndays):
        pw = load_farm_data(farm_id, eval_time + timedelta(hours=16), ndays)
        ori = load_upload_data(farm_id, eval_time, ndays)
        nwp_data = load_nwp_data(self.lat, self.lon, eval_time, ndays + 1, horizon_hour=self.horizon_hour)[64:-32]
        df = pd.concat([pw, ori, nwp_data], axis=1)
        df = df.replace('NaN', np.nan)
        df.dropna(how='any', axis=0, inplace=True)
        if len(df[df.ice != 0]) < 80:
            self.params = [0.6, 4, 7]
        res = pd.DataFrame()
        for thr in self.thrs:
            for front in self.fronts:
                for back in self.backs:
                    cor = nwp_data.copy()
                    cor[cor > 0], cor[cor == 0] = thr, np.nan
                    # 前后各填补3，7个小时
                    cor.fillna(method='bfill', limit=front * 4, inplace=True)
                    cor.fillna(method='ffill', limit=back * 4, inplace=True)
                    cor.replace(np.nan, 1, inplace=True)
                    # 连续不结冰点小于等于3小时则填补为结冰
                    for i, g in cor.groupby([(cor.ice != cor.ice.shift()).cumsum()]):
                        a = g.ice.value_counts()
                        if a.index == 1 and a.values[0] < 12:
                            cor.loc[g.index, :] = 0.6
                    # 平滑前后两小时
                    diff_ind = cor[cor.ice != cor.ice.shift()].index[1:]
                    for ind in diff_ind:
                        cor[ind - timedelta(hours=2):ind + timedelta(hours=2)] = np.nan
                    cor = cor.interpolate(method='linear')
                    ori = pd.Series(ori)
                    ori.replace('NaN', np.nan)
                    ori = ori.astype(float)
                    adj = cor['ice'].values[:len(ori)] * np.array(ori.values.flatten().tolist())
                    acc_new = self.evaluation_pw(pw, adj)
                    res[f'{thr}_{front}_{back}'] = acc_new
        params = (res.mean().idxmax()).split('_')
        logger.info(f'{farm_id} best parameters are {[float(i) for i in params]}')
        self.params = [float(i) for i in params]

    @staticmethod
    def evaluation_rmse(df1, df2):
        res = []
        n = int(len(df1) / 96)
        for i in range(n):
            res.append(np.sqrt(((df1[i * 96:(i + 1) * 96] - df2[i * 96:(i + 1) * 96]) ** 2).mean()))
        res = pd.Series(res, index=pd.date_range(df1.index[0] + timedelta(hours=8), periods=n, freq='D'))
        return res

    def evaluation_pw(self, df1, df2):
        rmse = 1 - self.evaluation_rmse(df1, df2) / self.cap
        return rmse
