import pandas as pd
from loguru import logger
from poseidon import poseidon
import time


def get_shandong_gongxu(start_date, end_date=None):
    """
    hou
    :param start_date:
    :param end_date:
    :return:
    """
    '基础配置'
    accesskey = "287ec074-4b01-43d8-848b-ff2451586b16"
    secretkey = "8c39f897-9371-40c9-b6c7-fac93d741d85"

    '省份供需'
    province_code = 37
    use_cols = ['tradeTime', 'publishDay', 'loadRegulation', 'tieLineLoad', 'wind', 'solar', 'localPowerPlant',
                'testUnit', 'standByUnit']
    rename_dict = {'tradeTime': 'timestamp', 'publishDay': '发布时间',
                   'loadRegulation': '直调负荷', 'localPowerPlant': '地方电厂发电总加', 'tieLineLoad': '联络线受电负荷',
                   'testUnit': '试验机组总加', 'standByUnit': '自备机组总加', 'wind': '风电总加', 'solar': '光伏总加'}

    start_time = (pd.to_datetime(start_date) + pd.Timedelta('15min')).strftime('%Y-%m-%d %H:%M:%S')
    if end_date is None:
        end_time = (pd.to_datetime(start_time) + pd.Timedelta('1d')).strftime('%Y-%m-%d %H:%M:%S')
    else:
        end_time = (pd.to_datetime(end_date) + pd.Timedelta('15min')).strftime('%Y-%m-%d %H:%M:%S')

    url_gx = f'https://app-portal-cn-ft.enos-iot.com/trading-terminal-api/v1/center-base/net/' \
             f'suppl-demand?provinceCode={province_code}' \
             f'&siteId=&publishDay=&tradeDay=&startTime={start_time}&endTime={end_time}'

    url_gx = url_gx.replace(" ", "%20")
    t = time.time()
    r = poseidon.urlopen(accesskey, secretkey, url_gx, timeout=60)

    logger.info(f'API执行时间:{time.time()-t : 0.2f}s')
    data = pd.DataFrame(r['data'])
    data['publishDay'] = pd.to_datetime(data['publishDay'])
    data['tradeTime'] = data['tradeTime'].apply(lambda x: str(pd.Timestamp(x[:10])+pd.Timedelta(1, 'D'))
                                                if x[-8:] == '24:00:00' else x)
    data['tradeTime'] = pd.to_datetime(data['tradeTime']) - pd.Timedelta('15min')

    '获取指定供需项'
    data = data[use_cols].rename(columns=rename_dict)
    data = data.sort_values(['发布时间', 'timestamp'])

    return data


def update_shandong_gongxu(update_date=None):
    """
    更新本地的供需数据
    :param update_date: 拉取日期
    :return:
    """
    '评估拉取时间'
    if update_date is None:
        update_date = pd.to_datetime(time.strftime('%Y-%m-%d'))

    '历史数据'
    local_df = pd.read_csv(f'data/shandong_gongxu.csv', parse_dates=['timestamp', '发布时间'])
    pub_end = local_df['发布时间'].dt.date.iloc[-1]

    '往前看5天'
    offset, days = 3, 2
    pull_start = pub_end - pd.Timedelta(f'{offset}d')  # date_end的数据已经有了
    pull_end = update_date + pd.Timedelta(f'{days}d')

    update_df = get_shandong_gongxu(pull_start, pull_end)

    '结果合并'
    local_df = pd.concat([local_df, update_df], ignore_index=True)
    local_df = local_df.drop_duplicates(['发布时间', 'timestamp'], keep='last')
    local_df.to_csv(f'data/shandong_gongxu.csv', index=False, encoding='utf-8-sig')

    update_end = local_df['发布时间'].dt.date.iloc[-1]
    logger.info(f'本地供需数据发布日已更新至{update_end}')

    return local_df


def get_local_data():
    """
    获取历史数据
    :return:
    """
    local_date = pd.to_datetime(time.strftime('%Y-%m-%d'))

    hist_start = pd.to_datetime('2021-01-01')
    hist_end = local_date + pd.Timedelta('2d')

    hist_df = get_shandong_gongxu(hist_start, hist_end)
    hist_df.to_csv(f'data/shandong_gongxu.csv', index=False, encoding='utf-8-sig')

    logger.info(f'{hist_start.date()}至{hist_end.date()}本地数据获取完成！')


if __name__ == '__main__':

    # get_shandong_gongxu('2021-06-01', '2022-09-19')
    #
    # get_shandong_gongxu('2022-09-19')
    #
    # update_shandong_gongxu()

    get_local_data()
