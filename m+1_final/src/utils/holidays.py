# 节假日工具（chinese_calendar），供负荷/电价特征工程使用。
import calendar
import datetime

import chinese_calendar
import pandas as pd
from chinese_calendar import Holiday


class HolidayHelper:
    """
    节假日工具类（全部静态方法）:

    春节相关:
      - is_cny_month(date_str):         该月是否包含春节
      - get_days_to_cny(date_str):      该月 15 日距春节的天数
      - get_cny_holiday_ratio(date_str): 春节假期天数占全月比例

    国庆相关:
      - get_nd_holiday_ratio(date_str):  国庆假期天数占全月比例（10 月 = 7/31）

    电价节假日权重:
      - get_price_holiday_weight(date_str): 春节月: 3, 国庆月: 2, 其他: 0
    """

    @staticmethod
    def is_cny_month(date_str):
        """判断 date_str 所在月是否包含春节假期"""
        try:
            dt = pd.to_datetime(date_str)
            _, last_day = calendar.monthrange(dt.year, dt.month)
            start = datetime.date(dt.year, dt.month, 1)
            end = datetime.date(dt.year, dt.month, last_day)
            for i in range((end - start).days + 1):
                day = start + datetime.timedelta(days=i)
                _, name = chinese_calendar.get_holiday_detail(day)
                if name == Holiday.spring_festival.value:
                    return 1
            return 0
        except Exception:
            return 0

    @staticmethod
    def get_days_to_cny(date_str):
        """返回 date_str 所在月 15 日距春节第一天的天数差"""
        try:
            dt = pd.to_datetime(date_str)
            curr_mid = datetime.date(dt.year, dt.month, 15)
            for d in pd.date_range(f"{dt.year}-01-01", f"{dt.year}-03-01"):
                _, name = chinese_calendar.get_holiday_detail(d.date())
                if name == Holiday.spring_festival.value:
                    return (curr_mid - d.date()).days
            return 999
        except Exception:
            return 999

    @staticmethod
    def get_cny_holiday_ratio(date_str):
        """春节假期天数 / 当月总天数"""
        try:
            dt = pd.to_datetime(date_str)
            start = datetime.date(dt.year, dt.month, 1)
            days_in_month = pd.Period(date_str).days_in_month
            cny_days = sum(
                1
                for i in range(days_in_month)
                if chinese_calendar.get_holiday_detail(
                    start + datetime.timedelta(days=i)
                )[1]
                == Holiday.spring_festival.value
            )
            return cny_days / days_in_month
        except Exception:
            return 0

    @staticmethod
    def get_nd_holiday_ratio(date_str):
        """国庆假期天数 / 当月总天数（仅 10 月有效）"""
        return 7 / 31 if pd.to_datetime(date_str).month == 10 else 0

    @staticmethod
    def get_price_holiday_weight(date_str):
        """电价模型节假日类型: 春节月: 3, 国庆月: 2, 其他: 0"""
        cny_ratio = HolidayHelper.get_cny_holiday_ratio(date_str)
        nd_ratio = HolidayHelper.get_nd_holiday_ratio(date_str)
        if cny_ratio > 0:
            return 3
        if nd_ratio > 0:
            return 2
        return 0
