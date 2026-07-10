import yaml
import calendar
import datetime
import pandas as pd
import chinese_calendar
from chinese_calendar import Holiday


class LoadConfig:
    def __init__(self, config_path='config/config.yaml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)


class HolidayHelper:
    """
    封装春节与国庆节假日逻辑
    """

    @staticmethod
    def is_cny_month(date_str):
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
        try:
            dt = pd.to_datetime(date_str)
            start = datetime.date(dt.year, dt.month, 1)
            days_in_month = pd.Period(date_str).days_in_month
            cny_days = sum(
                1 for i in range(days_in_month)
                if chinese_calendar.get_holiday_detail(
                    start + datetime.timedelta(days=i)
                )[1] == Holiday.spring_festival.value
            )
            return cny_days / days_in_month
        except Exception:
            return 0

    @staticmethod
    def get_nd_holiday_ratio(date_str):
        return 7 / 31 if pd.to_datetime(date_str).month == 10 else 0

    @staticmethod
    def get_price_holiday_weight(date_str):
        cny_ratio = HolidayHelper.get_cny_holiday_ratio(date_str)
        nd_ratio = HolidayHelper.get_nd_holiday_ratio(date_str)
        if cny_ratio > 0:
            return 3
        if nd_ratio > 0:
            return 2
        return 0
