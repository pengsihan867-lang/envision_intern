# 核心工具：月份区间、负荷表占位、YAML 配置加载。不依赖 matplotlib / numpy / chinese_calendar。
import datetime
import yaml
import pandas as pd
from dateutil.relativedelta import relativedelta


def parse_month_range(start_month: str, end_month: str):
    """
    闭区间 [start_month, end_month]，格式均为 YYYY-MM。
    若 start_month > end_month，返回空列表。
    """
    start_dt = datetime.datetime.strptime(start_month, "%Y-%m")
    end_dt = datetime.datetime.strptime(end_month, "%Y-%m")
    out = []
    curr = start_dt
    while curr <= end_dt:
        out.append(curr.strftime("%Y-%m"))
        curr += relativedelta(months=1)
    return out


def pad_load_df_for_months(load_df: pd.DataFrame, month_list: list[str]):
    """
    对 month_list 中每一个在负荷表时间列里尚不存在的月份，追加 96 行
    （该月 1 日 00:00 起每 15min），其余列 NaN。

    用于预测未来月时负荷 CSV 无该月数据的情形，保证 prepare_physical_train_data
    的 inner merge 仍能得到非空 pred_df。

    Args:
        load_df: 原始负荷 CSV 读入的 DataFrame，首列为时间。
        month_list: 需要覆盖的月份列表，格式 YYYY-MM。

    Returns:
        补全后的 DataFrame（原数据 + 按需追加行）。
    """
    if not month_list:
        return load_df

    out = load_df.copy()
    time_col = out.columns[0]
    existing = set(pd.to_datetime(out[time_col]).dt.strftime("%Y-%m"))

    for m in month_list:
        if m in existing:
            continue
        pad = pd.DataFrame(
            {time_col: pd.date_range(f"{m}-01", periods=96, freq="15min")}
        ).reindex(columns=out.columns)
        out = pd.concat([out, pad], ignore_index=True)
        existing.add(m)

    return out


def assert_weather_covers_months(weather_df: pd.DataFrame, month_list: list[str]) -> None:
    """
    校验气象表时间列是否覆盖 month_list 中每个月（至少有一条该月记录）。
    缺月时 prepare_physical_train_data 会得到空 pred_df，随后在 XGB/LGB predict 阶段报错。
    """
    if not month_list:
        return
    time_col = weather_df.columns[0]
    have = set(pd.to_datetime(weather_df[time_col]).dt.strftime("%Y-%m"))
    missing = [m for m in month_list if m not in have]
    if missing:
        raise ValueError(
            "气象数据缺少以下月份（请补全气象预报/历史拼接后再跑，或缩小 month_list）: "
            + ", ".join(missing)
        )


class LoadConfig:
    """
    YAML 配置加载器。

    用法:
        config = LoadConfig('config/config.yaml').config
    """

    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
