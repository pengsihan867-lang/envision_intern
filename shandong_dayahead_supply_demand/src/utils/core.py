from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
import yaml

def load_yaml_config(config_path: str) -> dict:
    """读取 YAML 配置文件并返回 dict。"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_date_range(start_date: str, end_date: str) -> list[pd.Timestamp]:
    """闭区间 [start_date, end_date]，每天一个 Timestamp（00:00）。"""
    return [
        ts.normalize()
        for ts in pd.date_range(start=start_date, end=end_date, freq="D")
    ]


def add_time_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """在 df 上添加 date / period / hour / minute / dayofweek / month / month_num
    辅助列，period = hour*4 + minute//15 ∈ [0, 95]。
    """
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    out["date"] = ts.dt.normalize()
    out["hour"] = ts.dt.hour.astype(int)
    out["minute"] = ts.dt.minute.astype(int)
    out["period"] = (ts.dt.hour * 4 + ts.dt.minute // 15).astype(int)
    out["dayofweek"] = ts.dt.dayofweek.astype(int)
    out["month"] = ts.dt.strftime("%Y-%m")
    out["month_num"] = ts.dt.month.astype(int)
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    return out


# ── 中文字体（直接复用 m+1_final 的候选列表，避免乱码） ──
MATPLOTLIB_CJK_FONT_CANDIDATES: list[str] = [
    "PingFang SC",
    "PingFang HK",
    "PingFang TC",
    "Hiragino Sans GB",
    "Songti SC",
    "STHeiti",
    "Heiti TC",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
]


def setup_matplotlib_cjk_font(
    candidates: Optional[list[str]] = None, fallback: str = "DejaVu Sans"
) -> str:
    """将 matplotlib 无衬线字体设为系统中可用的中文字体。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cand = candidates if candidates is not None else MATPLOTLIB_CJK_FONT_CANDIDATES
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in cand if n in installed), fallback)
    plt.rcParams["font.sans-serif"] = [chosen]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen
