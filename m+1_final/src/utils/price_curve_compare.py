# -*- coding: utf-8 -*-
"""历史预测表（Excel/CSV）与负荷表真实电价典型曲线对比。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plotting import calc_maxcap_mape, calc_smape, setup_matplotlib_cjk_font

# Excel 物理量预测列 → 负荷表真实列（月典型对比）
PHYSICAL_PRED_VS_TRUE = (
    ("系统负荷_pred", "系统负荷", "系统负荷"),
    ("风电预测_pred", "风电预测", "风电预测"),
    ("光伏预测_pred", "光伏预测", "光伏预测"),
)


def _series_as_float64(s: pd.Series) -> np.ndarray:
    """Excel/CSV 中混有字符串时，coerce 为 float，供 plot / isfinite 使用。"""
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)


def _read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=0)
    return pd.read_csv(path, low_memory=False)


def _pick_price_column(df: pd.DataFrame, exclude: set[str] | None = None) -> str:
    exclude = exclude or set()
    preferred_sub = (
        "实时电价预测",
        "电价预测",
        "预测电价",
        "预测值",
        "预测",
        "pred",
        "prediction",
        "price",
    )
    cols = [str(c).strip() for c in df.columns]
    lower_map = {c: c.lower() for c in cols}

    for sub in preferred_sub:
        s = sub.lower()
        for c in cols:
            if c in exclude:
                continue
            if s in lower_map[c] or s in str(c).lower():
                return c

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c not in exclude]
    if len(num_cols) == 1:
        return num_cols[0]
    if len(num_cols) > 1:
        num_cols.sort(key=lambda x: len(str(x)), reverse=True)
        return num_cols[0]
    raise ValueError(f"无法从预测表中自动识别电价列，列名: {cols}")


def load_predicted_typical(
    pred_path: Path,
    target_month: str,
    periods_per_day: int = 96,
) -> pd.Series:
    df = _read_table(pred_path)
    df.columns = [str(c).strip() for c in df.columns]

    time_names = {"timestamp", "timestamp1", "时间", "time", "datetime", "日期"}
    time_col = None
    for c in df.columns:
        if str(c).lower() in time_names or "时间" in str(c):
            time_col = c
            break

    if time_col is not None:
        t = pd.to_datetime(df[time_col], errors="coerce")
        df = df.assign(_dt=t).dropna(subset=["_dt"])
        df = df[df["_dt"].dt.strftime("%Y-%m") == target_month]
        if df.empty:
            raise ValueError(
                f"预测表按时间列过滤 {target_month} 后为空，请检查月份或文件内容。"
            )
        pc = _pick_price_column(df, exclude={time_col, "_dt"})
        df["period"] = df["_dt"].dt.hour * 4 + df["_dt"].dt.minute // 15
        s = df.groupby("period")[pc].mean()
        return s.reindex(range(periods_per_day))

    if "period" in [c.lower() for c in df.columns]:
        pcol = next(c for c in df.columns if str(c).lower() == "period")
        pc = _pick_price_column(df, exclude={pcol})
        sub = df[[pcol, pc]].copy()
        sub.columns = ["period", "v"]
        sub = sub.sort_values("period")
        s = sub.set_index("period")["v"]
        return s.reindex(range(periods_per_day))

    num = df.select_dtypes(include=[np.number])
    if df.shape[0] == 1 and num.shape[1] >= periods_per_day - 8:
        vals = num.iloc[0].values.astype(float)[:periods_per_day]
        return pd.Series(vals, index=range(periods_per_day))

    if df.shape[0] >= periods_per_day - 8 and num.shape[1] == 1:
        pc = num.columns[0]
        vals = df[pc].iloc[:periods_per_day].astype(float).values
        return pd.Series(vals, index=range(periods_per_day))

    if df.shape[0] >= periods_per_day - 8:
        pc = _pick_price_column(df)
        vals = df[pc].iloc[:periods_per_day].astype(float).values
        return pd.Series(vals, index=range(periods_per_day))

    raise ValueError(
        "无法解析预测文件布局：需要「时间+电价列」、或「period+电价」、或约 96 行/列的数值曲线。"
    )


def load_renewable_high_low_typical(
    pred_path: Path,
    target_month: str | None = None,
    periods_per_day: int = 96,
) -> tuple[pd.Series, pd.Series]:
    """
    从 shandong_prediction_april_new.xlsx 等文件中读取 price_renewable_high / price_renewable_low，
    对齐为 0..periods_per_day-1 的典型曲线。

    - 若存在时间列：按 target_month（YYYY-MM）过滤后，按 period 求均值；
    - 若无时间列：按行前若干行顺序对应 96 个时段（取前 periods_per_day 行）。
    """
    col_h = "price_renewable_high"
    col_l = "price_renewable_low"
    d = load_excel_columns_typical(
        pred_path, [col_h, col_l], target_month, periods_per_day
    )
    return d[col_h], d[col_l]


def load_excel_columns_typical(
    pred_path: Path,
    columns: list[str],
    target_month: str | None = None,
    periods_per_day: int = 96,
) -> dict[str, pd.Series]:
    """
    从 Excel 读取指定列，对齐为 0..periods_per_day-1 的月典型曲线。
    规则与 load_renewable_high_low_typical 相同：有则按时间过滤后 groupby period；无则按行前 N 行。
    """
    df = _read_table(pred_path)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"Excel 缺少列: {missing}。当前列: {list(df.columns)}"
        )

    time_names = {"timestamp", "timestamp1", "时间", "time", "datetime", "日期"}
    time_col = None
    for c in df.columns:
        if str(c).lower() in time_names or "时间" in str(c):
            time_col = c
            break

    out: dict[str, pd.Series] = {}
    if time_col is not None:
        if not target_month:
            raise ValueError("预测表含时间列时须指定 target_month（YYYY-MM）。")
        t = pd.to_datetime(df[time_col], errors="coerce")
        df = df.assign(_dt=t).dropna(subset=["_dt"])
        df = df[df["_dt"].dt.strftime("%Y-%m") == target_month]
        if df.empty:
            raise ValueError(
                f"按 {target_month} 过滤后无行，请检查月份或时间列。"
            )
        df["period"] = df["_dt"].dt.hour * 4 + df["_dt"].dt.minute // 15
        for col in columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in columns:
            out[col] = df.groupby("period")[col].mean().reindex(
                range(periods_per_day)
            )
        return out

    for col in columns:
        s = pd.to_numeric(df[col], errors="coerce").iloc[:periods_per_day]
        out[col] = s.reset_index(drop=True).reindex(range(periods_per_day))
    return out


def load_csv_columns_typical(
    load_csv: Path,
    columns: list[str],
    target_month: str,
    periods_per_day: int = 96,
) -> dict[str, pd.Series]:
    """从负荷 CSV 读取多列，按月份过滤后对每个时段求平均。"""
    usecols = ["timestamp1"] + list(columns)
    df = pd.read_csv(load_csv, usecols=usecols, low_memory=False)
    df["t"] = pd.to_datetime(df["timestamp1"], errors="coerce")
    df = df.dropna(subset=["t"])
    df = df[df["t"].dt.strftime("%Y-%m") == target_month]
    if df.empty:
        raise ValueError(f"负荷表中没有 {target_month} 的数据。")
    df["period"] = df["t"].dt.hour * 4 + df["t"].dt.minute // 15
    out: dict[str, pd.Series] = {}
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"CSV 缺少列: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in columns:
        out[col] = df.groupby("period")[col].mean().reindex(
            range(periods_per_day)
        )
    return out


_WIND_EXCEL_CANDIDATES = (
    "风电预测_pred",
    "风电预测",
    "风电_pred",
)
_PRICE_EXCEL_CANDIDATES = (
    "电价_pred",
    "实时电价预测",
    "电价预测",
    "实时电价_pred",
)


def _first_excel_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    norm = {str(c).strip(): c for c in df.columns}
    for cand in candidates:
        if cand in norm:
            return cand
    lowered = [str(c).strip() for c in df.columns]
    for cand in candidates:
        for i, sc in enumerate(lowered):
            if cand in sc or sc in cand:
                return df.columns[i]
    raise ValueError(
        f"Excel 中未找到列（候选 {candidates}），当前列: {list(df.columns)}"
    )


def overlay_predictions_from_excel_for_month(
    pred_path: Path,
    physical_df: pd.DataFrame,
    price_df: pd.DataFrame,
    target_month: str,
    *,
    wind_excel_col: str | None = None,
    price_excel_col: str | None = None,
    periods_per_day: int = 96,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    从 Excel（如 ``shandong_prediction_new.xlsx``）读取 ``target_month`` 的风电、电价 96 点，
    写入 ``physical_df`` / ``price_df`` 的**副本**中：仅覆盖该月的 ``风电预测``、``实时电价预测``，
    便于 ``plot_monthly_typical_panels`` 用外部预测画虚线。

    列名自动匹配：风电类 ``风电预测_pred`` / ``风电预测``；电价类 ``电价_pred`` / ``实时电价预测`` 等。
    规则与 :func:`load_excel_columns_typical` 一致（时间列过滤月，或无前 96 行）。
    """
    pred_path = Path(pred_path)
    peek = _read_table(pred_path)
    peek.columns = [str(c).strip() for c in peek.columns]
    wc = wind_excel_col or _first_excel_column(peek, _WIND_EXCEL_CANDIDATES)
    pc = price_excel_col or _first_excel_column(peek, _PRICE_EXCEL_CANDIDATES)

    w_series = load_excel_columns_typical(
        pred_path, [wc], target_month, periods_per_day
    )[wc]
    p_series = load_excel_columns_typical(
        pred_path, [pc], target_month, periods_per_day
    )[pc]

    phys = physical_df.copy()
    prc = price_df.copy()
    tm = str(target_month)

    pm = phys["month"].astype(str) == tm
    if not pm.any():
        raise ValueError(f"physical_df 中无月份 {tm}")
    sub = phys.loc[pm].sort_values("period")
    if len(sub) != periods_per_day:
        raise ValueError(
            f"{tm} physical_df 行数应为 {periods_per_day}，实际 {len(sub)}"
        )
    phys.loc[sub.index, "风电预测"] = (
        pd.to_numeric(w_series.reindex(range(periods_per_day)), errors="coerce")
        .to_numpy()
    )

    pm2 = prc["month"].astype(str) == tm
    if not pm2.any():
        raise ValueError(f"price_df 中无月份 {tm}")
    sub2 = prc.loc[pm2].sort_values("period")
    if len(sub2) != periods_per_day:
        raise ValueError(
            f"{tm} price_df 行数应为 {periods_per_day}，实际 {len(sub2)}"
        )
    prc.loc[sub2.index, "实时电价预测"] = (
        pd.to_numeric(p_series.reindex(range(periods_per_day)), errors="coerce")
        .to_numpy()
    )

    return phys, prc


def plot_physical_pred_vs_true_subplots(
    pred_path: Path,
    load_csv: Path,
    target_month: str,
    out_path: Path | None = None,
    show: bool = True,
):
    """
    三子图：系统负荷_pred vs 系统负荷；风电预测_pred vs 风电预测；光伏预测_pred vs 光伏预测。
    指标：负荷用 SMAPE；风/光用 MaxCap MAPE（与 notebook 回测一致）。
    """
    setup_matplotlib_cjk_font()
    pred_cols = [p for p, _, _ in PHYSICAL_PRED_VS_TRUE]
    true_cols = [t for _, t, _ in PHYSICAL_PRED_VS_TRUE]
    titles = [n for _, _, n in PHYSICAL_PRED_VS_TRUE]

    pred_map = load_excel_columns_typical(
        pred_path, pred_cols, target_month
    )
    true_map = load_csv_columns_typical(load_csv, true_cols, target_month)

    metric_fns = (calc_smape, calc_maxcap_mape, calc_maxcap_mape)
    n = 96
    x = np.arange(n)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, pc, tc, title, metric_fn in zip(
        axes, pred_cols, true_cols, titles, metric_fns
    ):
        pred_s = pred_map[pc].reindex(range(n))
        true_s = true_map[tc].reindex(range(n))
        pred_v = _series_as_float64(pred_s)
        true_v = _series_as_float64(true_s)
        ax.plot(
            x,
            true_v,
            label="真实（月典型）",
            color="black",
            linewidth=2.0,
            alpha=0.45,
        )
        ax.plot(
            x,
            pred_v,
            label="Excel 预测",
            color="#1f77b4",
            linewidth=1.5,
            linestyle="--",
        )
        ax.set_ylabel("MW")
        ax.set_title(f"{target_month} {title}")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        mask = np.isfinite(pred_v) & np.isfinite(true_v)
        if mask.any():
            acc = metric_fn(true_v[mask], pred_v[mask])
            ax.text(
                0.02,
                0.98,
                f"精度(约): {acc:.2f}%",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
            )
    axes[-1].set_xlabel("时段点（15min，0=00:00）")
    fig.suptitle(
        f"{target_month} 物理量：Excel 预测 vs 真实月典型",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_excel_april_combined_four_panels(
    pred_path: Path,
    load_csv: Path,
    target_month: str,
    out_path: Path | None = None,
    price_cutoff: float | None = 55.0,
    show: bool = True,
):
    """
    单图 4 子图：系统负荷 / 风电 / 光伏（Excel _pred vs CSV）+
    实时电价（price_renewable_high、low vs 聚合实时电价）。
    """
    setup_matplotlib_cjk_font()
    n = 96
    x = np.arange(n)

    pred_cols = [p for p, _, _ in PHYSICAL_PRED_VS_TRUE]
    true_cols = [t for _, t, _ in PHYSICAL_PRED_VS_TRUE]
    titles = [n for _, _, n in PHYSICAL_PRED_VS_TRUE]
    pred_map = load_excel_columns_typical(
        pred_path, pred_cols, target_month
    )
    true_map = load_csv_columns_typical(load_csv, true_cols, target_month)

    high, low = load_renewable_high_low_typical(pred_path, target_month)
    true_price = load_true_typical_price(load_csv, target_month)

    fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
    metric_fns = (calc_smape, calc_maxcap_mape, calc_maxcap_mape)

    for i in range(3):
        ax = axes[i]
        pc, tc, title, metric_fn = (
            pred_cols[i],
            true_cols[i],
            titles[i],
            metric_fns[i],
        )
        pred_s = pred_map[pc].reindex(range(n))
        true_s = true_map[tc].reindex(range(n))
        pred_v = _series_as_float64(pred_s)
        true_v = _series_as_float64(true_s)
        ax.plot(
            x,
            true_v,
            label="真实（月典型）",
            color="black",
            linewidth=2.0,
            alpha=0.45,
        )
        ax.plot(
            x,
            pred_v,
            label="Excel 预测",
            color="#1f77b4",
            linewidth=1.5,
            linestyle="--",
        )
        ax.set_ylabel("MW")
        ax.set_title(f"{target_month} {title}")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        mask = np.isfinite(pred_v) & np.isfinite(true_v)
        if mask.any():
            acc = metric_fn(true_v[mask], pred_v[mask])
            ax.text(
                0.02,
                0.98,
                f"精度(约): {acc:.2f}%",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
            )

    ax4 = axes[3]
    tp = _series_as_float64(true_price.reindex(range(n)))
    hp = _series_as_float64(high.reindex(range(n)))
    lp = _series_as_float64(low.reindex(range(n)))
    ax4.plot(
        x,
        tp,
        label="真实（月典型·实时电价）",
        color="black",
        linewidth=2.0,
        alpha=0.45,
    )
    ax4.plot(
        x,
        hp,
        label="price_renewable_high",
        color="#1f77b4",
        linewidth=1.5,
        linestyle="--",
    )
    ax4.plot(
        x,
        lp,
        label="price_renewable_low",
        color="#ff7f0e",
        linewidth=1.5,
        linestyle="--",
    )
    ax4.set_ylabel("元/MWh")
    ax4.set_title(f"{target_month} 实时电价（renewable high/low）")
    ax4.legend(loc="upper right", fontsize=9)
    ax4.grid(True, linestyle=":", alpha=0.5)
    lines = []
    for name, sv in (("high", hp), ("low", lp)):
        mask = np.isfinite(sv) & np.isfinite(tp)
        if mask.any():
            acc = calc_smape(tp[mask], sv[mask], cutoff=price_cutoff)
            lines.append(f"{name}: SMAPE≈{acc:.2f}% (cutoff={price_cutoff})")
    if lines:
        ax4.text(
            0.02,
            0.98,
            "\n".join(lines),
            transform=ax4.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
        )

    axes[-1].set_xlabel("时段点（15min，0=00:00）")
    fig.suptitle(
        f"{target_month} Excel 预测 vs 真实月典型（负荷/风/光 + 电价）",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def load_true_typical_price(
    load_csv: Path,
    target_month: str,
    price_col: str = "实时电价",
    periods_per_day: int = 96,
) -> pd.Series:
    df = pd.read_csv(load_csv, usecols=["timestamp1", price_col], low_memory=False)
    df["t"] = pd.to_datetime(df["timestamp1"], errors="coerce")
    df = df.dropna(subset=["t"])
    df = df[df["t"].dt.strftime("%Y-%m") == target_month]
    if df.empty:
        raise ValueError(f"负荷表中没有 {target_month} 的 {price_col} 数据。")
    df["period"] = df["t"].dt.hour * 4 + df["t"].dt.minute // 15
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    s = df.groupby("period")[price_col].mean()
    return s.reindex(range(periods_per_day))


def plot_pred_vs_true_typical(
    pred: pd.Series,
    true: pd.Series,
    title: str,
    out_path: Path | None = None,
    cutoff: float | None = 55.0,
    show: bool = True,
):
    """
    绘制预测 vs 真实典型曲线。若 out_path 给定则保存 PNG；show=True 时 plt.show()。
    返回 matplotlib Figure。
    """
    setup_matplotlib_cjk_font()
    n = len(pred)
    x = np.arange(n)
    pred_v = _series_as_float64(pred.reindex(range(n)))
    true_v = _series_as_float64(true.reindex(range(n)))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, true_v, label="真实（月典型）", color="black", linewidth=2.0, alpha=0.45)
    ax.plot(x, pred_v, label="历史预测", color="#1f77b4", linewidth=1.5, linestyle="--")
    ax.set_xlabel("时段点（15min，0=00:00）")
    ax.set_ylabel("元/MWh")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.5)

    mask = np.isfinite(pred_v) & np.isfinite(true_v)
    if mask.any():
        acc = calc_smape(true_v[mask], pred_v[mask], cutoff=cutoff)
        ax.text(
            0.02,
            0.98,
            f"SMAPE 精度(约, cutoff={cutoff}): {acc:.2f}%",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
        )

    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_renewable_high_low_vs_true_typical(
    high: pd.Series,
    low: pd.Series,
    true: pd.Series,
    title: str,
    out_path: Path | None = None,
    cutoff: float | None = 55.0,
    show: bool = True,
):
    """
    price_renewable_high / price_renewable_low 与聚合后的真实实时电价典型曲线对比。
    """
    setup_matplotlib_cjk_font()
    n = max(len(high), len(low), len(true))
    x = np.arange(n)
    tp = _series_as_float64(true.reindex(range(n)))
    hp = _series_as_float64(high.reindex(range(n)))
    lp = _series_as_float64(low.reindex(range(n)))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(
        x,
        tp,
        label="真实（月典型·实时电价）",
        color="black",
        linewidth=2.0,
        alpha=0.45,
    )
    ax.plot(
        x,
        hp,
        label="price_renewable_high",
        color="#1f77b4",
        linewidth=1.5,
        linestyle="--",
    )
    ax.plot(
        x,
        lp,
        label="price_renewable_low",
        color="#ff7f0e",
        linewidth=1.5,
        linestyle="--",
    )
    ax.set_xlabel("时段点（15min，0=00:00）")
    ax.set_ylabel("元/MWh")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.5)

    lines = []
    for name, sv in (("high", hp), ("low", lp)):
        mask = np.isfinite(sv) & np.isfinite(tp)
        if mask.any():
            acc = calc_smape(
                tp[mask],
                sv[mask],
                cutoff=cutoff,
            )
            lines.append(f"{name}: SMAPE≈{acc:.2f}% (cutoff={cutoff})")
    if lines:
        ax.text(
            0.02,
            0.98,
            "\n".join(lines),
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.35),
        )

    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
