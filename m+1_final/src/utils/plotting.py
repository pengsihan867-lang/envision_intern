# matplotlib 绘图与回测指标
from pathlib import Path
from typing import Any, Callable, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

# 与 setup_matplotlib_cjk_font 默认列表保持一致，便于测试或外部读取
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
    candidates: Optional[list[str]] = None,
    fallback: str = "DejaVu Sans",
):
    """
    将 matplotlib 无衬线字体设为系统中可用的中文字体，避免中文乱码。
    需在 import pyplot 之后调用一次即可作用于后续绘图。

    Returns:
        实际选用的字体名称。
    """
    from matplotlib import font_manager

    cand = candidates if candidates is not None else MATPLOTLIB_CJK_FONT_CANDIDATES
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in cand if n in installed), fallback)
    plt.rcParams["font.sans-serif"] = [chosen]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def merge_year_curve_pred_true(
    pred_source: pd.DataFrame,
    pred_col: str,
    true_col_name: str,
    month_list: list[str],
    true_typical_df: pd.DataFrame,
):
    """
    将预测结果与真实月典型曲线按 month+period 对齐，并限制在 month_list 内。
    """
    true_sub = true_typical_df[["month", "period", true_col_name]].rename(
        columns={true_col_name: "true"}
    )
    merged = pred_source.merge(true_sub, on=["month", "period"], how="inner")
    merged = (
        merged[merged["month"].isin(month_list)]
        .sort_values(["month", "period"])
        .reset_index(drop=True)
    )
    return merged


def _month_ticks_year_curve(merged: pd.DataFrame):
    m = merged.groupby("month", sort=True).head(1).index.values
    return m, merged.loc[m, "month"].values


def plot_monthly_typical_panels(
    panels: list[tuple[str, pd.DataFrame, str, str, str]],
    month_list: list[str],
    true_typical_df: pd.DataFrame,
    *,
    figsize: tuple[float, float] = (50, 40),
    hspace: float = 0.4,
    log: Optional[Any] = None,
):
    """
    将多组「预测 vs 真实」月典型曲线画在一张图的纵向子图中。

    panels 每项为 (标题, 预测 DataFrame, 预测列名, 真实列名, Y 轴单位说明)。
    真实列须存在于 true_typical_df 中。
    """
    log = log or logger
    if not panels:
        log.warning("plot_monthly_typical_panels: panels 为空，跳过绘图")
        return

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=figsize, sharex=False)
    if n == 1:
        axes = [axes]

    for ax, (title, pred_src, pred_col, true_col, ylabel) in zip(axes, panels):
        merged = merge_year_curve_pred_true(
            pred_src, pred_col, true_col, month_list, true_typical_df
        )
        if merged.empty:
            log.warning(f"【{title}】无重叠数据，跳过")
            ax.set_title(f"【{title}】无数据", fontsize=12)
            continue
        ax.plot(merged["true"].values, label="真实值", color="black", linewidth=2.0, alpha=0.35)
        ax.plot(merged[pred_col].values, label="预测值", color="#1f77b4", linewidth=1.2, linestyle="--")
        ax.set_title(f"【{title}】典型曲线预测对比", fontsize=13)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
        mi, labels = _month_ticks_year_curve(merged)
        ax.set_xticks(mi)
        ax.set_xticklabels(labels, rotation=45, fontsize=8)

    plt.subplots_adjust(hspace=hspace)
    plt.tight_layout()
    plt.show()


def forecast_start_idx_from_month(
    df: pd.DataFrame,
    month_col: str,
    forecast_month: str,
) -> int:
    """
    返回 ``forecast_month``（YYYY-MM）在 ``df`` 中首次出现的行下标，供 ``plot_curve(..., forecast_start_idx=...)`` 使用。
    """
    if month_col not in df.columns:
        raise ValueError(f"DataFrame 缺少列: {month_col}")
    m = df[month_col].astype(str)
    mask = m == str(forecast_month)
    if not mask.any():
        raise ValueError(f"列 {month_col} 中不存在月份 {forecast_month}")
    return int(np.argmax(mask.to_numpy()))


def plot_curve(
    df: pd.DataFrame,
    plot_cols: list[str],
    ax: Any,
    x_label: str,
    use_pandas_index_like: bool = False,
    title: Optional[str] = None,
    plot_vline: bool = True,
    loc_legend: str = "upper left",
    style: Optional[list[str]] = None,
    width: float = 1.5,
    size: float = 12,
    forecast_start_idx: Optional[int] = None,
    forecast_linestyle: str = "-.",
):
    """
    在 ``ax`` 上绘制多条曲线。

    - 默认整段一种线型；若 ``style`` 为长度与 ``plot_cols`` 对应的线型列表则按列使用。
    - 若给定 ``forecast_start_idx``：该下标之前（含前一时刻衔接点）为 **历史**，用实线 ``-``；
      从 ``forecast_start_idx-1`` 起为 **预测目标月及之后**，用 ``forecast_linestyle``（默认 ``-.``，即实线+虚线相间）。

    ``x_label``：用于横轴刻度标签的列名；``use_pandas_index_like=True`` 时用该列在行位置的取值标刻度。
    """
    period = 96
    data_len = df.shape[0]
    x = np.arange(data_len)

    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color") or [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
    ]

    for i, col in enumerate(plot_cols):
        if col not in df.columns:
            raise ValueError(f"DataFrame 缺少列: {col}")
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        color = colors[i % len(colors)]

        if forecast_start_idx is not None and 0 < forecast_start_idx < data_len:
            ax.plot(
                x[:forecast_start_idx],
                y[:forecast_start_idx],
                linewidth=width,
                linestyle="-",
                label=col,
                color=color,
            )
            ax.plot(
                x[forecast_start_idx - 1 :],
                y[forecast_start_idx - 1 :],
                linewidth=width,
                linestyle=forecast_linestyle,
                color=color,
                label="_nolegend_",
            )
        elif forecast_start_idx is not None and forecast_start_idx <= 0:
            ax.plot(
                x,
                y,
                linewidth=width,
                linestyle=forecast_linestyle,
                label=col,
                color=color,
            )
        elif forecast_start_idx is not None and forecast_start_idx >= data_len:
            ls = style[i] if style and i < len(style) else "-"
            ax.plot(x, y, linewidth=width, linestyle=ls, label=col, color=color)
        else:
            if style is not None and i < len(style):
                ls = style[i]
            else:
                ls = "-"
            ax.plot(x, y, linewidth=width, linestyle=ls, label=col, color=color)

    if plot_vline:
        vx = np.arange(0, period * (int(data_len / period) + 1), period)
        stack = np.column_stack(
            [
                pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
                for c in plot_cols
            ]
        )
        ymin = float(np.nanmin(stack))
        ymax = float(np.nanmax(stack))
        if not np.isfinite(ymin) or not np.isfinite(ymax):
            ymin, ymax = 0.0, 1.0
        elif ymin == ymax:
            ymax = ymin + 1.0
        ax.vlines(
            vx,
            ymin=ymin,
            ymax=ymax,
            linewidth=0.5,
            linestyles="dashed",
            color="b",
            alpha=0.35,
        )

    ax.set_title(title, fontsize=size)
    ax.legend(loc=loc_legend, prop={"size": size - 1})
    ax.tick_params(axis="y", labelsize=size)

    if use_pandas_index_like:
        if x_label not in df.columns:
            raise ValueError(f"DataFrame 缺少 x_label 列: {x_label}")
        x_ticks = ax.get_xticks()
        x_ticks = [int(t) for t in x_ticks if t in range(len(df))]
        labels = df[x_label].iloc[x_ticks].to_list()
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(labels, fontsize=size, rotation=0)
    else:
        if x_label not in df.columns:
            raise ValueError(f"DataFrame 缺少 x_label 列: {x_label}")
        dates = df[x_label].unique()
        tick_pos = np.arange(0, data_len, period)
        labels = list(dates[: len(tick_pos)])
        if len(labels) < len(tick_pos):
            labels.extend([""] * (len(tick_pos) - len(labels)))
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(labels, fontsize=size, rotation=0)


def _stack_month_column(
    df: pd.DataFrame,
    value_col: str,
    month_list: list[str],
    periods: int = 96,
) -> tuple[np.ndarray, list[str]]:
    """按 ``month_list`` 顺序拼接各月 ``period=0..periods-1`` 的列值。"""
    if value_col not in df.columns:
        raise ValueError(f"DataFrame 缺少列: {value_col}")
    parts: list[np.ndarray] = []
    row_months: list[str] = []
    for m in month_list:
        sub = df[df["month"].astype(str) == str(m)]
        if sub.empty:
            arr = np.full(periods, np.nan, dtype=np.float64)
        else:
            s = (
                sub.sort_values("period")
                .drop_duplicates(subset=["period"], keep="last")
                .set_index("period")[value_col]
                .reindex(range(periods))
            )
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        parts.append(arr)
        row_months.extend([str(m)] * periods)
    return np.concatenate(parts), row_months


def _first_index_for_month(month_rows: list[str], forecast_month: str) -> int:
    fm = str(forecast_month)
    for i, m in enumerate(month_rows):
        if m == fm:
            return i
    return len(month_rows)


def _plot_true_pred_split_ax(
    ax: Any,
    x: np.ndarray,
    true_y: np.ndarray,
    pred_y: np.ndarray,
    split_idx: int,
    title: str,
    ylabel: str,
    month_list: list[str],
    periods: int,
    *,
    legend_loc: str = "upper left",
    fontsize: int = 10,
):
    n = len(x)
    if n == 0:
        ax.set_title(title)
        return
    if split_idx > 0:
        ax.plot(
            x[:split_idx],
            true_y[:split_idx],
            color="black",
            linewidth=2.0,
            alpha=0.45,
            label="真实（月典型）",
        )
    if split_idx < n:
        lbl_true = "真实（月典型）" if split_idx == 0 else "_nolegend_"
        ax.plot(
            x[split_idx:],
            true_y[split_idx:],
            color="black",
            linewidth=2.0,
            alpha=0.45,
            label=lbl_true,
        )
        ax.plot(
            x[split_idx:],
            pred_y[split_idx:],
            color="#1f77b4",
            linewidth=1.5,
            linestyle="--",
            label="预测",
        )
    ax.set_title(title, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize - 1)
    ax.legend(loc=legend_loc, fontsize=fontsize - 2)
    ax.grid(True, linestyle=":", alpha=0.5)
    tick_pos = np.arange(0, n, periods)
    labels: list[str] = []
    for pos in tick_pos:
        mi = pos // periods
        labels.append(month_list[mi] if mi < len(month_list) else "")
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(labels, fontsize=fontsize - 2, rotation=25)
    stack = np.column_stack(
        [true_y.astype(np.float64), pred_y.astype(np.float64)]
    )
    ymin = float(np.nanmin(stack))
    ymax = float(np.nanmax(stack))
    if np.isfinite(ymin) and np.isfinite(ymax):
        if ymin == ymax:
            ymax = ymin + 1.0
        for vx in tick_pos[1:]:
            if vx < n:
                ax.vlines(
                    vx,
                    ymin,
                    ymax,
                    colors="b",
                    linestyles="--",
                    linewidth=0.5,
                    alpha=0.35,
                )


def plot_four_panels_true_pred_by_forecast_month(
    true_typical_df: pd.DataFrame,
    physical_df: pd.DataFrame,
    price_df: pd.DataFrame,
    month_list: list[str],
    forecast_month: str,
    *,
    periods_per_day: int = 96,
    figsize: tuple[float, float] = (14, 13),
    out_path: Optional[Union[str, Path]] = None,
    show: bool = True,
):
    """
    四子图（自上而下）：实时电价、风电预测、光伏预测、系统负荷。

    ``forecast_month`` **之前**：仅绘制真实月典型（实线 ``-``）。
    自 ``forecast_month`` **起**：真实（实线）与预测（虚线 ``--``）同图对比。
    """
    setup_matplotlib_cjk_font()
    if not month_list:
        raise ValueError("month_list 为空")

    panels: list[tuple[str, str, str, str, pd.DataFrame]] = [
        ("实时电价", "元/MWh", "实时电价", "实时电价预测", price_df),
        ("风电预测", "MW", "风电预测", "风电预测", physical_df),
        ("光伏预测", "MW", "光伏预测", "光伏预测", physical_df),
        ("系统负荷", "MW", "系统负荷", "负荷预测", physical_df),
    ]

    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
    split_idx = 0

    for ax_i, (ax, (stitle, ylabel, true_col, pred_col, pred_src)) in enumerate(
        zip(axes, panels)
    ):
        true_y, months_row = _stack_month_column(
            true_typical_df, true_col, month_list, periods_per_day
        )
        pred_y, _ = _stack_month_column(
            pred_src, pred_col, month_list, periods_per_day
        )
        if len(true_y) != len(pred_y):
            raise ValueError(f"「{stitle}」真实与预测序列长度不一致")
        x = np.arange(len(true_y))
        if ax_i == 0:
            split_idx = _first_index_for_month(months_row, forecast_month)
        _plot_true_pred_split_ax(
            ax,
            x,
            true_y,
            pred_y,
            split_idx,
            stitle,
            ylabel,
            month_list,
            periods_per_day,
        )

    fig.suptitle(
        f"{forecast_month} 前：仅真实（—）；自 {forecast_month} 起：真实（—）+ 预测（--）",
        fontsize=12,
        y=1.01,
    )
    axes[-1].set_xlabel("月份起点（每格 96 个 15min 点）", fontsize=10)
    fig.tight_layout()
    if out_path is not None:
        outp = Path(out_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outp, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def calc_smape(
    y_true: Any, y_pred: Any, cutoff: Optional[float] = None
):
    """
    SMAPE 风格精度（100 分制）：数值越高表示越接近。
    cutoff 为低价截断阈值（用于实时电价等）。
    """
    yt = np.asarray(y_true, dtype=float).copy()
    yp = np.asarray(y_pred, dtype=float).copy()
    if cutoff is not None:
        yt[yt <= cutoff] = cutoff
        yp[yp <= cutoff] = cutoff
    eps = np.finfo(np.float64).eps
    denom = (np.abs(yt) + np.abs(yp)) / 2.0 + eps
    return 100.0 - np.mean(np.abs(yt - yp) / denom) * 100.0


def calc_maxcap_mape(y_true: Any, y_pred: Any):
    """
    风电 / 光伏精度（100 分制）：分母为 max(y_true) 与 1 的较大者。
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = max(np.max(yt), 1.0)
    return 100.0 - np.mean(np.abs(yt - yp) / denom) * 100.0


def print_backtest(
    name: str,
    merged: pd.DataFrame,
    pred_col: str,
    metric_fn: Callable[..., float],
    log: Optional[Any] = None,
):
    """
    对单指标 merged 表打印整体精度与分月明细。
    """
    log = log or logger
    acc_all = metric_fn(merged["true"].values, merged[pred_col].values)
    rows = []
    for m, g in merged.groupby("month"):
        rows.append(
            {
                "月份": m,
                "精度": round(
                    metric_fn(g["true"].values, g[pred_col].values),
                    2,
                ),
            }
        )
    log.info(f"\n{'=' * 55}")
    log.info(f"【{name}】回测精度")
    log.info(pd.DataFrame(rows).to_string(index=False))
    log.info(f"整体精度: {acc_all:.2f}%")


def run_backtest_reports(
    backtest_configs: list[
        tuple[str, pd.DataFrame, str, str, Callable[..., float]]
    ],
    month_list: list[str],
    true_typical_df: pd.DataFrame,
    log: Optional[Any] = None,
):
    """
    按 backtest_configs 逐项合并真实值、筛 month_list，并调用 print_backtest。

    每项为 (名称, 预测表, 预测列名, 真实列名, 指标函数)。
    """
    log = log or logger
    for name, pred_source, pred_col, true_col, metric_fn in backtest_configs:
        true_sub = true_typical_df[["month", "period", true_col]].rename(
            columns={true_col: "true"}
        )
        merged = pred_source.merge(true_sub, on=["month", "period"], how="inner")
        merged = merged[merged["month"].isin(month_list)]
        print_backtest(name, merged, pred_col, metric_fn, log=log)
