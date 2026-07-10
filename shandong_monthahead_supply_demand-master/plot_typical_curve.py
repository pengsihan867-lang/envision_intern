import time
import pandas as pd
import numpy as np
import chinese_calendar as calendar
import matplotlib.pyplot as plt
import matplotlib.dates as md
import seaborn as sns
from loguru import logger
from dateutil.relativedelta import relativedelta
from load_data import LoadData, LoadTypicalData

sns.set()
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def plot_month_typical(target, year, save=False):
    """
    绘制指定年的月典型曲线对比图
    :param target: 供需类型
    :param year:
    :param save:
    :return:
    """
    '真值数据'
    data_end = pd.to_datetime(time.strftime('%Y-%m-%d'))
    data_src = LoadData(target, 'moment', data_end, 10000)
    true_df = data_src.create_train_data()[['timestamp', 'target']]
    true_df = true_df.rename(columns={'target': f'{target}'})
    '时间筛选'
    use_df = true_df.loc[(true_df['timestamp'] >= pd.to_datetime(f'{year}-01-01')) &
                         (true_df['timestamp'] < pd.to_datetime(f'{year + 1}-01-01'))].copy()
    use_df['month'] = use_df['timestamp'].dt.month
    use_df['date'] = use_df['timestamp'].dt.date
    use_df['period'] = use_df['timestamp'].apply(lambda x: x.hour * 4 + x.minute // 15)
    '检查每月数据情况'
    mean_df = use_df.groupby(['month', 'period']).mean().reset_index()
    for i in range(12):
        month_df = use_df.loc[use_df['month'] == (i + 1)]
        month_date = month_df['date'].unique()
        if len(month_date) == 0:  # 无该月,典型曲线为0
            exist_month = use_df['month'].unique()
            temp_df = mean_df.loc[mean_df['month'] == exist_month[-1]].copy()
            temp_df['month'] = i + 1
            temp_df[target] = np.nan
            mean_df = pd.concat([mean_df, temp_df], ignore_index=True)
        elif len(month_date) < 21:  # 缺失天数超过21,典型曲线为0
            mean_df.loc[mean_df['month'] == (i + 1), target] = np.nan
        mean_df.loc[mean_df['month'] == (i + 1), 'period'] = pd.date_range(pd.to_datetime(f'{year}-01-01'),
                                                                           freq='15min', periods=96)
    '数据处理'
    mean_df = mean_df.sort_values(by=['month', 'period'])
    mean_df['period'] = (pd.to_datetime(mean_df['period'])).dt.strftime('%H:%M')
    mean_df[f'{target}'] = mean_df[f'{target}'].round(2)
    '绘制典型曲线图'
    # Plot each year's time series in its own facet
    sns.set_theme(style="whitegrid", font="SimHei", font_scale=0.9)

    g = sns.relplot(
        data=mean_df,
        x="period", y=target, col="month", hue="month",
        kind="line", palette="crest", linewidth=3, zorder=6,
        col_wrap=3, height=2, aspect=1.5, legend=False,
    )

    # Iterate over each subplot to customize further
    for month, ax in g.axes_dict.items():
        # Add the title as an annotation within the plot
        ax.text(.70, .90, f'{year}/{month:0>2d}', transform=ax.transAxes, fontweight="bold", fontsize=14)

        # Plot every month's time series in the background
        sns.lineplot(
            data=mean_df, x="period", y=target, units="month",
            estimator=None, color=".7", linewidth=1, ax=ax,
        )

    # Reduce the frequency of the x axis ticks
    # ax.set_xticks(ax.get_xticks()[1:-1])
    ax.set_xlim(ax.get_xticks()[0], ax.get_xticks()[-1])
    ax.set_xticks([24, 48, 72, 95])
    if target == 'demand':
        ax.set_ylim(30000, 90000)
        ax.set_yticks(list(range(30000, 91000, 15000)))
    elif target == 'transmit':
        ax.set_ylim(0, 25000)
        ax.set_yticks(list(range(0, 26000, 5000)))

    # Tweak the supporting aspects of the plot
    # g.set_titles(f"山西{year}每月典型曲线")
    g.set_titles(f"")
    g.set_axis_labels("", f"{target}(MW)")
    g.tight_layout()

    '保存'
    if save:
        # mean_df.to_csv(f'typical_results/{year}_typical_df.csv', index=False, encoding='utf-8-sig')
        plt.savefig(f'figures/{year}_month_typical_{target}.png', dpi=300, bbox_inches='tight')

    plt.show()


def plot_month_daily_curve(target, year, save=False):
    """
    绘制指定年的月内所有曲线和月典型曲线
    :param target:
    :param year:
    :param save:
    :return:
    """
    '真值数据'
    data_end = pd.to_datetime(time.strftime('%Y-%m-%d')) + pd.Timedelta('1d')
    data_src = LoadData(target, 'moment', data_end, 10000)
    true_df = data_src.create_train_data()[['timestamp', 'target']]
    true_df = true_df.rename(columns={'target': f'{target}'})
    '时间筛选'
    use_df = true_df.loc[(true_df['timestamp'] >= pd.to_datetime(f'{year}-01-01')) &
                         (true_df['timestamp'] < pd.to_datetime(f'{year + 1}-01-01'))].copy()
    use_df['month'] = use_df['timestamp'].dt.month
    use_df['date'] = use_df['timestamp'].dt.date
    use_df['period'] = use_df['timestamp'].apply(lambda x: x.hour * 4 + x.minute // 15)
    '法定节假日'
    use_df['is_workday'] = use_df['timestamp'].apply(lambda x: calendar.is_workday(x))
    use_df['is_holiday'] = use_df['timestamp'].apply(lambda x: calendar.get_holiday_detail(x)[1]).fillna(0)
    use_df.loc[use_df['is_holiday'] != 0, 'is_holiday'] = 1
    '检查每月数据情况'
    mean_df = use_df.groupby(['month', 'period']).mean().reset_index()
    for i in range(12):
        month_df = use_df.loc[use_df['month'] == (i + 1)]
        month_date = month_df['date'].unique()
        if len(month_date) == 0:  # 无该月,典型曲线为0
            exist_month = use_df['month'].unique()
            temp_df = mean_df.loc[mean_df['month'] == exist_month[-1]].copy()
            temp_df['month'] = i + 1
            temp_df[target] = np.nan
            mean_df = pd.concat([mean_df, temp_df], ignore_index=True)
        elif len(month_date) < 21:  # 缺失天数超过21,典型曲线为0
            mean_df.loc[mean_df['month'] == (i + 1), target] = np.nan
        mean_df.loc[mean_df['month'] == (i + 1), 'period'] = pd.date_range(pd.to_datetime(f'{year}-01-01'),
                                                                           freq='15min', periods=96)
    '数据处理'
    mean_df = mean_df.sort_values(by=['month', 'period'])
    mean_df['period'] = (pd.to_datetime(mean_df['period'])).dt.strftime('%H:%M')
    mean_df[f'{target}'] = mean_df[f'{target}'].round(2)
    '绘制典型曲线图'
    # Plot each year's time series in its own facet
    sns.set_theme(style="whitegrid", font="SimHei", font_scale=0.9)

    g = sns.relplot(
        data=mean_df,
        x="period", y=target, col="month", hue="month",
        kind="line", palette="crest", linewidth=3, zorder=6,
        col_wrap=3, height=2, aspect=1.5, legend=False,
    )

    # Iterate over each subplot to customize further
    for month, ax in g.axes_dict.items():
        # Add the title as an annotation within the plot
        ax.text(.70, .90, f'{year}/{month:0>2d}', transform=ax.transAxes, fontweight="bold", fontsize=14)
        # Plot every month's time series in the background
        plot_df = use_df.loc[use_df['month'] == month]
        if plot_df is not None:
            for date, group in plot_df.groupby('date'):
                if group['is_holiday'].all() == 1:
                    color = ".3"
                else:
                    color = '.7'
                sns.lineplot(
                    data=group, x="period", y=target, units="date",
                    estimator=None, color=color, linewidth=1, ax=ax,
                )

    # Reduce the frequency of the x axis ticks
    # ax.set_xticks(ax.get_xticks()[1:-1])
    ax.set_xlim(ax.get_xticks()[0], ax.get_xticks()[-1])
    ax.set_xticks([24, 48, 72, 95])
    if target == 'demand':
        ax.set_ylim(30000, 90000)
        ax.set_yticks(list(range(30000, 91000, 15000)))
    elif target == 'transmit':
        ax.set_ylim(0, 25000)
        ax.set_yticks(list(range(0, 26000, 5000)))

    # Tweak the supporting aspects of the plot
    # g.set_titles(f"甘肃{year}每月典型曲线")
    g.set_titles(f"")
    g.set_axis_labels("", f"{target}(MW)")
    g.tight_layout()

    '保存'
    if save:
        # mean_df.to_csv(f'typical_results/{year}_typical_df_1.csv', index=False, encoding='utf-8-sig')
        plt.savefig(f'figures/{year}_month_{target}.png', dpi=300, bbox_inches='tight')

    plt.show()


def get_time_info(input_df):
    """
    获取时间信息
    :return:
    """
    df = input_df.copy()
    df['year'] = df['timestamp'].dt.year
    df['month'] = df['timestamp'].dt.month
    df['day'] = df['timestamp'].dt.day
    df['period'] = df['timestamp'].apply(lambda x: x.hour * 4 + x.minute // 15)
    df['time'] = df['timestamp'].dt.strftime('%Y-%m')

    return df


def compare_predict_results(target='demand', year=2022, month=6):
    """
    比较典型曲线预测结果
    :return:
    """
    data_end = pd.to_datetime(time.strftime('%Y-%m-%d'))
    data_src = LoadData(target, 'moment', data_end, 10000)
    true_df = data_src.create_train_data()[['timestamp', 'target']]
    true_df = true_df.rename(columns={'target': f'{target}'})

    '筛选时间'
    use_df = true_df.loc[true_df['timestamp'] >= pd.to_datetime('2021-01-01')]
    use_df = get_time_info(use_df)

    '原始数据对比'
    df1 = use_df.loc[(use_df['year'] == (year - 1)) & (use_df['month'] == (month - 1))].copy()
    df1['timestamp'] = df1['timestamp'].apply(lambda x: x + relativedelta(years=1))
    df2 = use_df.loc[(use_df['year'] == (year - 0)) & (use_df['month'] == (month - 1))]
    save_cols = ['timestamp', target]
    merge_df_1 = pd.merge(df1[save_cols], df2[save_cols], how='outer', on=['timestamp'],
                          suffixes=[f'_{year-1}_{month-1}', f'_{year}_{month-1}'])
    merge_df_2 = merge_df_1.iloc[-96][['timestamp']]
    merge_df_2['timestamp'] += pd.Timedelta('1d')
    merge_df_1 = pd.concat([merge_df_1, merge_df_2], ignore_index=True)
    merge_df_1 = merge_df_1.sort_values('timestamp').set_index('timestamp')
    merge_df_1.plot(figsize=(16, 4))
    plt.savefig(f'figures/{year}_{month}_daily_{target}.png', dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()

    '输入对比'
    merge_df_2 = merge_df_1.copy()
    merge_df_2['period'] = merge_df_2.index.to_series().apply(lambda x: x.hour * 4 + x.minute // 15)
    input_month = merge_df_2.index[0].strftime('%Y-%m')

    merge_df_2 = merge_df_2.loc[merge_df_2.index.day <= 15].copy()
    typical_input = merge_df_2.groupby('period').mean()
    typical_input.plot()
    plt.title(f'{input_month}前15天典型曲线')
    plt.savefig(f'figures/{year}_{month}_{target}_input.png', dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()

    '真值及真值合并'
    merge_df_3 = typical_input.copy()
    df3 = use_df.loc[(use_df['year'] == (year - 1)) & (use_df['month'] == month)].copy()
    merge_df_3[f'{target}_{year - 1}_{month}'] = df3.groupby('period').mean()[f'{target}'].values

    df4 = pd.read_csv(f'results/xgb_typical/month_typical_{target}.csv', parse_dates=['timestamp', 'forecast_time'])
    merge_df_3[f'{target}_{year}_{month}'] = df4.loc[df4['timestamp'].dt.month == month, f'{target}_pred'].values

    # merge_df_3[[f'{target}_{year-1}_{month-1}', f'{target}_{year-1}_{month}']].plot()
    # plt.title(f'{year-1}_{month-1}对照结果')
    # plt.show()

    '输入典型曲线比例'
    temp_df = typical_input.copy()
    rate = 24
    temp_df['timestamp'] = pd.date_range(pd.to_datetime('2022-01-01'), freq='15min', periods=96)
    temp_df = temp_df.set_index('timestamp').resample(f'{15 * rate}min').mean()
    a = temp_df[f'{target}_{year-1}_{month-1}'].repeat(rate).values
    b = temp_df[f'{target}_{year}_{month-1}'].repeat(rate).values
    ratio = b / a
    last_df = merge_df_3[f'{target}_{year - 1}_{month}']
    adjust_df = last_df * ratio
    adjust_df.to_csv(f'figures/{target}_{year}_{month}.csv')

    merge_df_3[f'{target}_{year}_{month}_naive'] = adjust_df

    merge_df_3[[f'{target}_{year}_{month-1}', f'{target}_{year}_{month}', f'{target}_{year}_{month}_naive']].plot()
    plt.title(f'{year}_{month}预测结果')
    plt.show()


    pass


def plot_typical_curve(target='demand'):
    """
    绘制每年的典型曲线
    :return:
    """
    '获取典型曲线'
    data_end = pd.to_datetime(time.strftime('%Y-%m-%d')) + pd.Timedelta('1d')
    data_src = LoadTypicalData(target, 'moment', data_end, 10000)
    true_df = data_src.create_typical_data()[['month', 'period', f'{target}_pred']].copy()
    true_df.columns = ['timestamp', 'period', f'{target}']

    '展开为每年每月'
    true_df = true_df.loc[true_df['timestamp'] >= "2021-01"]
    true_df['year'] = pd.to_datetime(true_df['timestamp']).dt.year
    true_df['month'] = pd.to_datetime(true_df['timestamp']).dt.month
    years = true_df['year'].unique()

    year_df = pd.DataFrame()
    for i, year in enumerate(years):
        temp_df = true_df[true_df['year'] == year]
        temp_df = temp_df[['month', 'period', f'{target}']]
        temp_df = temp_df.rename(columns={f'{target}': f'{target}_{year}'})
        year_df = pd.merge(year_df, temp_df, on=['month', 'period'], how='outer') if i > 0 else temp_df
    year_df = year_df.sort_values(['month', 'period'])

    '读取获取预测曲线'
    pred_df = pd.read_csv('results/shandong_typical_pred.csv', parse_dates=['timestamp'])
    pred_df['period'] = pred_df['timestamp'].apply(lambda x: x.hour * 4 + x.minute // 15)
    pred_df = pred_df[['timestamp', 'period', f'{target}_pred']].copy()

    pred_df = pred_df.loc[pred_df['timestamp'].dt.year >= year]
    pred_df = pred_df.drop_duplicates(subset=['timestamp'], keep='last')
    pred_df['timestamp'] = pred_df['timestamp'].dt.month
    pred_df.columns = ['month', 'period', f'{target}_{year}_pred']

    '合并数据'
    merge_df = pd.merge(year_df, pred_df, on=['month', 'period'], how='outer')

    # '读取人工调整曲线'
    # adjust_df = pd.read_csv('results/shandong_typical_202207.csv', parse_dates=['timestamp'])
    # merge_df[f'{target}_2022_naive'] = None
    # merge_df.loc[merge_df['month'] == 7, f'{target}_2022_naive'] = adjust_df[f'{target}_pred'].values

    '绘图'
    plot_df = merge_df.copy()
    plot_df = plot_df.drop(columns=['month', 'period'])
    plot_df.plot(figsize=(16, 4))
    plt.xticks(np.arange(0, 12 * 96, 96), list(range(1, 13)))
    plt.title(f'{target}')
    plt.xlabel('月份')
    plt.legend()

    plt.savefig(f'figures/历史典型对比_{target}_1.png', dpi=300, bbox_inches='tight')
    # plt.show()

    pass


if __name__ == "__main__":

    # '月典型曲线'
    # plot_month_typical(target='transmit', year=2020, save=True)

    '月内所有曲线和月典型曲线'
    # plot_month_daily_curve(target='demand', year=2022, save=True)
    # plot_month_daily_curve(target='transmit', year=2022, save=True)

    # '对比原始曲线'
    # compare_predict_results(target='demand', year=2022, month=7)
    # compare_predict_results(target='transmit', year=2022, month=7)

    # '绘制预测对比曲线'
    plot_typical_curve(target='demand')
    plot_typical_curve(target='transmit')

    pass
