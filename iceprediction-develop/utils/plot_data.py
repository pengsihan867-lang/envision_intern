from matplotlib import pyplot as plt


def plot_df(data_farm_BJ, farm_n):
    fig, ax = plt.subplots(5, 1, sharex="all", figsize=(20, 12))

    if 'pred_frozen' in data_farm_BJ:
        data_farm_BJ[['is_frozen', 'pred_frozen']].plot(ax=ax[1],)
    else:
        data_farm_BJ[['is_frozen']].plot(ax=ax[1])
    fig = data_farm_BJ.loc[:,
                 [
            'ACTUAL_POWER',
            'THEORY_POWER',
    #         'is_frozen',
    #         'pred_frozen',
    #         'is_frozen',
    #         'UPLOAD',
    #         'SHORT_PREFER',
    #         'PRE_SHORT_PREFER',
                 ]].plot(title='%s场站D+1功率对比' % (farm_n),
                                                ax=ax[0],
                                                style=['', '', '--', '-.', '--','--', 'o', 'o'],
                                                linewidth=2.5,
                                                fontsize=14,
                                                grid=True,
                                                secondary_y=['is_frozen', 'pred_frozen',])
    fig.title.set_size(12)
    ax[0].fill_between(data_farm_BJ.index, data_farm_BJ.ACTUAL_POWER, data_farm_BJ.THEORY_POWER, where=data_farm_BJ.THEORY_POWER>data_farm_BJ.ACTUAL_POWER,
        color="#f8f2e4");

    fig = data_farm_BJ.loc[:,
                 [
            'HRES_ICE2',
    #           'AI_WEATHER1_TMP',
              'EC_TMP',
              'GFS_RH',
    #           'ENS_IR'
                 ]].plot(title='%s场站D+1气象预测' % (farm_n),
                                                ax=ax[2],
                                                style=['o', '--', '--', '-.', '--','--', 'o', 'o'],
                                                linewidth=2.5,
                                                fontsize=14,
                                                grid=True,
                                                secondary_y=['HRES_ICE2'],
                                                )
    fig.title.set_size(12)
    # fig.legend(loc='upper right')

    fig = data_farm_BJ.loc[:,
                 [
              'ENS_IR'
                 ]].plot(title='%s场站D+1辐照预测' % (farm_n),
                                                ax=ax[3],
                                                style=['--', ],
                                                linewidth=2.5,
                                                fontsize=14,
                                                grid=True,
                                                secondary_y=[])
    fig.title.set_size(12)

    fig = data_farm_BJ.loc[:,
                 [
            'EC_RAINFALL',
                 ]].plot(title='%s场站D+1降水预测' % (farm_n),
                                                ax=ax[4],
                                                style=['--', '--', '--', '-.', '--','--', 'o', 'o'],
                                                linewidth=2.5,
                                                fontsize=14,
                                                grid=True,
                                                secondary_y=[])
    fig.title.set_size(12)