import numpy as np
import pandas as pd
from datetime import timedelta
import torch.utils.data


class custom_dset_train_test(torch.utils.data.Dataset):
    def __init__(self,
                 date_list,
                 input_vars,
                 output_vars,
                 site_name_list=[],
                 fcst_days=1,
                 history_days=1,
                 target=True,
                 all_site_data=None
                 ):
        """
        sample generator
        """        
        self.fcst_days = fcst_days
        self.date_list = date_list
        self.input_vars = input_vars
        self.output_vars = output_vars
        self.site_name_list = site_name_list
        self.history_days = history_days
        self.target = target
        self.all_site_data = all_site_data

    def __getitem__(self, index, time=None):

        init_time = time or self.date_list[index]
        data = self.all_site_data[self.site_name_list]

        data_history = data.loc[init_time.strftime('%Y-%m-%d'), self.input_vars].values
        df_future = data.loc[(init_time + timedelta(days=self.fcst_days)).strftime('%Y-%m-%d')]
        data_future = df_future[self.input_vars].values

        # Process target Data
        if self.target:
            target = df_future[self.output_vars].values
            if target.sum() > 48:
                target = 1
            else:
                target = 0
        else:
            target = []

        return data_history, data_future, target

    def __len__(self):
        return len(self.date_list) - self.fcst_days
