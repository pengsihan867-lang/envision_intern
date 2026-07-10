import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import mean_squared_error, mean_absolute_error
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore")


def price_accuracy_smape(y_true, y_pred, cutoff=55):
    y_true = pd.Series(y_true).copy()
    y_pred = pd.Series(y_pred).copy()
    if len(y_true) == 0:
        return np.nan
    y_true = y_true.reset_index(drop=True)
    y_pred = y_pred.reset_index(drop=True)
    mask = y_true.notna() & y_pred.notna()
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    y_true[y_true <= cutoff] = cutoff
    y_pred[y_pred <= cutoff] = cutoff
    epsilon = np.finfo(np.float64).eps
    baseline = (y_true.abs() + y_pred.abs()) / 2
    baseline[baseline < epsilon] = epsilon
    smape = (y_true - y_pred).abs() / baseline
    smape = smape.dropna()
    smape[smape >= 1] = 1
    return 1 - smape.mean()


class NonlinearEnsemble:
    """
    非线性融合器类
    """
    
    def __init__(self, model_type='lgbm', params=None, add_time_features=True):
        """
        初始化非线性融合器
        model_type: 仅支持 'lgbm'
        params: 模型参数字典（必须在 notebook 里传入 LightGBM 参数）
        add_time_features: 是否自动添加时间特征
        """
        self.model_type = model_type.lower()
        self.add_time_features = add_time_features
        self.model = None
        self.feature_names = None
        
        if params is None:
            raise ValueError("请在调用处传入 LightGBM 参数 params（dict）")
        self.params = params
    
    def _add_time_features(self, X):
        X_new = X.copy()
        
        if not isinstance(X_new.index, pd.DatetimeIndex):
            print("Warning: Index is not DatetimeIndex, skipping time features")
            return X_new
        
        X_new['hour'] = X_new.index.hour
        X_new['weekday'] = X_new.index.weekday
        X_new['is_weekend'] = (X_new['weekday'] >= 5).astype(int)
        X_new['month'] = X_new.index.month
        X_new['time_segment'] = X_new['hour'] // 2
        X_new['is_peak'] = ((X_new['hour'] >= 18) & (X_new['hour'] < 22)).astype(int)
        X_new['is_low_accuracy'] = ((X_new['hour'] >= 6) & (X_new['hour'] < 8)).astype(int)
        
        return X_new
    
    def fit(self, X, y, X_val=None, y_val=None):
        """
        训练非线性融合模型
        X: 训练特征 DataFrame (子模型预测值)
        y: 训练标签 (真实电价)
        X_val: 验证集特征 (可选，用于 early stopping)
        y_val: 验证集标签
        """
        # 添加时间特征
        if self.add_time_features:
            X = self._add_time_features(X)
            if X_val is not None:
                X_val = self._add_time_features(X_val)
        
        self.feature_names = list(X.columns)
        
        X_arr = X.values
        y_arr = y.values if hasattr(y, 'values') else np.array(y)
        
        if X_val is not None:
            X_val_arr = X_val.values
            y_val_arr = y_val.values if hasattr(y_val, 'values') else np.array(y_val)
        
        print(f"训练非线性融合器 ({self.model_type})...")
        print(f"训练集大小: {len(X_arr)}, 特征数: {X_arr.shape[1]}")
        print(f"特征列: {self.feature_names}")
        
        params = self.params.copy()
        n_estimators = params.pop('n_estimators', 200)
        early_stopping_rounds = params.pop('early_stopping_rounds', None)
        self.model = lgb.LGBMRegressor(n_estimators=n_estimators, **params)
        if X_val is not None and early_stopping_rounds:
            self.model.fit(
                X_arr, y_arr,
                eval_set=[(X_val_arr, y_val_arr)],
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)]
            )
        else:
            self.model.fit(X_arr, y_arr)
        
        y_pred_train = self.model.predict(X_arr)
        rmse = np.sqrt(mean_squared_error(y_arr, y_pred_train))
        mae = mean_absolute_error(y_arr, y_pred_train)
        smape = price_accuracy_smape(y_arr, y_pred_train)
        
        print(f"\n训练集指标:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  SMAPE精度: {smape:.4f}")
        
        
        print("\n训练完成!")
        return self
    
    def predict(self, X):
        """
        预测
        X: 输入特征 DataFrame
        return: 预测结果 DataFrame，列名为 '融合预测_非线性'
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用 fit() 方法")
        
        # 保存原始索引
        original_index = X.index
        
        # 添加时间特征
        if self.add_time_features:
            X = self._add_time_features(X)
        
        missing_cols = set(self.feature_names) - set(X.columns)
        if missing_cols:
            raise ValueError(f"缺少特征列: {missing_cols}")
        
        X = X[self.feature_names]
        X_arr = X.values
        y_pred = self.model.predict(X_arr)
        
        result = pd.DataFrame(
            y_pred,
            index=original_index,
            columns=['融合预测_非线性']
        )
        
        return result
    
    def get_feature_importance(self):
        importance = self.model.feature_importances_
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        return df

class AutoNonlinearEnsemble:
    """
    自动化非线性融合类 (类似 AutoModelEnsemble 的接口)
    支持滚动训练和预测，定期更新模型
    """
    
    def __init__(self,
                 model_list,
                 target,
                 model_type='lgbm',
                 params=None,
                 add_time_features=True,
                 retrain_freq=120,
                 train_window=None,
                 metric_func=None):
        """
        初始化自动化非线性融合器
        model_list: list, 子模型列名
        target: str, 标签名
        model_type: str, 模型类型 ('lgbm', 'xgb', 'mlp')
        params: dict, 模型参数
        add_time_features: bool, 是否添加时间特征
        retrain_freq: int, 重新训练频率（样本数）
        train_window: int, 训练窗口大小（None 表示使用所有历史数据）
        metric_func: function, 评估指标函数
        """
        self.model_list = model_list
        self.target = target
        self.model_type = model_type
        self.params = params
        self.add_time_features = add_time_features
        self.retrain_freq = retrain_freq
        self.train_window = train_window
        self.metric_func = metric_func if metric_func else price_accuracy_smape 
        self.ensemble = None
    
    def _prepare_features(self, data):
        """准备特征 DataFrame"""
        X = data[self.model_list].copy()
        y = data[self.target].copy()
        return X, y
    
    def train(self, data, train_end_date):
        """
        训练模型
        data: pd.DataFrame, 历史数据
        train_end_date: str, 训练结束日期
        """
        # 获取训练数据
        train_data = data.loc[:train_end_date].dropna()
        
        if self.train_window is not None and len(train_data) > self.train_window:
            train_data = train_data.iloc[-self.train_window:]
        
        X_train, y_train = self._prepare_features(train_data) 
        # 创建并训练模型
        self.ensemble = NonlinearEnsemble(
            model_type=self.model_type,
            params=self.params,
            add_time_features=self.add_time_features
        )
        # 静默训练
        import sys
        from io import StringIO
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        try:
            self.ensemble.fit(X_train, y_train)
        finally:
            sys.stdout = old_stdout
        
        return self
    
    def predict(self, data):
        """
        预测
        data: pd.DataFrame, 待预测数据
        return: 预测结果 DataFrame
        """
        if self.ensemble is None:
            raise ValueError("模型未训练，请先调用 train() 方法")
        
        X, _ = self._prepare_features(data)
        return self.ensemble.predict(X)
    
    def run(self, data, test_start_date, test_end_date, verbose=True):
        """
        滚动训练和预测
        data: pd.DataFrame, 完整数据
        test_start_date: str, 测试起始日期
        test_end_date: str, 测试结束日期
        verbose: bool, 是否打印进度
        return: (预测结果 DataFrame, SMAPE 精度)
        """
        # 获取测试区间数据
        test_data = data.loc[test_start_date:test_end_date].dropna()
        
        if len(test_data) == 0:
            raise ValueError(f"测试区间 {test_start_date}~{test_end_date} 没有有效数据")
        
        all_predictions = []
        all_timestamps = []
        
        # 按 retrain_freq 分批处理
        n_samples = len(test_data)
        n_batches = (n_samples + self.retrain_freq - 1) // self.retrain_freq
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * self.retrain_freq
            end_idx = min((batch_idx + 1) * self.retrain_freq, n_samples)
            
            batch_data = test_data.iloc[start_idx:end_idx]
            batch_start = str(batch_data.index[0])
            batch_end = str(batch_data.index[-1])
            
            train_end = str(batch_data.index[0] - pd.Timedelta(minutes=15))
            
            self.train(data, train_end)
            
            X_batch, _ = self._prepare_features(batch_data)
            pred_batch = self.ensemble.predict(X_batch)
            
            all_predictions.extend(pred_batch['融合预测_非线性'].values)
            all_timestamps.extend(batch_data.index.tolist())
        
        pred_df = pd.DataFrame(
            {'融合预测': all_predictions},
            index=pd.DatetimeIndex(all_timestamps)
        )
        # 方案2：低价时段保守收缩 (shrinkage) 低价时段：00-02、06-10，alpha=0.6，使用等权 linear_pred 作收缩基线
        hours = pred_df.index.hour
        mask_low = ((hours >= 0) & (hours < 2)) | ((hours >= 6) & (hours < 10))
        if mask_low.any():
            # 计算等权 linear_pred 基线
            weights = np.ones(len(self.model_list)) / len(self.model_list)
            linear_pred = (test_data.loc[pred_df.index, self.model_list].values @ weights).flatten()
            alpha = 0.6
            y_pred = pred_df['融合预测'].values
            y_pred[mask_low] = alpha * y_pred[mask_low] + (1 - alpha) * linear_pred[mask_low]
            pred_df['融合预测'] = y_pred
        # 计算整体 SMAPE
        y_true = test_data.loc[pred_df.index, self.target].values
        y_pred = pred_df['融合预测'].values
        smape = self.metric_func(y_true, y_pred)
        
        if verbose:
            print(f"\n回测完成!")
            print(f"测试区间: {test_start_date} ~ {test_end_date}")
            print(f"样本数: {len(pred_df)}")
            print(f"SMAPE 精度: {smape:.4f}")
        
        return pred_df, smape
    




