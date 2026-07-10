import joblib
import xgboost as xgb
import numpy as np


# def sample_weigths(y_train):
#     """
#     样本权重
#     :param y_train: 训练标签
#     :return:
#     """
#     train_len = len(y_train)
#     sample_weight = []
#     for i in range(train_len):
#         sample_weight.append(pow(0.95, i // 96))
#     list(reversed(sample_weight))
#     sample_weight = np.array(sample_weight)
#     return sample_weight


def optimize_xgb(x_train, y_train):
    """
    模型训练
    :param x_train: 训练输入
    :param y_train: 训练标签
    :return:
    """
    params = {
        # general parameters
        'objective': 'reg:linear',
        'booster': 'gbtree',
        'eval_metric': 'rmse',
        'silent': 1,
        'verbosity': 0,
        # tuning parameters
        'lambda': 6.5,
        'learning_rate': 0.1,
        'max_depth': 9,
        'min_child_weight': 0.1,
        'subsample': 0.7,
        # environment setting
        'n_jobs': 5,
        'nthread': 8,
        'seed': 0,
    }

    model = xgb.train(params, xgb.DMatrix(x_train, label=y_train), 100)

    return model


def save_model(model, model_path):
    """
    保存模型
    :param model: 模型文件
    :param model_path: 保存路径
    :return:
    """
    return joblib.dump(model, model_path)


def load_model(model_path):
    """
    载入模型
    :param model_path: 模型路径
    :return:
    """
    return joblib.load(model_path)


def xgb_predict(model, x_test_array):
    """
    xgb模型预测
    :param model: 载入的模型
    :param x_test_array: 预测输入DMatrix
    :return:
    """
    return model.predict(xgb.DMatrix(x_test_array))
    # return model.predict(x_test_array)
