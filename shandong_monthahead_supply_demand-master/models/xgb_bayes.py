import numpy as np
import xgboost as xgb
import sklearn
import bayes_opt
import joblib
import gc
import time
import loguru


def sample_weigths(train_label):
    """
    样本权重
    """
    train_len = len(train_label)
    sample_weight = []

    for i in range(train_len):
        sample_weight.append(pow(1, i // 96))
    list(reversed(sample_weight))
    sample_weight = np.array(sample_weight)
    return sample_weight


def xgb_cv(learning_rate, max_depth, min_child_weight, subsample, lambdas, x_train, y_train):
    folds = sklearn.model_selection.KFold(n_splits=5, shuffle=True, random_state=10)
    oof = np.zeros(x_train.shape[0])
    for fold_, (trn_idx, val_idx) in enumerate(folds.split(x_train, y_train)):
        '加入样本权重控制'
        trn_data = xgb.DMatrix(x_train.iloc[trn_idx], label=y_train.iloc[trn_idx], missing=0)
        val_data = xgb.DMatrix(x_train.iloc[val_idx], label=y_train.iloc[val_idx], missing=0)
        param = {
            # general parameters
            'objective': 'reg:linear',
            'booster': 'gbtree',
            'eval_metric': 'rmse',
            'silent': 1,
            'verbosity': 0,
            # tuning parameters
            'max_depth': int(max_depth),
            'min_child_weight': float(min_child_weight),
            'subsample': float(subsample),
            'learning_rate': float(learning_rate),
            'lambda': float(lambdas),

            'n_jobs': 5,
            'nthread': 12,
            'seed': 10
        }
        clf = xgb.train(param, trn_data, 100, evals=[(trn_data, 'train'), (val_data, 'valid')],
                        verbose_eval=0, early_stopping_rounds=6, xgb_model=None)  # 这里可加入已在较大学习率上训练好的xgb model
        oof[val_idx] = clf.predict(val_data)
        del clf, trn_idx, val_idx
        # 清除内存
        gc.collect()
    return -sklearn.metrics.mean_squared_error(y_train, oof) ** 0.5


def optimize_xgb(x_train, y_train):
    def xgb_crossval(learning_rate, max_depth, min_child_weight, subsample, lambdas):
        return xgb_cv(learning_rate, max_depth, min_child_weight, subsample, lambdas, x_train, y_train)

    xgb_op = bayes_opt.BayesianOptimization(xgb_crossval, {
        'max_depth': (2, 10),  # more dimension change to 1.5log2(D)
        'learning_rate': (0.01, 0.1),  # (0.05, 0.3)
        'min_child_weight': (0.3, 1),
        'subsample': (0.3, 1),
        'lambdas': (0.1, 10),  # change to (0.1, 10)
    })

    start_time = time.perf_counter()
    gp_param = {'kernel': None}  # 默认高斯核函数
    # xgb_op.maximize(init_points=20, n_iter=50, acq='ei', xi=0.0, **gp_param)
    xgb_op.maximize(init_points=5, n_iter=25, acq='ei', xi=0.0, **gp_param)
    run_time = time.perf_counter() - start_time
    loguru.logger.info(
        f'Time taken: {run_time // 3600} hours {run_time % 3600 // 60} minutes and {run_time % 60:0.1f} seconds.')
    loguru.logger.info("Final result:", xgb_op.max)
    bst_params = xgb_op.max['params']
    loguru.logger.info("best param: {}".format(bst_params))
    bst_params['max_depth'] = int(bst_params['max_depth'])

    # get the best model
    dtrain = xgb.DMatrix(x_train, y_train, weight=sample_weigths(y_train), missing=0)
    dtest = xgb.DMatrix(x_train, y_train, weight=sample_weigths(y_train), missing=0)
    bst = xgb.train(bst_params, xgb.DMatrix(x_train, label=y_train), 100,
                    evals=[(dtrain, 'train'), (dtest, 'eval')], early_stopping_rounds=6, verbose_eval=0)
    bst_model = bst
    lntree = bst.best_ntree_limit
    importance_by_gain = sorted(bst.get_score(importance_type='gain').items(), key=lambda k: k[1], reverse=True)
    loguru.logger.info("lntree number is :{}".format(lntree))
    loguru.logger.info("feature importance is :{}".format(importance_by_gain))
    return bst_model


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



