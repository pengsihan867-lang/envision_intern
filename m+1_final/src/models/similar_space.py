import numpy as np
import pandas as pd
from loguru import logger
from scipy.special import softmax


class SimilarSpacePredictor:
    """
    相似空间预测器：基于渗透率曲线形态 + 渗透率水平 + 月份距离的 Top-K 加权检索。
    """

    def __init__(self, config):
        params = config['model_params'].get('similar_space', {})
        self.top_k = params.get('top_k', 3)
        self.temperature = params.get('temperature', 10.0)
        self.history_library = None
        self.target_col = None

    def train(self, train_df, target_col):
        """
        存储特征化后的历史数据作为检索库
        """
        self.history_library = train_df.copy()
        self.target_col = target_col

    def predict(self, pred_input):
        """
        预测流程:
        1. 提取目标月的渗透率曲线（来自预测物理量）
        2. 遍历历史月份，计算三维复合相似度
        3. 取 Top-K 历史上和预测月份最相似的k个月份曲线融合，k值设定详见config → softmax 加权平均,
        """
        target_month = pd.to_datetime(pred_input['month'].iloc[0]).month
        current_bidding_curve = pred_input['renewable_penetration'].values

        similarities = []
        for month_str, group in self.history_library.groupby('month'):
            group = group.sort_values('period')
            sim = self._calc_composite_similarity(
                target_month=target_month,
                hist_month=pd.to_datetime(month_str).month,
                current_bidding_curve=current_bidding_curve,
                hist_bidding_curve=group['renewable_penetration'].values,
            )
            similarities.append((month_str, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        top_k = similarities[:self.top_k]

        weights = softmax(np.array([s for _, s in top_k]) * self.temperature)
        pred_curves = [
            self.history_library[self.history_library['month'] == m]
            .sort_values('period')[self.target_col].values
            for m, _ in top_k
        ]
        return np.average(pred_curves, weights=weights, axis=0)

    def _calc_composite_similarity(self, target_month, hist_month,
                                   current_bidding_curve, hist_bidding_curve):
        """
        三维复合相似度:
          w_shape (0.1~0.5) 自适应于形态相似度
          remaining = 1 - w_shape，在月份和水平之间五五分
        """
        sim_month = self._month_sim(target_month, hist_month)
        sim_shape = self._shape_sim(current_bidding_curve, hist_bidding_curve)
        sim_level = self._level_sim(current_bidding_curve, hist_bidding_curve)

        w_shape = 0.1 + 0.4 * sim_shape
        remaining = 1.0 - w_shape
        return remaining * 0.4 * sim_month + remaining * 0.6 * sim_level + w_shape * sim_shape

    @staticmethod
    def _month_sim(target, hist):
        """
        月份距离高斯核: 相邻月 → ~1.0，相隔 6 月 → ~0.05
        """
        diff = min(abs(target - hist), 12 - abs(target - hist))
        return np.exp(-0.5 * (diff / 2.5) ** 2)

    @staticmethod
    def _shape_sim(cur_curve, hist_curve):
        """
        渗透率曲线形态相似度: Pearson 相关系数（负值 clip 为 0）
        """
        corr = np.corrcoef(cur_curve, hist_curve)[0, 1]
        return max(0, corr) if not np.isnan(corr) else 0.0

    @staticmethod
    def _level_sim(cur_curve, hist_curve):
        """
        渗透率均值水平相似度: 均值比接近 1 → 1.0，偏离 → 高斯衰减
        """
        cur_mean = np.mean(cur_curve)
        hist_mean = np.mean(hist_curve)
        ratio = cur_mean / (hist_mean + 1e-8)
        return np.exp(-2.0 * (ratio - 1.0) ** 2)
