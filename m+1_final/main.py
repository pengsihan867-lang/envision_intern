# 主函数入口
import argparse
import pandas as pd
from loguru import logger
from src.utils import LoadConfig, parse_month_range, pad_load_df_for_months
from src.processor.DataProcessor import DataProcessor, XGBBuilder
from src.models.LoadFeatures import LoadForecaster
from src.models.WindFeatures import WindForecaster
from src.models.SolarFeatures import SolarForecaster
from src.models.base_forecaster import PriceForecaster


class ForecastTask:
    """
    完整预测流程封装:
      气象数据 → 物理量预测（负荷/风电/光伏）→ 电价预测 → 合并输出
    Attributes:
        config:           配置字典
        processor:        DataProcessor 实例
        builder:          XGBBuilder 实例
        physical_results: 各物理量预测结果缓存
    """

    _MODEL_MAP = {
        "load":  (LoadForecaster,  "系统负荷"),
        "wind":  (WindForecaster,  "风电预测"),
        "solar": (SolarForecaster, "光伏预测"),
        "price": (PriceForecaster, "实时电价"),
    }

    def __init__(self, config, weather_df, load_df):
        self.config = config
        self.processor = DataProcessor(config, weather_df, load_df)
        self.builder = XGBBuilder(self.processor)
        self.physical_results = {}

    def model_execution_flow(self, target_type):
        """
        根据目标类型返回 (Forecaster 类, target_col)
        """
        if target_type not in self._MODEL_MAP:
            raise ValueError(f"未知目标类型: {target_type}")
        forecaster_cls, target_col = self._MODEL_MAP[target_type]
        return forecaster_cls(self.config), target_col

    def _execute_single_forecast(self, start_month, end_month, target_type):
        """
        执行单类预测并缓存结果
        """
        forecaster, target_col = self.model_execution_flow(target_type)
        result_df = forecaster.run_period(self.builder, start_month, end_month, target_col)
        if not result_df.empty:
            result_df = result_df.rename(columns={'predicted_value': f'{target_col}_pred'})
            self.physical_results[target_col] = result_df
        return result_df

    def run_pipeline(self, start_month, end_month):
        """
        全流程: 物理量（负荷→风电→光伏）→ 电价 
        物理量先于电价执行，因为电价特征依赖物理量预测结果。
        """
        for target in ("load", "wind", "solar"):
            self._execute_single_forecast(start_month, end_month, target)

        self._execute_single_forecast(start_month, end_month, "price")
        return self._merge_all_results()

    def _merge_all_results(self):
        """
        将各物理量预测 DataFrame 按 (month, period) outer join 合并
        """
        if not self.physical_results:
            return pd.DataFrame()
        base = None
        for col_name, df in self.physical_results.items():
            pred_col = f'{col_name}_pred'
            if pred_col not in df.columns:
                continue
            subset = df[['month', 'period', pred_col]]
            base = subset if base is None else pd.merge(
                base, subset, on=['month', 'period'], how='outer'
            )
        return base if base is not None else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="电力交易多月预测系统")
    parser.add_argument("--start", type=str, default="2025-01", help="开始月份 YYYY-MM")
    parser.add_argument("--end", type=str, default="2025-12", help="结束月份 YYYY-MM")
    parser.add_argument("--weather", type=str, default="data/shandong_weather_train.csv")
    parser.add_argument("--load", type=str, default="data/shandong_load_new.csv")
    args = parser.parse_args()

    config = LoadConfig('config/config.yaml').config
    weather_df = pd.read_csv(args.weather)
    load_df = pd.read_csv(args.load)
    load_df = pad_load_df_for_months(load_df, parse_month_range(args.start, args.end))

    task = ForecastTask(config, weather_df, load_df)
    result = task.run_pipeline(start_month=args.start, end_month=args.end)
    return result


if __name__ == "__main__":
    main()
