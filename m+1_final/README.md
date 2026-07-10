# M+1 月典型曲线预测系统

基于气象与历史负荷数据，预测山东电力市场 **M+1 月** 的 **96 点（15min）典型日曲线**，覆盖四项目标：

| 目标 | 模型 | 核心特征 |
|------|------|----------|
| 系统负荷 | XGBoost 双模型（稳定 / 白昼时段） | 温度、辐照、节假日 |
| 风电出力 | XGBoost + LightGBM 融合 | 风速功率曲线、Weibull、容量外推 |
| 光伏出力 | XGBoost（利用率建模） | 辐照、温度、容量外推 |
| 实时电价 | XGBoost + 相似空间补丁（配置中的 `patch_months`） | 渗透率、竞价空间、净负荷 |

**运行目录**：请在 `m+1_final/` 根目录下执行 `python` / `jupyter`，以保证 `from src....` 导入可用。

## 目录结构（当前仓库）

```
m+1_final/
├── config/
│   └── config.yaml             # 超参数、业务常量、气象列名映射、特征列声明
├── data/                       # 示例原始数据（首列时间，15min）
│   ├── shandong_weather_train.csv
│   ├── shandong_load_new.csv
│   └── shandong_march——test.csv   # 示例：可 concat 到气象表做未来月测试
├── result/                     # 输出目录（config.paths.output_dir）
│   └── prediction_price_latest.csv
├── src/
│   ├── processor/
│   │   └── DataProcessor.py    # DataProcessor（聚合月典型）+ XGBBuilder（滞后/滚动预测入口）
│   ├── models/
│   │   ├── base_forecaster.py  # BaseForecaster、PriceForecaster
│   │   ├── WindFeatures.py     # 风电特征与 XGB+LGB 融合
│   │   ├── LoadFeatures.py     # 负荷特征与双模型
│   │   ├── SolarFeatures.py    # 光伏特征
│   │   └── similar_space.py    # 相似空间检索（电价补丁）
│   └── utils/
│       ├── __init__.py         # 统一导出（推荐：`from src.utils import ...`）
│       ├── core.py             # LoadConfig、parse_month_range、pad_load_df_for_months
│       ├── holidays.py         # HolidayHelper（春节/国庆等）
│       ├── plotting.py         # 中文字体、曲线对比图、SMAPE/回测打印
│       └── utils.py            # 旧版 LoadConfig 占位（与 core 重复时优先用 core）
├── main.py                     # CLI：`ForecastTask` 串行负荷→风→光→电价
├── predict_notebook.ipynb      # 推荐完整流程：`XGBBuilder` 物理量 + 电价 + 回测/画图
├── requirements.txt
└── README.md
```

## 快速开始

```bash
cd m+1_final
pip install -r requirements.txt

# CLI：多月滚动（默认 2025-01 至 2025-12）
python main.py --start 2025-01 --end 2025-12 --weather data/shandong_weather_train.csv --load data/shandong_load_new.csv

# Notebook：交互调参、拼接气象测试集、可视化
jupyter notebook predict_notebook.ipynb
```

## 两种入口说明

| 方式 | 说明 |
|------|------|
| **`main.py`** | `ForecastTask` 依次调用各 `Forecaster.run_period`，适合脚本化批量跑多月。 |
| **`predict_notebook.ipynb`** | `DataProcessor` + `XGBBuilder.build_physical_forecast_df` / `build_price_forecast_df`，一步生成 `physical_df`、`price_df`，并含回测与 `plot_monthly_typical_panels`。 |

Notebook 中可将未来月气象 `DataFrame` 与历史气象 `concat` 后传入 `DataProcessor`；`build_physical_forecast_df` 支持关键字参数 `weather_df=`、`load_df=` 以显式标注物理量预测的数据来源（与构造 `DataProcessor` 时一致）。

## 数据接口

- **读 CSV**：首列为时间戳；气象、负荷列名需在 `config.yaml` 的 `features.weather_raw` / `features.load_raw` 中声明；气象逻辑名与 CSV 列名映射见 `feature_columns`（如 `ENS_AVG.TMP`、`ENS_AVG.WS`、`ENS_AVG.poai`）。
- **注入 DataFrame**：不强制读盘，可直接构造 `weather_df`、`load_df` 传入 `DataProcessor(config, weather_df, load_df)`。
- **预测未来月**：若负荷 CSV 尚无该月行，可用 `pad_load_df_for_months(load_df, month_list)` 按 96 点/日补空行，避免合并后预测集为空。

## 两阶段流水线（概念）

1. **物理量**：气象月典型 + 负荷滞后等特征，分别训练 **系统负荷、风电预测、光伏预测**，得到按月 × 96 时段的预测表。
2. **电价**：在训练集用历史真实物理量，在预测月用 **上一步物理量预测**（`PriceForecaster` 内对预测列 `_pred` 等约定），常规月份用 XGBoost，补丁月份可走 `similar_space` 配置。

细节实现见 `DataProcessor.py` 顶部模块说明与 `config.yaml`。

## 配置说明（`config/config.yaml`）

- `paths` — 如 `output_dir`（默认 `result/`）
- `business_params` — `periods_per_day`、`feature_days_cutoff`、`train_month_length`（按目标列）、`tie_line_multiplier` 等
- `feature_columns` — 温度/风速/辐照在 CSV 中的列名
- `features` — `weather_raw`、`load_raw` 保留列清单
- `model_params` — 各 `xgb_*`、`similar_space`（Top-K、温度窗口）等
- 电价补丁月份等：见 `base_forecaster` / `config` 中 `patch_months` 相关项

## 训练窗口（说明）

滚动预测某一目标月时，训练集通常截止到该月上月，并配合 `feature_days_cutoff` 使用「当月前 N 天」等规则；具体以 `DataProcessor` / `XGBBuilder` 与配置为准。

## 依赖（`requirements.txt`）

`pandas`、`numpy`、`xgboost`、`lightgbm`、`loguru`、`chinese-calendar`、`scipy`、`pyyaml`、`python-dateutil`、`matplotlib`。

---

## 协作约定

| 角色 | 建议 |
|------|------|
| **业务与可复用逻辑** | 放在 `src/`；Notebook 只保留参数、调用与可视化。 |
| **新增能力** | 扩展对应 `*Forecaster` / `ForecastTask`；Notebook 复用同一套 `DataProcessor` API。 |
| **交付与复现** | 以本 README 命令与 `config/config.yaml` 为准。 |

## 常见扩展位置

| 意图 | 优先修改 |
|------|----------|
| 换特征、加列 | 各 `*Features.py`、`base_forecaster.py` 中 `PriceForecaster`，并同步 `config.yaml` 中 `features` |
| 换模型或融合 | 对应 `*Forecaster`；必要时扩展 `BaseForecaster` |
| 窗口、滞后、训练月长 | `business_params`、`model_params` 与 `DataProcessor` / `XGBBuilder` |
| 电价补丁 / 相似空间 | `PriceForecaster`、`similar_space.py`、`model_params.similar_space` 与补丁月份配置 |
