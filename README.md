# 共享單車租借量預測（Bike Sharing Demand Prediction）

## 專案目的

遵循完整的大數據分析流程，預測華盛頓特區**每日共享單車總租借量**（`cnt`），屬時間序列回歸問題（Time Series Regression）。
商業價值在於協助營運商依天氣與時間特徵提前進行**車輛調度與維修人力配置**。

- **業務 KPI**：MAPE ≤ 15%、R² ≥ 0.7
- **目前最佳成果**：XGBoost 調校後於時間外推 holdout 達 **R² = 0.742**（MAE ≈ 727、RMSE ≈ 955）

## 資料來源

- **資料集**：Bike Sharing Dataset（Kaggle）
- **連結**：<https://www.kaggle.com/datasets/yasserh/bike-sharing-dataset>
- **授權**：CC0（公眾領域）
- **規模**：730 筆日資料、16 個原始欄位，時間範圍 2018-01-01 ～ 2019-12-31
- **檔案位置**：[data/day.csv](data/day.csv)

> 注意：原始欄位中的 `casual` 與 `registered` 加總即為預測目標 `cnt`，已於清理階段剔除以避免資料洩漏（Data Leakage）。

## 分析結果摘要

### 1. 需求特性：季節與天氣是主驅動因子

每日租借量呈現明顯的年度成長與季節週期（春夏旺、冬季淡）；天氣惡劣時中位數僅為晴天的約 37%。

![每日租借量時序圖](reports/figures/phase2_daily_rental_trend.png)

K-Means（k=3）分群進一步驗證需求結構：高需求群（夏季旺季）平均租借量為低需求群（冬季低溫）的 **1.59 倍**，印證「溫度 × 旺季」為最主要驅動因子。

| 叢集 | 樣本數 | 平均 cnt | 語意 |
|:---:|------:|--------:|------|
| 低需求日 | 201 | 3,532 | 冬季與低溫 |
| 中需求日 | 216 | 3,932 | 過渡季 |
| 高需求日 | 306 | 5,628 | 夏季與旺季 |

### 2. 模型演進：集成樹模型大幅領先（驗證集 n=146）

| 模型 | MAE ↓ | RMSE ↓ | R² ↑ |
|------|------:|-------:|-----:|
| Decision Tree | 1,148.0 | 1,447.1 | 0.406 |
| Linear Regression | 890.2 | 1,168.9 | 0.612 |
| XGBoost（預設） | 864.6 | 1,066.3 | 0.677 |
| **XGBoost（Lag 特徵 + 調參）** | **727.8** | **955.0** | **0.742** |

加入 lag/rolling 時間特徵、滾動驗證與 GridSearch 調參後，最佳模型 **MAE 較預設下降 15.8%，R² 達 0.742**，突破 KPI 目標（R² ≥ 0.7）。

![實際 vs 預測](reports/figures/phase4_predictions_vs_actual.png)

### 3. 最強特徵：近 7 日滾動平均

特徵重要性分析顯示 `cnt_rolling_7_mean`（近 7 日滾動平均）獨佔約 42%，遠超所有天氣特徵，驗證了時間自相關性才是預測的關鍵訊號；年度趨勢 `yr`（約 13%）與短期慣性 `cnt_lag_1`（約 9%）次之。

![特徵重要性 Top 15](reports/figures/phase5_feature_importance.png)

> 完整的特徵工程、降維/分群診斷、誤差診斷與圖表，請見 [report.md](report.md)。

