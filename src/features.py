"""特徵工程模組：將乾淨資料轉為適合建模的特徵矩陣。

此模組對應資料管線的「Silver → Gold」階段，職責：
1. 從日期衍生時間性特徵（year、month、day_of_week 等）
2. 衍生領域知識特徵（體感溫差、旺季旗標、連續變數離散化）
3. 衍生時間序列 lag / rolling 特徵（Phase 5 — 利用「自相關性」提升預測）
4. 對類別欄位進行 One-Hot Encoding
5. 切分特徵 (X) 與目標 (y)

不負責模型訓練與評估，保持單一職責 (SRP)。
"""

from __future__ import annotations

import pandas as pd


TARGET_COLUMN = "cnt"

# 建模時應排除的欄位：
# - casual / registered 已於清理階段移除，此處保留為防呆 (defense in depth)
# - dteday 已被衍生時間特徵取代
# - 字串型類別會在 one-hot encode 之後改用編碼欄位
LEAKAGE_COLUMNS = ["casual", "registered"]
RAW_CATEGORICAL_COLUMNS = ["season_label", "weather_label", "weekday_label"]

# Phase 3 新增：離散化後的順序型類別欄位，也需做 One-Hot Encoding
BINNED_CATEGORICAL_COLUMNS = ["windspeed_level", "hum_level"]

# 旺季月份（依 Phase 2 時序圖觀察，5~9 月為租借量高峰）
PEAK_MONTHS = {5, 6, 7, 8, 9}

# Phase 5：lag / rolling 設定
LAG_DAYS = (1, 7)  # 前 1 天（自相關）、前 7 天（週週期）
ROLLING_WINDOW_DAYS = 7  # 近 7 天移動平均，平滑短期雜訊



def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """根據 dteday 衍生年/月/日/週幾等時間特徵。"""
    enriched = frame.copy()
    date_series = pd.to_datetime(enriched["dteday"])
    enriched["year"] = date_series.dt.year
    enriched["month"] = date_series.dt.month
    enriched["day"] = date_series.dt.day
    enriched["day_of_week"] = date_series.dt.dayofweek
    enriched["is_weekend"] = (enriched["day_of_week"] >= 5).astype(int)
    return enriched


def add_thermal_comfort_features(frame: pd.DataFrame) -> pd.DataFrame:
    """衍生體感溫差特徵。

    `temp_diff = atemp - temp`：
    - 正值代表體感比實際更熱（高濕、低風 → 悶熱效應）
    - 負值代表體感比實際更冷（強風 → 風寒效應 / wind chill）

    對單車租借決策來說，體感溫度比實際溫度更貼近使用者感受。
    """
    enriched = frame.copy()
    if {"atemp", "temp"}.issubset(enriched.columns):
        enriched["temp_diff"] = enriched["atemp"] - enriched["temp"]
    return enriched


def add_peak_season_flag(
    frame: pd.DataFrame,
    peak_months: set[int] | None = None,
) -> pd.DataFrame:
    """標記是否為旺季月份（依 Phase 2 視覺化觀察結果）。

    從時序圖可看出 5~9 月為租借高峰，與「氣候舒適 + 暑期出遊」的業務直覺一致。
    此旗標可作為強信號的二元特徵，協助線性模型快速捕捉季節效應。
    """
    target_months = peak_months or PEAK_MONTHS
    enriched = frame.copy()
    if "month" not in enriched.columns:
        date_series = pd.to_datetime(enriched["dteday"])
        enriched["month"] = date_series.dt.month
    enriched["is_peak_month"] = enriched["month"].isin(target_months).astype(int)
    return enriched


def add_continuous_binning_features(frame: pd.DataFrame) -> pd.DataFrame:
    """將連續的風速與濕度離散化為「低 / 中 / 高」三個區間。

    動機：
    - 樹模型雖能自動切點，但離散化後可降低雜訊、提升線性模型的表達力
    - 業務上「微風 vs 強風」、「乾燥 vs 潮濕」是更直觀的概念
    - 採用 `qcut`（分位數切分）以避免極端分布造成的空 bin
    """
    enriched = frame.copy()
    bin_labels = ["low", "medium", "high"]

    if "windspeed" in enriched.columns:
        enriched["windspeed_level"] = pd.qcut(
            enriched["windspeed"], q=3, labels=bin_labels
        ).astype(str)

    if "hum" in enriched.columns:
        enriched["hum_level"] = pd.qcut(
            enriched["hum"], q=3, labels=bin_labels, duplicates="drop"
        ).astype(str)

    return enriched


def add_lag_and_rolling_features(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    lag_days: tuple[int, ...] = LAG_DAYS,
    rolling_window: int = ROLLING_WINDOW_DAYS,
) -> pd.DataFrame:
    """衍生時間序列 lag 與 rolling 特徵（Phase 5）。

    為什麼安全？
    - 嚴格依 `dteday` 排序後使用 `.shift(k)`，每筆資料只看「自己之前」的值
    - rolling 也採 `.shift(1).rolling(...)`，確保不包含當下這一天
    - 前 N 筆 (N = max(lag) 或 window) 會是 NaN，於建模時 dropna 處理

    為什麼有用？
    - 共享單車租借量具強烈自相關：昨天高、今天通常也高
    - lag_7 捕捉「同星期幾」的週週期
    - rolling_7_mean 平滑短期雜訊，反映「近期需求趨勢」
    """
    if target_column not in frame.columns:
        return frame.copy()

    enriched = frame.sort_values("dteday").reset_index(drop=True).copy()

    for k in lag_days:
        enriched[f"cnt_lag_{k}"] = enriched[target_column].shift(k)

    enriched[f"cnt_rolling_{rolling_window}_mean"] = (
        enriched[target_column].shift(1).rolling(window=rolling_window).mean()
    )

    return enriched


def encode_categorical_features(
    frame: pd.DataFrame,
    categorical_columns: list[str] | None = None,
) -> pd.DataFrame:
    """對指定的類別欄位進行 One-Hot Encoding。"""
    columns_to_encode = categorical_columns or (
        RAW_CATEGORICAL_COLUMNS + BINNED_CATEGORICAL_COLUMNS
    )
    present_columns = [col for col in columns_to_encode if col in frame.columns]
    if not present_columns:
        return frame.copy()
    return pd.get_dummies(frame, columns=present_columns, drop_first=True)


def split_features_and_target(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """切出特徵矩陣 X 與目標向量 y，並移除會造成資料外洩的欄位。

    若資料包含 lag/rolling 衍生欄位，會先 dropna 移除暖機期的空值樣本。
    """
    if target_column not in frame.columns:
        raise KeyError(f"資料中缺少目標欄位：{target_column}")

    drop_columns = [target_column, "dteday", *LEAKAGE_COLUMNS]

    working_frame = frame.dropna().reset_index(drop=True)
    feature_matrix = working_frame.drop(
        columns=[col for col in drop_columns if col in working_frame.columns]
    )
    target_vector = working_frame[target_column]
    return feature_matrix, target_vector


def build_feature_matrix(
    clean_frame: pd.DataFrame,
    include_lag_features: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """End-to-end 特徵工程流程：乾淨資料 → (X, y)。

    Pipeline：
        calendar → thermal_comfort → peak_season → binning → [lag/rolling] → one-hot → (X, y)

    Args:
        include_lag_features: Phase 5 開關。設 False 可重現 Phase 4 的特徵集合。
    """
    enriched = (
        clean_frame
        .pipe(add_calendar_features)
        .pipe(add_thermal_comfort_features)
        .pipe(add_peak_season_flag)
        .pipe(add_continuous_binning_features)
    )
    if include_lag_features:
        enriched = add_lag_and_rolling_features(enriched)
    encoded = encode_categorical_features(enriched)
    return split_features_and_target(encoded)


def temporal_train_test_split(
    clean_frame: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    target_vector: pd.Series,
    train_ratio: float = 0.8,
) -> dict:
    """依 dteday 排序後切分前 train_ratio 為訓練集，其餘為測試集。

    回傳含 X_train / X_test / y_train / y_test 及切分中繼資訊的字典。

    注意：feature_matrix 的索引須與 clean_frame 對齊（即未經 dropna 重排），
    因此適用於 include_lag_features=False 的特徵集合。
    """
    ordered_index = clean_frame.sort_values("dteday").index
    ordered_dates = clean_frame.loc[ordered_index, "dteday"].reset_index(drop=True)
    X_ordered = feature_matrix.loc[ordered_index].reset_index(drop=True)
    y_ordered = target_vector.loc[ordered_index].reset_index(drop=True)

    split_point = int(len(X_ordered) * train_ratio)

    return {
        "X_train": X_ordered.iloc[:split_point],
        "X_test": X_ordered.iloc[split_point:],
        "y_train": y_ordered.iloc[:split_point],
        "y_test": y_ordered.iloc[split_point:],
        "train_dates": ordered_dates.iloc[:split_point],
        "test_dates": ordered_dates.iloc[split_point:],
        "split_point": split_point,
        "total_rows": len(X_ordered),
    }



if __name__ == "__main__":
    from pathlib import Path

    from clean import build_clean_dataset

    default_path = Path(__file__).resolve().parents[1] / "data" / "day.csv"
    clean_df = build_clean_dataset(default_path)
    X, y = build_feature_matrix(clean_df)
    print(f"特徵矩陣形狀：{X.shape}")
    print(f"目標向量長度：{len(y)}")
    print("欄位範例：", list(X.columns))
