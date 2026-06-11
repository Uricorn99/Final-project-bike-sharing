"""資料清理模組：負責讀取原始 day.csv，並輸出乾淨、型別正確的 DataFrame。

此模組屬於資料管線的「Bronze → Silver」階段，僅做下列事情：
1. 讀取 CSV
2. 修正欄位型別（特別是日期）
3. 處理缺失值 / 異常值
4. 將編碼欄位（season、weathersit 等）轉為具語意的類別

不在此處理特徵工程或模型訓練，避免關注點混淆。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# 原始資料中的數值編碼 → 業務語意對照表（Ubiquitous Language）
SEASON_LABELS = {1: "spring", 2: "summer", 3: "fall", 4: "winter"}
WEATHER_LABELS = {
    1: "clear",
    2: "mist",
    3: "light_rain_snow",
    4: "heavy_rain_snow",
}
WEEKDAY_LABELS = {
    0: "Sun",
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
}


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """讀取原始的 day.csv 並回傳 DataFrame。"""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到資料檔：{csv_path}")
    return pd.read_csv(csv_path)


def parse_date_column(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """將 dteday 欄位轉為 datetime（資料集為 DD-MM-YYYY 格式）。"""
    cleaned = raw_frame.copy()
    cleaned["dteday"] = pd.to_datetime(
        cleaned["dteday"], format="%d-%m-%Y", errors="coerce"
    )
    return cleaned


def decode_categorical_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """將數值編碼欄位映射為具語意的字串標籤，方便後續視覺化與報告閱讀。"""
    decoded = frame.copy()
    decoded["season_label"] = decoded["season"].map(SEASON_LABELS)
    decoded["weather_label"] = decoded["weathersit"].map(WEATHER_LABELS)
    decoded["weekday_label"] = decoded["weekday"].map(WEEKDAY_LABELS)
    return decoded


# Phase 2 — 在清理階段就移除以下欄位：
# - instant   ：流水號（代理鍵），對預測無資訊價值
# - casual    ：散客租借量，等同於 cnt 的一部分 → 會造成資料外洩 (Data Leakage)
# - registered：會員租借量，等同於 cnt 的一部分 → 會造成資料外洩 (Data Leakage)
LEAKAGE_OR_ID_COLUMNS = ["instant", "casual", "registered"]


def drop_unused_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """移除流水號與會導致模型作弊的欄位（散客 / 會員租借量）。"""
    columns_to_drop = [col for col in LEAKAGE_OR_ID_COLUMNS if col in frame.columns]
    return frame.drop(columns=columns_to_drop)


def has_missing_values(frame: pd.DataFrame) -> bool:
    """檢查資料是否仍存在缺失值，作為資料品質檢查點。"""
    return bool(frame.isna().any().any())


def build_clean_dataset(csv_path: str | Path) -> pd.DataFrame:
    """End-to-end 清理流程：原始 CSV → 乾淨 DataFrame。"""
    raw = load_raw_dataset(csv_path)
    dated = parse_date_column(raw)
    decoded = decode_categorical_columns(dated)
    pruned = drop_unused_columns(decoded)

    if has_missing_values(pruned):
        # 此資料集理論上無缺失，若出現代表來源異常，應立即提醒
        missing_summary = pruned.isna().sum()
        raise ValueError(f"清理後仍存在缺失值，請檢查來源資料：\n{missing_summary}")

    return pruned


if __name__ == "__main__":
    default_path = Path(__file__).resolve().parents[1] / "data" / "day.csv"
    cleaned_df = build_clean_dataset(default_path)
    print(f"清理完成，共 {len(cleaned_df)} 筆資料")
    print(cleaned_df.head())
