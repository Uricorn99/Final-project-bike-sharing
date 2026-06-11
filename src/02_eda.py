"""產生 Phase 2 報告所需的兩張關鍵圖表：

1. dteday vs cnt 的時間序列折線圖（觀察年度增長與季節週期）
2. weathersit vs cnt 的箱型圖（觀察天氣對租借量的影響）

圖表會輸出至 reports/figures/ 目錄，供 report.md 引用。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from clean import WEATHER_LABELS, build_clean_dataset  # noqa: E402


def ensure_output_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_daily_rental_trend(clean_frame, output_path: Path) -> None:
    """繪製每日租借量時序圖。"""
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(clean_frame["dteday"], clean_frame["cnt"], color="#1f77b4", linewidth=1.1)
    ax.set_title("Daily Bike Rental Count Over Time (2018–2019)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Rental Count (cnt)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_rental_by_weather(clean_frame, output_path: Path) -> None:
    """繪製天氣狀況 vs 租借量箱型圖。"""
    ordered_weather_labels = [WEATHER_LABELS[code] for code in sorted(WEATHER_LABELS)]
    present_labels = [
        label for label in ordered_weather_labels
        if label in clean_frame["weather_label"].unique()
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.boxplot(
        data=clean_frame,
        x="weather_label",
        y="cnt",
        order=present_labels,
        hue="weather_label",
        palette="Blues_r",
        legend=False,
        ax=ax,
    )
    ax.set_title("Rental Count Distribution by Weather Condition", fontsize=14)
    ax.set_xlabel("Weather Condition (weathersit)")
    ax.set_ylabel("Rental Count (cnt)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid")
    ensure_output_directory(FIGURES_DIR)

    data_path = PROJECT_ROOT / "data" / "day.csv"
    clean_df = build_clean_dataset(data_path)

    print("=== Phase 2 資料品質檢查 ===")
    print(f"資料筆數：{len(clean_df)}")
    print(f"欄位清單：{list(clean_df.columns)}")
    print(f"缺失值總數：{clean_df.isna().sum().sum()}")
    leakage_columns_present = [
        col for col in ["casual", "registered", "instant"] if col in clean_df.columns
    ]
    print(f"資料外洩欄位是否仍存在：{leakage_columns_present or '無 ✅'}")

    trend_path = FIGURES_DIR / "phase2_daily_rental_trend.png"
    weather_path = FIGURES_DIR / "phase2_rental_by_weather.png"

    plot_daily_rental_trend(clean_df, trend_path)
    plot_rental_by_weather(clean_df, weather_path)

    print("\n=== 已輸出圖表 ===")
    print(f"1. {trend_path.relative_to(PROJECT_ROOT)}")
    print(f"2. {weather_path.relative_to(PROJECT_ROOT)}")

    print("\n=== 天氣別租借量摘要統計 ===")
    print(clean_df.groupby("weather_label")["cnt"].describe()[["count", "mean", "50%", "std"]])


if __name__ == "__main__":
    main()
