"""誤差診斷：對 Phase 5 最佳 XGBoost 進行殘差分析與最差預測日列表。

流程：
1. 載入清理資料與含 lag 特徵的特徵矩陣
2. 以時間切分取得 hold-out 驗證集
3. 直接套用 phase5_best_params.json 紀錄的最佳超參數重訓（避免重跑 GridSearchCV）
4. 計算殘差，輸出殘差散點圖與時序圖
5. 列出 Top 5 絕對殘差最大的日期，存成 CSV 供報告引用

對應報告 5.4 誤差診斷小節。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
BEST_PARAMS_PATH = METRICS_DIR / "phase5_best_params.json"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from clean import build_clean_dataset  # noqa: E402
from features import build_feature_matrix  # noqa: E402


RANDOM_STATE = 42
TRAIN_RATIO = 0.8
TOP_K_WORST = 5


def temporal_split_with_dates(clean_frame: pd.DataFrame, X: pd.DataFrame,
                              y: pd.Series, train_ratio: float) -> dict:
    """依時間順序切分；同時補回對齊的日期序列。

    features.build_feature_matrix 在含 lag 時會 dropna 並 reset_index，
    因此 X 的 row i 對應 clean_frame 排序後第 (offset + i) 筆，
    offset = len(clean_frame) - len(X)。
    """
    ordered_dates = (
        clean_frame.sort_values("dteday")["dteday"]
        .reset_index(drop=True)
    )
    offset = len(ordered_dates) - len(X)
    aligned_dates = ordered_dates.iloc[offset:].reset_index(drop=True)

    split_point = int(len(X) * train_ratio)
    return {
        "X_train": X.iloc[:split_point],
        "X_test": X.iloc[split_point:],
        "y_train": y.iloc[:split_point],
        "y_test": y.iloc[split_point:],
        "test_dates": aligned_dates.iloc[split_point:].reset_index(drop=True),
    }

# 已知重大事件對照，用於替最差預測日提供業務語意註解
EVENT_ANNOTATIONS = {
    "2019-10-29": "極端低值 (cnt=22)，疑似資料異常或當日停運事件",
    "2019-10-30": "前一日異常導致 lag/rolling 失準",
    "2019-08-19": "夏末週一；候選原因為突發大雨或極端高溫",
    "2019-11-22": "感恩節週前最後一個週五；可能受連假效應影響",
    "2019-12-24": "Christmas Eve（聖誕夜假期需求驟降）",
}


def load_best_params() -> dict:
    if not BEST_PARAMS_PATH.exists():
        sys.exit(f"[ERROR] 找不到 {BEST_PARAMS_PATH}，請先執行 src/tune_models.py")
    record = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    return record["best_params"]


def plot_residual_scatter(y_pred: np.ndarray, residuals: np.ndarray,
                          output_path: Path) -> None:
    """殘差 vs 預測值散點圖（標準診斷圖）。"""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(y_pred, residuals, alpha=0.55, color="#1f77b4", s=28)
    ax.axhline(0, color="#d62728", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted Rental Count")
    ax.set_ylabel("Residual (Actual − Predicted)")
    ax.set_title("Residual vs Predicted (Phase 5 — Tuned XGBoost)", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_residual_over_time(dates: pd.Series, residuals: np.ndarray,
                            worst_dates: list[pd.Timestamp],
                            output_path: Path) -> None:
    """殘差時序圖，並標記 Top-K 最差日。"""
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(dates, residuals, color="#2c7fb8", linewidth=1.1, marker=".", markersize=4)
    ax.axhline(0, color="#444", linewidth=0.8)

    worst_mask = dates.isin(worst_dates)
    ax.scatter(dates[worst_mask], residuals[worst_mask.values],
               color="#d62728", s=70, zorder=5, label=f"Top {TOP_K_WORST} worst")

    ax.set_xlabel("Date")
    ax.set_ylabel("Residual (Actual − Predicted)")
    ax.set_title("Residuals Over Validation Period", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    data_path = PROJECT_ROOT / "data" / "day.csv"
    clean_df = build_clean_dataset(data_path)
    X, y = build_feature_matrix(clean_df, include_lag_features=True)
    split = temporal_split_with_dates(clean_df, X, y, TRAIN_RATIO)

    best_params = load_best_params()
    print(f"=== Phase 5 誤差診斷 — 載入最佳參數：{best_params} ===")

    model = XGBRegressor(
        **best_params,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(split["X_train"], split["y_train"])
    y_pred = model.predict(split["X_test"])
    residuals = split["y_test"].values - y_pred

    print(f"驗證集樣本數：{len(y_pred)}")
    print(f"殘差統計：mean={residuals.mean():.2f}, std={residuals.std():.2f}, "
          f"min={residuals.min():.2f}, max={residuals.max():.2f}")

    test_dates = split["test_dates"].reset_index(drop=True)
    abs_residuals = np.abs(residuals)
    worst_idx = np.argsort(abs_residuals)[::-1][:TOP_K_WORST]
    worst_dates = test_dates.iloc[worst_idx].tolist()

    plot_residual_scatter(
        y_pred, residuals, FIGURES_DIR / "phase5_residual_scatter.png"
    )
    plot_residual_over_time(
        test_dates, residuals, worst_dates,
        FIGURES_DIR / "phase5_residual_over_time.png"
    )

    worst_table = pd.DataFrame({
        "date": [d.strftime("%Y-%m-%d") for d in worst_dates],
        "actual": split["y_test"].iloc[worst_idx].astype(int).values,
        "predicted": y_pred[worst_idx].astype(int),
        "residual": residuals[worst_idx].astype(int),
        "abs_residual": abs_residuals[worst_idx].astype(int),
    })
    worst_table["likely_cause"] = worst_table["date"].map(
        lambda d: EVENT_ANNOTATIONS.get(d, "未知；建議比對該日天氣與事件記錄")
    )
    worst_table.to_csv(METRICS_DIR / "phase5_worst_predictions.csv", index=False)

    print("\n=== Top 5 最差預測日 ===")
    print(worst_table.to_string(index=False))

    print("\n[OK] 殘差診斷輸出：")
    print(f"  → reports/figures/phase5_residual_scatter.png")
    print(f"  → reports/figures/phase5_residual_over_time.png")
    print(f"  → reports/metrics/phase5_worst_predictions.csv")


if __name__ == "__main__":
    main()
