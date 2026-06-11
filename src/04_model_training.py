"""Phase 4：時間順序建模與驗證。

職責：
1. 依時間排序資料，取前 80% (第 1~584 天) 為訓練集、後 20% (第 585~730 天) 為驗證集
2. 訓練多個迴歸模型：Linear Regression、Decision Tree、Random Forest、XGBoost
3. 計算 MAE / RMSE / R²，並輸出比較表與「實際 vs 預測」視覺化

設計原則：
- 嚴禁 train_test_split 的隨機切分（會造成資料外洩）
- 所有模型共用同一份 (X_train, y_train, X_test, y_test)，比較才公平
- 結果落地至 reports/figures/ 與 reports/metrics/，供 report.md 引用
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from clean import build_clean_dataset  # noqa: E402
from features import build_feature_matrix, temporal_train_test_split  # noqa: E402


RANDOM_STATE = 42


def build_model_registry() -> dict[str, object]:
    """集中註冊所有要比較的模型，方便擴充與保持公平比較。"""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=8, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """計算 MAE、RMSE、R²。"""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate_all(split: dict) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """訓練全部模型並回傳指標表與各模型的測試集預測。"""
    metric_rows: list[dict] = []
    predictions: dict[str, np.ndarray] = {}

    for model_name, model in build_model_registry().items():
        model.fit(split["X_train"], split["y_train"])
        y_pred = model.predict(split["X_test"])
        metrics = evaluate_predictions(split["y_test"], y_pred)
        metrics["Model"] = model_name
        metric_rows.append(metrics)
        predictions[model_name] = y_pred

    metrics_df = (
        pd.DataFrame(metric_rows)
        .set_index("Model")[["MAE", "RMSE", "R2"]]
        .sort_values("RMSE")
    )
    return metrics_df, predictions


def plot_split_overview(clean_frame: pd.DataFrame, split: dict, output_path: Path) -> None:
    """繪製訓練 / 驗證切分點示意圖。"""
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(clean_frame["dteday"], clean_frame["cnt"], color="#444", linewidth=1)
    cutoff_date = split["test_dates"].iloc[0]
    ax.axvspan(
        clean_frame["dteday"].min(), cutoff_date,
        color="#1f77b4", alpha=0.12, label=f"Train (n={len(split['y_train'])})",
    )
    ax.axvspan(
        cutoff_date, clean_frame["dteday"].max(),
        color="#d62728", alpha=0.12, label=f"Test (n={len(split['y_test'])})",
    )
    ax.axvline(cutoff_date, color="#d62728", linestyle="--", linewidth=1.2)
    ax.set_title("Temporal Train / Test Split (80% / 20%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rental Count (cnt)")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_predictions_vs_actual(
    split: dict, predictions: dict[str, np.ndarray], output_path: Path
) -> None:
    """繪製各模型在測試集上的實際 vs 預測折線。"""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(split["test_dates"], split["y_test"].values,
            label="Actual", color="black", linewidth=1.6)

    color_cycle = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for (model_name, y_pred), color in zip(predictions.items(), color_cycle):
        ax.plot(split["test_dates"], y_pred,
                label=f"Pred — {model_name}", color=color, alpha=0.75, linewidth=1.1)

    ax.set_title("Phase 4 — Actual vs Predicted on Validation Set (last 20%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rental Count (cnt)")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    data_path = PROJECT_ROOT / "data" / "day.csv"
    clean_df = build_clean_dataset(data_path)
    # Phase 4 不使用 lag 特徵，以維持與初次評估結果的可重現性
    X, y = build_feature_matrix(clean_df, include_lag_features=False)
    split = temporal_train_test_split(clean_df, X, y)

    print("=== 切分資訊 ===")
    print(f"總資料筆數：{split['total_rows']}")
    print(f"訓練集：第 1 ~ {split['split_point']} 天 "
          f"({split['train_dates'].min().date()} → {split['train_dates'].max().date()}), "
          f"共 {len(split['y_train'])} 筆")
    print(f"驗證集：第 {split['split_point'] + 1} ~ {split['total_rows']} 天 "
          f"({split['test_dates'].min().date()} → {split['test_dates'].max().date()}), "
          f"共 {len(split['y_test'])} 筆")

    metrics_df, predictions = train_and_evaluate_all(split)

    print("\n=== 模型比較（依 RMSE 排序，越小越好）===")
    print(metrics_df.round(3).to_string())

    metrics_df.round(4).to_csv(METRICS_DIR / "phase4_model_comparison.csv")
    (METRICS_DIR / "phase4_split_info.json").write_text(
        json.dumps(
            {
                "total_rows": split["total_rows"],
                "train_size": int(len(split["y_train"])),
                "test_size": int(len(split["y_test"])),
                "train_start": str(split["train_dates"].min().date()),
                "train_end": str(split["train_dates"].max().date()),
                "test_start": str(split["test_dates"].min().date()),
                "test_end": str(split["test_dates"].max().date()),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    plot_split_overview(
        clean_df, split, FIGURES_DIR / "phase4_train_test_split.png"
    )
    plot_predictions_vs_actual(
        split, predictions, FIGURES_DIR / "phase4_predictions_vs_actual.png"
    )

    print("\n=== 已輸出檔案 ===")
    print(f"- {(METRICS_DIR / 'phase4_model_comparison.csv').relative_to(PROJECT_ROOT)}")
    print(f"- {(METRICS_DIR / 'phase4_split_info.json').relative_to(PROJECT_ROOT)}")
    print(f"- {(FIGURES_DIR / 'phase4_train_test_split.png').relative_to(PROJECT_ROOT)}")
    print(f"- {(FIGURES_DIR / 'phase4_predictions_vs_actual.png').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
