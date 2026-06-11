"""Phase 5：進階建模 — lag 特徵 + TimeSeriesSplit 滾動驗證 + 超參數搜尋。

對應 Phase 4 預留的三個改善方向：
1. 加入 lag / rolling 特徵，利用時間序列的自相關性
2. 改用 sklearn.TimeSeriesSplit 做滾動驗證，評估更穩健
3. 對 XGBoost 進行超參數網格搜尋 (GridSearchCV)

設計原則：
- 嚴禁未來資訊外洩：滾動切分、lag 用 shift、超參數搜尋的 cv 也用 TimeSeriesSplit
- 與 Phase 4 共用同一份 hold-out 驗證集 (146 筆)，確保最終比較公平
- 所有結果落地到 reports/metrics/，供 report.md 引用
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from clean import build_clean_dataset  # noqa: E402
from features import build_feature_matrix, temporal_train_test_split  # noqa: E402


N_CV_SPLITS = 5
RANDOM_STATE = 42

# 超參數搜尋空間（精簡網格，兼顧探索與執行時間）
XGB_PARAM_GRID = {
    "n_estimators": [200, 400, 600],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.08, 0.12],
    "subsample": [0.8, 1.0],
}


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """計算 MAE、RMSE、R²。"""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def rolling_cross_validate(
    model_factory,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_CV_SPLITS,
) -> pd.DataFrame:
    """對訓練集做 TimeSeriesSplit 滾動驗證，回傳各折的指標。

    `model_factory` 為一個無參數可呼叫物件，每折重新建立乾淨的模型實例。
    """
    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_rows: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X), start=1):
        X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
        y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]

        model = model_factory()
        model.fit(X_fold_train, y_fold_train)
        y_pred = model.predict(X_fold_val)

        metrics = evaluate_predictions(y_fold_val, y_pred)
        metrics["fold"] = fold_idx
        metrics["train_size"] = len(train_idx)
        metrics["val_size"] = len(val_idx)
        fold_rows.append(metrics)

    return pd.DataFrame(fold_rows).set_index("fold")[
        ["train_size", "val_size", "MAE", "RMSE", "R2"]
    ]


def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """對 XGBoost 執行超參數網格搜尋，cv 採時間序列切分以防外洩。"""
    base_model = XGBRegressor(
        random_state=RANDOM_STATE,
        n_jobs=1,  # 由 GridSearchCV 外層平行化
        verbosity=0,
    )
    search = GridSearchCV(
        estimator=base_model,
        param_grid=XGB_PARAM_GRID,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=N_CV_SPLITS),
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def plot_phase4_vs_phase5(
    test_dates,
    y_test,
    phase4_predictions,
    phase5_predictions,
    output_path: Path,
) -> None:
    """繪製 Phase 4 vs Phase 5 在同一驗證區間的預測對照。"""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(test_dates, y_test, label="Actual", color="black", linewidth=1.6)
    ax.plot(test_dates, phase4_predictions,
            label="Phase 4 — XGBoost (no lag)",
            color="#ff7f0e", alpha=0.8, linewidth=1.1)
    ax.plot(test_dates, phase5_predictions,
            label="Phase 5 — XGBoost (lag + tuned)",
            color="#1f77b4", alpha=0.9, linewidth=1.2)
    ax.set_title("Phase 4 vs Phase 5 — Actual vs Predicted on Validation Set")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rental Count (cnt)")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model: XGBRegressor, feature_names, output_path: Path,
                            top_n: int = 15) -> None:
    """繪製 XGBoost 特徵重要性 (top N)。"""
    importance = pd.Series(model.feature_importances_, index=feature_names)
    top = importance.sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color="#1f77b4")
    ax.set_title(f"Phase 5 — Top {top_n} Feature Importance (Tuned XGBoost)")
    ax.set_xlabel("Importance (gain-based)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    data_path = PROJECT_ROOT / "data" / "day.csv"
    clean_df = build_clean_dataset(data_path)

    # ===== 1. 取得含 lag 特徵的特徵矩陣（前 7 筆因 rolling 而被 dropna 移除）=====
    X_lag, y_lag = build_feature_matrix(clean_df, include_lag_features=True)
    lag_dates = clean_df.sort_values("dteday")["dteday"].iloc[
        len(clean_df) - len(X_lag):
    ].reset_index(drop=True)
    print(f"含 lag 特徵的可用樣本：{len(X_lag)} 筆（原 730，因 rolling 暖機期移除 {730 - len(X_lag)} 筆）")
    print(f"特徵維度：{X_lag.shape[1]}（Phase 4 為 33）")

    # 重新依時間切分（Phase 5 採同樣的 80/20 切點，但因暖機期，絕對天數略少）
    split_point = int(len(X_lag) * 0.8)
    X_train, X_test = X_lag.iloc[:split_point], X_lag.iloc[split_point:]
    y_train, y_test = y_lag.iloc[:split_point], y_lag.iloc[split_point:]
    test_dates = lag_dates.iloc[split_point:].reset_index(drop=True)

    print(f"訓練集：{len(X_train)} 筆，驗證集：{len(X_test)} 筆")
    print(f"驗證集時段：{test_dates.min().date()} → {test_dates.max().date()}")

    # ===== 2. 對訓練集做滾動驗證（baseline XGBoost）=====
    print("\n=== Step 1：TimeSeriesSplit 滾動驗證（baseline XGBoost）===")
    baseline_factory = lambda: XGBRegressor(  # noqa: E731
        n_estimators=400, max_depth=5, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    cv_results = rolling_cross_validate(baseline_factory, X_train, y_train)
    print(cv_results.round(3).to_string())
    print(f"\n平均 RMSE: {cv_results['RMSE'].mean():.2f} ± {cv_results['RMSE'].std():.2f}")
    cv_results.round(4).to_csv(METRICS_DIR / "phase5_cv_folds.csv")

    # ===== 3. 超參數網格搜尋 =====
    grid_size = (
        len(XGB_PARAM_GRID["n_estimators"])
        * len(XGB_PARAM_GRID["max_depth"])
        * len(XGB_PARAM_GRID["learning_rate"])
        * len(XGB_PARAM_GRID["subsample"])
    )
    print(f"\n=== Step 2：超參數網格搜尋（{grid_size} 組合 × {N_CV_SPLITS} 折）===")
    search = tune_xgboost(X_train, y_train)
    best_params = search.best_params_
    best_cv_rmse = -search.best_score_
    print(f"最佳參數：{best_params}")
    print(f"最佳 CV RMSE：{best_cv_rmse:.2f}")

    # ===== 4. 用最佳模型在 hold-out 驗證集上評估 =====
    tuned_model = search.best_estimator_
    y_pred_tuned = tuned_model.predict(X_test)
    tuned_metrics = evaluate_predictions(y_test, y_pred_tuned)
    print(f"\n=== Step 3：調參後 XGBoost 在驗證集上的表現 ===")
    print({k: round(v, 3) for k, v in tuned_metrics.items()})

    # ===== 5. 與 Phase 4 baseline XGBoost 對比（不含 lag、未調參）=====
    print("\n=== Step 4：Phase 4 baseline (no lag, default) 對照 ===")
    X_nolag, y_nolag = build_feature_matrix(clean_df, include_lag_features=False)
    p4_split = temporal_train_test_split(clean_df, X_nolag, y_nolag)
    p4_model = XGBRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=0,
    )
    p4_model.fit(p4_split["X_train"], p4_split["y_train"])
    y_pred_p4 = p4_model.predict(p4_split["X_test"])
    p4_metrics = evaluate_predictions(p4_split["y_test"], y_pred_p4)
    print({k: round(v, 3) for k, v in p4_metrics.items()})

    # ===== 6. 整合比較表 =====
    comparison_rows = [
        {"Stage": "Phase 4 — XGBoost (no lag, default)", **p4_metrics},
        {"Stage": "Phase 5 — XGBoost (lag + tuned)", **tuned_metrics},
    ]
    comparison_df = pd.DataFrame(comparison_rows).set_index("Stage")
    comparison_df.round(4).to_csv(METRICS_DIR / "phase5_vs_phase4.csv")

    (METRICS_DIR / "phase5_best_params.json").write_text(
        json.dumps(
            {
                "best_params": best_params,
                "best_cv_rmse": best_cv_rmse,
                "holdout_metrics": tuned_metrics,
                "phase4_holdout_metrics": p4_metrics,
                "n_cv_splits": N_CV_SPLITS,
                "grid_combinations": grid_size,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ===== 7. 視覺化：對照圖 + 特徵重要性 =====
    # Phase 4 與 Phase 5 的驗證集略有不同（前者 146、後者 145），取交集日期對齊
    p4_dates = p4_split["test_dates"].reset_index(drop=True)
    aligned_dates = sorted(set(p4_dates) & set(test_dates))
    if aligned_dates:
        p4_map = dict(zip(p4_dates, y_pred_p4))
        p5_map = dict(zip(test_dates, y_pred_tuned))
        actual_map = dict(zip(test_dates, y_test.values))
        aligned = pd.DataFrame({
            "date": aligned_dates,
            "actual": [actual_map[d] for d in aligned_dates],
            "p4": [p4_map[d] for d in aligned_dates],
            "p5": [p5_map[d] for d in aligned_dates],
        })
        plot_phase4_vs_phase5(
            aligned["date"], aligned["actual"], aligned["p4"], aligned["p5"],
            FIGURES_DIR / "phase5_p4_vs_p5.png",
        )

    plot_feature_importance(
        tuned_model, X_train.columns,
        FIGURES_DIR / "phase5_feature_importance.png",
    )

    print("\n=== 已輸出檔案 ===")
    print(f"- {(METRICS_DIR / 'phase5_cv_folds.csv').relative_to(PROJECT_ROOT)}")
    print(f"- {(METRICS_DIR / 'phase5_vs_phase4.csv').relative_to(PROJECT_ROOT)}")
    print(f"- {(METRICS_DIR / 'phase5_best_params.json').relative_to(PROJECT_ROOT)}")
    print(f"- {(FIGURES_DIR / 'phase5_p4_vs_p5.png').relative_to(PROJECT_ROOT)}")
    print(f"- {(FIGURES_DIR / 'phase5_feature_importance.png').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
