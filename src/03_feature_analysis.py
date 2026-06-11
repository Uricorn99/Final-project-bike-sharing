"""Phase 3 補充分析：相關性 / 降維 / 非監督分群。

為符合課程規範流程圖（Data Cleaning → Continuous Conversion →
Feature Extraction → Dimension Reduction → Classification/Clustering →
Validation），本腳本補上三項分析並輸出視覺化：

1. 相關性矩陣 heatmap：觀察特徵間共線性與對 cnt 的線性強度
2. PCA 累積解釋變異圖：評估特徵是否可降維，並說明為何最終仍保留原始維度
3. K-Means 叢集分析：對日資料分為「高 / 中 / 低需求」三群並交叉驗證叢集語意

圖檔輸出至 reports/figures/，叢集摘要表輸出至 reports/metrics/。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from clean import build_clean_dataset  # noqa: E402
from features import build_feature_matrix  # noqa: E402


RANDOM_STATE = 42
N_CLUSTERS = 3
PCA_VARIANCE_THRESHOLD = 0.95

# K-Means 採用業務直覺特徵，避免 lag 訊息支配分群結果
CLUSTER_FEATURE_COLUMNS = [
    "temp", "atemp", "hum", "windspeed",
    "is_weekend", "is_peak_month", "yr",
]


def _ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)


def plot_correlation_heatmap(feature_matrix: pd.DataFrame, target: pd.Series,
                             output_path: Path) -> pd.Series:
    """繪製數值特徵相關性矩陣，並回傳與目標的相關係數排序。"""
    numeric_cols = [
        col for col in feature_matrix.columns
        if pd.api.types.is_numeric_dtype(feature_matrix[col])
    ]
    # 只保留前 14 個重要欄位避免熱圖過密
    priority_cols = [
        "temp", "atemp", "hum", "windspeed", "temp_diff",
        "yr", "month", "day_of_week", "is_weekend", "is_peak_month",
        "cnt_lag_1", "cnt_lag_7", "cnt_rolling_7_mean",
    ]
    selected = [c for c in priority_cols if c in numeric_cols]
    combined = feature_matrix[selected].copy()
    combined["cnt"] = target.values
    corr = combined.corr()

    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, square=False,
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        annot_kws={"size": 8}, ax=ax,
    )
    ax.set_title("Correlation Heatmap of Key Features and Target (cnt)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return corr["cnt"].drop("cnt").sort_values(key=abs, ascending=False)


def plot_pca_cumulative_variance(feature_matrix: pd.DataFrame,
                                 output_path: Path) -> dict:
    """對標準化後的特徵跑 PCA，畫累積解釋變異圖。"""
    numeric_frame = feature_matrix.select_dtypes(include=[np.number]).copy()
    scaled = StandardScaler().fit_transform(numeric_frame)
    pca = PCA(random_state=RANDOM_STATE).fit(scaled)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_components_95 = int(np.searchsorted(cumulative, PCA_VARIANCE_THRESHOLD) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    component_indices = np.arange(1, len(cumulative) + 1)
    ax.plot(component_indices, cumulative, marker="o", color="#2c7fb8")
    ax.axhline(PCA_VARIANCE_THRESHOLD, color="#d62728",
               linestyle="--", linewidth=1, label=f"{PCA_VARIANCE_THRESHOLD:.0%} variance")
    ax.axvline(n_components_95, color="#2ca02c",
               linestyle=":", linewidth=1, label=f"{n_components_95} components")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance Ratio")
    ax.set_title("PCA Cumulative Explained Variance", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {
        "total_components": int(len(cumulative)),
        "n_components_for_95": n_components_95,
        "variance_top5": [float(round(v, 4)) for v in pca.explained_variance_ratio_[:5]],
    }


def run_kmeans_clustering(clean_frame: pd.DataFrame, feature_matrix: pd.DataFrame,
                          target: pd.Series, fig_path: Path,
                          summary_csv_path: Path) -> pd.DataFrame:
    """對日資料做 K-Means 分群，視覺化並產出叢集摘要表。"""
    available_cols = [c for c in CLUSTER_FEATURE_COLUMNS if c in feature_matrix.columns]
    X_cluster = feature_matrix[available_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
    raw_labels = kmeans.fit_predict(X_scaled)

    # 用各叢集的平均 cnt 重排，讓「叢集 0=低、1=中、2=高需求」具直觀語意
    df_with_labels = pd.DataFrame({"raw_label": raw_labels, "cnt": target.values})
    order = (
        df_with_labels.groupby("raw_label")["cnt"].mean()
        .sort_values().index.tolist()
    )
    relabel_map = {raw: new for new, raw in enumerate(order)}
    labels = np.array([relabel_map[r] for r in raw_labels])

    # 對齊 clean_frame 的索引取得 temp 與 dteday；feature_matrix 已 dropna 過暖機期
    cluster_frame = feature_matrix[["temp"]].copy()
    cluster_frame["cnt"] = target.values
    cluster_frame["cluster"] = labels

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = {0: "#3182bd", 1: "#fdae6b", 2: "#e6550d"}
    cluster_titles = {0: "Cluster 0 (Low demand)",
                      1: "Cluster 1 (Mid demand)",
                      2: "Cluster 2 (High demand)"}
    for cid in sorted(cluster_frame["cluster"].unique()):
        subset = cluster_frame[cluster_frame["cluster"] == cid]
        ax.scatter(subset["temp"], subset["cnt"], s=22, alpha=0.6,
                   color=palette[cid], label=cluster_titles[cid])
    ax.set_xlabel("Normalized Temperature (temp)")
    ax.set_ylabel("Rental Count (cnt)")
    ax.set_title("K-Means Clusters of Daily Records (k=3)", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = (
        cluster_frame.groupby("cluster")
        .agg(samples=("cnt", "size"),
             cnt_mean=("cnt", "mean"),
             cnt_median=("cnt", "median"),
             cnt_std=("cnt", "std"),
             temp_mean=("temp", "mean"))
        .round(2)
    )
    summary.to_csv(summary_csv_path)
    return summary


def main() -> None:
    sns.set_theme(style="whitegrid")
    _ensure_dirs()

    data_path = PROJECT_ROOT / "data" / "day.csv"
    clean_df = build_clean_dataset(data_path)
    X, y = build_feature_matrix(clean_df, include_lag_features=True)

    print("=== Phase 3 補充分析 ===")
    print(f"建模樣本數：{len(X)}（已扣除 lag 暖機期）")
    print(f"特徵維度：{X.shape[1]}")

    # 1. 相關性 heatmap
    heatmap_path = FIGURES_DIR / "phase3_corr_heatmap.png"
    corr_with_target = plot_correlation_heatmap(X, y, heatmap_path)
    print("\n[1/3] 相關性 heatmap 已輸出")
    print(f"  → {heatmap_path.relative_to(PROJECT_ROOT)}")
    print("  Top 5 與 cnt 的相關係數：")
    print(corr_with_target.head(5).round(3).to_string())

    # 2. PCA 累積解釋變異
    pca_path = FIGURES_DIR / "phase3_pca_variance.png"
    pca_info = plot_pca_cumulative_variance(X, pca_path)
    print("\n[2/3] PCA 累積解釋變異圖已輸出")
    print(f"  → {pca_path.relative_to(PROJECT_ROOT)}")
    print(f"  總主成分數：{pca_info['total_components']}")
    print(f"  達 95% 變異所需主成分數：{pca_info['n_components_for_95']}")

    # 3. K-Means 叢集
    cluster_fig = FIGURES_DIR / "phase3_kmeans_clusters.png"
    cluster_csv = METRICS_DIR / "phase3_kmeans_summary.csv"
    cluster_summary = run_kmeans_clustering(clean_df, X, y, cluster_fig, cluster_csv)
    print("\n[3/3] K-Means 叢集分析已輸出")
    print(f"  → {cluster_fig.relative_to(PROJECT_ROOT)}")
    print(f"  → {cluster_csv.relative_to(PROJECT_ROOT)}")
    print("  叢集摘要：")
    print(cluster_summary.to_string())

    print("\n[OK] Phase 3 補充分析全部完成")


if __name__ == "__main__":
    main()
