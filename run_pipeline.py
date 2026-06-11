"""一鍵執行完整資料科學流程，依「標準機器學習訓練順序」串接各階段。

標準順序：
    1. 資料清理 + EDA 視覺化         （資料理解）
    2. 特徵分析：相關性 / PCA / 分群  （特徵理解與降維評估）
    3. 模型訓練與橫向比較            （建模）
    4. 超參數調校 + 滾動驗證         （最佳化）
    5. 誤差診斷                      （驗證與檢討）

用法：
    python run_pipeline.py              # 執行全部 5 階段
    python run_pipeline.py --skip-tune  # 跳過第 4、5 階段（耗時的調參與其後診斷）

備註：
- 第 5 階段（誤差診斷）依賴第 4 階段產出的最佳超參數，故 --skip-tune 會一併略過。
- 所有圖表輸出至 reports/figures/，評估指標輸出至 reports/metrics/。
"""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

# 流程腳本依執行順序排列（檔名數字前綴對應報告中的 Phase 階段）
CORE_STAGES = [
    ("Step 1 — 資料清理 + EDA 視覺化", "02_eda.py"),
    ("Step 2 — 特徵分析：相關性 / PCA / 分群", "03_feature_analysis.py"),
    ("Step 3 — 模型訓練與橫向比較", "04_model_training.py"),
]
TUNE_STAGES = [
    ("Step 4 — 超參數調校 + 滾動驗證", "05_model_tuning.py"),
    ("Step 5 — 誤差診斷", "06_error_diagnosis.py"),
]


def run_stage(stage_name: str, script_name: str) -> None:
    """以子腳本方式執行單一階段並計時。

    數字前綴的檔名（如 02_eda.py）不是合法的模組識別字，無法用 import，
    故改用 runpy.run_path 以 __main__ 身分執行其 main()。
    """
    print("\n" + "=" * 70)
    print(f">>> {stage_name}")
    print("=" * 70)
    start = time.perf_counter()
    runpy.run_path(str(SRC_DIR / script_name), run_name="__main__")
    elapsed = time.perf_counter() - start
    print(f"\n[{stage_name}] 完成，耗時 {elapsed:.1f} 秒")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bike Sharing 預測流程")
    parser.add_argument(
        "--skip-tune",
        action="store_true",
        help="跳過第 4、5 階段（超參數調校與其後的誤差診斷）",
    )
    args = parser.parse_args()

    for stage_name, script_name in CORE_STAGES:
        run_stage(stage_name, script_name)

    if args.skip_tune:
        print("\n[INFO] 已指定 --skip-tune，略過 Step 4（調校）與 Step 5（診斷）。")
        return

    for stage_name, script_name in TUNE_STAGES:
        run_stage(stage_name, script_name)

    print("\n" + "=" * 70)
    print("[OK] 全部階段執行完畢。請查看：")
    print("   - reports/figures/  （所有圖表）")
    print("   - reports/metrics/  （評估指標）")
    print("   - report.md         （完整書面報告）")
    print("=" * 70)


if __name__ == "__main__":
    main()

