"""
Phần "khung chạy" dùng chung cho mọi model — KHÔNG tạo feature.

Gom những việc lặp lại giống hệt nhau giữa các model để mọi model xuất kết quả cùng một định dạng
(docs/result_contract.md) và cùng cách tính khoảng dự đoán:
  - đọc các fold walk-forward
  - lưu / đọc độ rộng khoảng dự đoán conformal (hiệu chỉnh trên dự đoán out-of-fold)
  - ghi metrics.csv, predictions.csv, feature_importance.csv, metadata.json
  - đóng gói kết quả `predict_latest()` cho web app
"""
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from source.model.common.intervals import fit_widths
from source.model.common.metrics import metrics_table
from source.preprocessing_v3.config import BRANCHES, HORIZONS, SPLIT_DIR

MIN_FOLD_TRAIN = 250   # bỏ fold walk-forward quá ngắn khi tạo dự đoán out-of-fold
MIN_FOLD_VAL   = 50


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")


def load_folds() -> list[dict]:
    with open(SPLIT_DIR / "walk_forward_splits.json", encoding="utf-8") as fh:
        return json.load(fh)


def clean_dir(model_dir: Path) -> None:
    """Xóa file model cũ của lần train trước (chỉ file trong thư mục models/ của model đó)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    for f in model_dir.iterdir():
        if f.is_file():
            f.unlink()


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)


def save_intervals(model_dir: Path, branch: str, horizon: int, oof: pd.DataFrame) -> None:
    """Độ rộng conformal từ dự đoán out-of-fold: base = một độ rộng chung, kmeans = theo giai đoạn."""
    widths = fit_widths(oof, conditional=(branch == "kmeans"))
    save_json(model_dir / f"{branch}_h{horizon}_intervals.json",
              {str(lv): {(r or "_all"): q for r, q in w.items()} for lv, w in widths.items()})


def latest_result(model_dir: Path, branch: str, horizon: int, date, price_t: float, lr: float,
                  regime: str | None, uses_regime: bool) -> dict:
    """Định dạng chung của predict_latest() (giống XGBoost) để web app dùng mọi model như nhau."""
    widths = json.loads((model_dir / f"{branch}_h{horizon}_intervals.json").read_text(encoding="utf-8"))
    intervals = {}
    for lv, w in widths.items():
        q = w.get(regime, w["_all"]) if regime else w["_all"]
        intervals[lv] = (price_t * float(np.exp(lr - q)), price_t * float(np.exp(lr + q)))
    return {"date": date, "price_t": price_t, "pred_price": price_t * float(np.exp(lr)),
            "pred_logret": lr, "intervals": intervals, "regime": regime, "branch": branch,
            "horizon": horizon, "uses_regime_features": uses_regime}


def write_results(out_dir: Path, model_name: str, preds: list[pd.DataFrame], metadata: dict,
                  importance: list[pd.DataFrame] | None = None) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    if importance:
        pd.concat(importance, ignore_index=True).to_csv(out_dir / "feature_importance.csv", index=False)
    metrics = metrics_table(preds, model_name)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    save_json(out_dir / "metadata.json", {
        "model": model_name, "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "tasks": BRANCHES, "clustering_algorithm": "kmeans", "horizons": HORIZONS,
        "dataset_version": "processed_v3", "target": "target_logret_h{h} (quy đổi ra giá khi đánh giá)",
        **metadata,
    })
    logging.getLogger(model_name).info(
        "Test metrics:\n%s", metrics[metrics["split"] == "test"].round(4).to_string(index=False))
    return metrics
