"""
LightGBM — Dự đoán giá vàng cho 2 nhánh (base / kmeans) × 3 khoảng dự đoán (h = 1, 7, 30).

Chạy từ thư mục gốc dự án (DTMining/), sau Stage 1 + Stage 2:
    python -m source.model.lightgbm_model.train

Thiết kế so sánh công bằng (giống XGBoost): với mỗi h, 2 nhánh dùng CHUNG MỘT bộ tham số.
  1. Feature dạng bảng (features.py, dùng chung với XGBoost), target = log-return h phiên (× 100)
  2. Optuna TPE trên các fold walk-forward cuối của Train (có purge); mục tiêu = MAE trung bình của CẢ 2 nhánh
     — không gian tham số riêng của LightGBM: num_leaves (cây mọc theo lá), min_child_samples, ...
  3. Số cây chung: early stopping theo Val ở từng nhánh, lấy trung bình
  4. Val: fit Train · Test: fit lại Train+Val · mỗi dự đoán = trung bình N_SEEDS seed
  5. Out-of-fold trên mọi fold walk-forward → hiệu chỉnh khoảng dự đoán conformal

Output: results/forecasting/lightgbm/ (metrics, predictions, feature_importance, metadata, models/)
Web app: `predict_latest(history, branch, horizon)`.
"""
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from source.model.common.data import REGIME_FEATURES, prediction_frame, purge_fold
from source.model.common.metrics import forecast_metrics
from source.model.common.runner import (
    MIN_FOLD_TRAIN, MIN_FOLD_VAL, clean_dir, latest_result, load_folds, save_intervals, save_json,
    setup_logging, write_results,
)
from source.model.lightgbm_model.features import build_features, make_dataset
from source.preprocessing_v3.config import BRANCHES, FORECAST_RESULTS, HORIZONS
from source.preprocessing_v3.step08_clustering import assign_regime

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", module="lightgbm")
logger = logging.getLogger(__name__)

MODEL_NAME   = "lightgbm"
OUT_DIR      = FORECAST_RESULTS / MODEL_NAME
MODEL_DIR    = OUT_DIR / "models"
N_TRIALS     = 30
TUNE_FOLDS   = 3
EARLY_STOP   = 50
MAX_TREES    = 2000
N_SEEDS      = 5
SEED         = 42
TARGET_SCALE = 100.0


def _search_space(trial: optuna.Trial) -> dict:
    return {
        "learning_rate":     trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "num_leaves":        trial.suggest_int("num_leaves", 4, 63, log=True),
        "max_depth":         trial.suggest_int("max_depth", 2, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
        "min_split_gain":    trial.suggest_float("min_split_gain", 1e-4, 1.0, log=True),
    }


def _model(params: dict, n_estimators: int, seed: int = SEED) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(n_estimators=n_estimators, objective="regression", subsample_freq=1,
                             random_state=seed, n_jobs=-1, verbose=-1, **params)


def _xy(df: pd.DataFrame, feats: list[str], target: str):
    return df[feats].to_numpy(dtype=float), df[target].to_numpy() * TARGET_SCALE


def _fit_es(params, X_tr, y_tr, X_vl, y_vl) -> lgb.LGBMRegressor:
    return _model(params, MAX_TREES).fit(
        X_tr, y_tr, eval_set=[(X_vl, y_vl)], eval_metric="l1",
        callbacks=[lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False)])


def _tune_shared(data: dict, folds, horizon) -> tuple[dict, float]:
    """Một bộ tham số cho cả 2 nhánh: mục tiêu = MAE trung bình trên (nhánh × fold)."""
    prepared = []
    for splits, feats, target in data.values():
        for f in folds[-TUNE_FOLDS:]:
            f_tr, f_vl = purge_fold(splits["train"], f, horizon)
            prepared.append((_xy(f_tr, feats, target), _xy(f_vl, feats, target)))

    def objective(trial):
        p = _search_space(trial)
        return float(np.mean([mean_absolute_error(y_vl, _fit_es(p, X_tr, y_tr, X_vl, y_vl).predict(X_vl))
                              for (X_tr, y_tr), (X_vl, y_vl) in prepared]))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study.best_params, study.best_value


def _shared_trees(data: dict, params: dict) -> tuple[int, dict]:
    per_branch = {}
    for b, (splits, feats, target) in data.items():
        m = _fit_es(params, *_xy(splits["train"], feats, target), *_xy(splits["val"], feats, target))
        per_branch[b] = max(1, int(m.best_iteration_ or MAX_TREES))
    return max(1, int(round(np.mean(list(per_branch.values()))))), per_branch


def _fit_seeds(params, n_trees, X, y) -> list[lgb.LGBMRegressor]:
    return [_model(params, n_trees, seed=SEED + s).fit(X, y) for s in range(N_SEEDS)]


def _predict(models, X) -> np.ndarray:
    return np.mean([m.predict(X) for m in models], axis=0) / TARGET_SCALE


def train_branch(branch: str, horizon: int, splits, feats, target, params, n_trees, folds) -> dict:
    tr, va, te = splits["train"], splits["val"], splits["test"]
    X_va, X_te = _xy(va, feats, target)[0], _xy(te, feats, target)[0]

    lr_val = _predict(_fit_seeds(params, n_trees, *_xy(tr, feats, target)), X_va)
    final = _fit_seeds(params, n_trees, *_xy(pd.concat([tr, va]), feats, target))
    lr_test = _predict(final, X_te)

    oof = []
    for fold in folds:
        f_tr, f_vl = purge_fold(tr, fold, horizon)
        if len(f_tr) < MIN_FOLD_TRAIN or len(f_vl) < MIN_FOLD_VAL:
            continue
        ms = _fit_seeds(params, n_trees, *_xy(f_tr, feats, target))
        oof.append(prediction_frame(f_vl, _predict(ms, _xy(f_vl, feats, target)[0]), MODEL_NAME, branch, horizon, "cv"))
    oof = pd.concat(oof)

    for s, m in enumerate(final):
        m.booster_.save_model(str(MODEL_DIR / f"{branch}_h{horizon}_s{s}.txt"))
    save_json(MODEL_DIR / f"{branch}_h{horizon}_features.json", feats)
    save_intervals(MODEL_DIR, branch, horizon, oof)

    preds = pd.concat([oof, prediction_frame(va, lr_val, MODEL_NAME, branch, horizon, "val"),
                       prediction_frame(te, lr_test, MODEL_NAME, branch, horizon, "test")])
    gain = np.mean([m.booster_.feature_importance(importance_type="gain") for m in final], axis=0)
    imp = pd.DataFrame({"model": MODEL_NAME, "branch": branch, "horizon": horizon,
                        "feature": feats, "importance_gain": gain / max(gain.sum(), 1e-12)})
    tm = forecast_metrics(te["Gold Price"], te[f"target_price_h{horizon}"],
                          te["Gold Price"] * np.exp(lr_test), te[target], lr_test)
    logger.info("%-6s h=%-2d | %d feats | Test MAE=%.2f MASE=%.4f DA=%.1f%%",
                branch, horizon, len(feats), tm["MAE"], tm["MASE"], tm["DA"])
    return dict(preds=preds, importance=imp, rows={k: len(v) for k, v in splits.items()}, n_features=len(feats))


def run():
    setup_logging()
    clean_dir(MODEL_DIR)
    folds = load_folds()
    preds, imps, meta = [], [], {}
    for h in HORIZONS:
        t0 = time.time()
        data = {b: make_dataset(b, h) for b in BRANCHES}
        params, cv_mae = _tune_shared(data, folds, h)
        n_trees, per_branch = _shared_trees(data, params)
        logger.info("h=%-2d | tham số chung (CV MAE TB 2 nhánh = %.4f%%) | cây chung=%d (ES: %s)",
                    h, cv_mae, n_trees, per_branch)
        meta[f"h{h}"] = dict(params=params, n_trees=n_trees, es_trees_per_branch=per_branch, cv_mae_pct=cv_mae)
        for b in BRANCHES:
            r = train_branch(b, h, *data[b], params, n_trees, folds)
            preds.append(r["preds"]); imps.append(r["importance"])
            meta[f"h{h}"][b] = dict(rows=r["rows"], n_features=r["n_features"])
        logger.info("h=%-2d xong trong %.0fs", h, time.time() - t0)

    write_results(OUT_DIR, MODEL_NAME, preds, {
        "lightgbm_version": lgb.__version__,
        "features": "Dùng chung feature dạng bảng với XGBoost (xgboost_model/features.py)",
        "shared_params": True,
        "tuning": f"Optuna TPE, {N_TRIALS} trials, {TUNE_FOLDS} walk-forward folds cuối (purged); "
                  "mục tiêu = MAE trung bình của cả 2 nhánh → CHUNG tham số cho 2 nhánh",
        "final_fit": f"Số cây chung (trung bình early stopping theo Val của 2 nhánh); Val: fit Train; "
                     f"Test: fit Train+Val; trung bình {N_SEEDS} seed",
        "importance": "gain (chuẩn hóa tổng = 1, trung bình các seed)",
        "runs": meta,
    }, imps)
    logger.info("Results → %s", OUT_DIR)


# ── Dùng cho web app ───────────────────────────────────────────────────────
def predict_latest(history: pd.DataFrame, branch: str, horizon: int) -> dict:
    """history: dữ liệu dạng base_dataset (≥ 200 phiên). Nhánh kmeans: gán giai đoạn bằng K-Means TRƯỚC."""
    df = history.sort_values("Date").reset_index(drop=True)
    regime = None
    if branch == "kmeans":
        df = assign_regime(df)
        regime = df["market_phase"].iloc[-1]
    df, _ = build_features(df)
    feats = json.loads((MODEL_DIR / f"{branch}_h{horizon}_features.json").read_text(encoding="utf-8"))
    last = df.iloc[[-1]]
    X = last[feats].to_numpy(dtype=float)
    preds = [float(lgb.Booster(model_file=str(p)).predict(X)[0])
             for p in sorted(MODEL_DIR.glob(f"{branch}_h{horizon}_s*.txt"))]
    lr = float(np.mean(preds)) / TARGET_SCALE
    return latest_result(MODEL_DIR, branch, horizon, last["Date"].iloc[0], float(last["Gold Price"].iloc[0]),
                         lr, regime, all(c in feats for c in REGIME_FEATURES))


if __name__ == "__main__":
    run()
