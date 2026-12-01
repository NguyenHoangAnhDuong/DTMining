"""
XGBoost — Dự đoán giá vàng cho 2 nhánh (base / kmeans) × 3 khoảng dự đoán (h = 1, 7, 30).

Chạy từ thư mục gốc dự án (DTMining/), sau Stage 1 + Stage 2:
    python -m source.model.xgboost_model.train

Thiết kế so sánh công bằng: với mỗi h, 2 nhánh dùng CHUNG MỘT bộ tham số → khác biệt giữa 2 nhánh
chỉ đến từ thông tin giai đoạn K-Means, không lẫn nhiễu do tune riêng.
  1. Feature riêng của XGBoost (features.py), target = log-return h phiên (× 100)
  2. Optuna TPE trên các fold walk-forward cuối của Train (có purge); mục tiêu = MAE trung bình
     của CẢ 2 nhánh → bộ tham số không nghiêng về nhánh nào
  3. Số cây chung: early stopping theo Val ở từng nhánh, lấy trung bình 2 nhánh
  4. Val : fit Train · Test: fit lại Train+Val — đều với tham số + số cây chung
  5. Mỗi dự đoán = trung bình N_SEEDS seed (loại nhiễu do bốc mẫu/cột ngẫu nhiên — thêm cột giai đoạn
     làm thay đổi các lần bốc cột, nên 1 seed có thể tạo chênh lệch giả giữa 2 nhánh)
  6. Out-of-fold trên mọi fold walk-forward → hiệu chỉnh khoảng dự đoán conformal

Output (theo docs/result_contract.md): results/forecasting/xgboost/
Web app: dùng `predict_latest(history, branch, horizon)`.
"""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from source.model.common.data import REGIME_FEATURES, prediction_frame, purge_fold
from source.model.common.metrics import forecast_metrics
from source.model.common.runner import (
    MIN_FOLD_TRAIN, MIN_FOLD_VAL, clean_dir, latest_result, load_folds, save_intervals, save_json,
    setup_logging, write_results,
)
from source.model.xgboost_model.features import build_features, make_dataset
from source.preprocessing_v3.config import BRANCHES, FORECAST_RESULTS, HORIZONS
from source.preprocessing_v3.step08_clustering import assign_regime

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

MODEL_NAME   = "xgboost"
OUT_DIR      = FORECAST_RESULTS / MODEL_NAME
MODEL_DIR    = OUT_DIR / "models"
N_TRIALS     = 30
TUNE_FOLDS   = 3
EARLY_STOP   = 50
MAX_TREES    = 2000
N_SEEDS      = 5
SEED         = 42
TARGET_SCALE = 100.0   # học trên log-return × 100 (%) cho ổn định số học / regularization


def _search_space(trial: optuna.Trial) -> dict:
    return {
        "learning_rate":    trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        "max_depth":        trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 100, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
        "gamma":            trial.suggest_float("gamma", 1e-3, 5.0, log=True),
    }


def _model(params: dict, n_estimators: int, early_stop: bool = True, seed: int = SEED) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=n_estimators, objective="reg:squarederror", tree_method="hist",
        eval_metric="mae", random_state=seed, n_jobs=-1,
        early_stopping_rounds=EARLY_STOP if early_stop else None, **params,
    )


def _xy(df: pd.DataFrame, feats: list[str], target: str):
    return df[feats].to_numpy(dtype=float), df[target].to_numpy() * TARGET_SCALE


def _tune_shared(data: dict, folds, horizon) -> tuple[dict, float]:
    """Một bộ tham số cho cả 2 nhánh: mục tiêu = MAE trung bình trên (nhánh × fold)."""
    prepared = []
    for splits, feats, target in data.values():
        for f in folds[-TUNE_FOLDS:]:
            f_tr, f_vl = purge_fold(splits["train"], f, horizon)
            prepared.append((_xy(f_tr, feats, target), _xy(f_vl, feats, target)))

    def objective(trial):
        p = _search_space(trial)
        maes = []
        for (X_tr, y_tr), (X_vl, y_vl) in prepared:
            m = _model(p, MAX_TREES).fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
            maes.append(mean_absolute_error(y_vl, m.predict(X_vl)))
        return float(np.mean(maes))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study.best_params, study.best_value


def _shared_trees(data: dict, params: dict) -> tuple[int, dict]:
    """Early stopping theo Val ở từng nhánh → số cây chung = trung bình."""
    per_branch = {}
    for b, (splits, feats, target) in data.items():
        X_tr, y_tr = _xy(splits["train"], feats, target)
        X_va, y_va = _xy(splits["val"], feats, target)
        m = _model(params, MAX_TREES).fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        per_branch[b] = int(m.best_iteration) + 1
    return max(1, int(round(np.mean(list(per_branch.values()))))), per_branch


def _fit_seeds(params, n_trees, X, y) -> list[xgb.XGBRegressor]:
    return [_model(params, n_trees, early_stop=False, seed=SEED + s).fit(X, y, verbose=False)
            for s in range(N_SEEDS)]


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
        m.save_model(MODEL_DIR / f"{branch}_h{horizon}_s{s}.json")
    save_json(MODEL_DIR / f"{branch}_h{horizon}_features.json", feats)
    save_intervals(MODEL_DIR, branch, horizon, oof)

    preds = pd.concat([oof, prediction_frame(va, lr_val, MODEL_NAME, branch, horizon, "val"),
                       prediction_frame(te, lr_test, MODEL_NAME, branch, horizon, "test")])
    gain = np.mean([m.feature_importances_ for m in final], axis=0)
    imp = pd.DataFrame({"model": MODEL_NAME, "branch": branch, "horizon": horizon,
                        "feature": feats, "importance_gain": gain})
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
        "xgboost_version": xgb.__version__,
        "shared_params": True,
        "tuning": f"Optuna TPE, {N_TRIALS} trials, {TUNE_FOLDS} walk-forward folds cuối (purged); "
                  "mục tiêu = MAE trung bình của cả 2 nhánh → CHUNG tham số cho 2 nhánh",
        "final_fit": f"Số cây chung (trung bình early stopping theo Val của 2 nhánh); Val: fit Train; "
                     f"Test: fit Train+Val; trung bình {N_SEEDS} seed",
        "importance": "gain (trung bình các seed)",
        "runs": meta,
    }, imps)
    logger.info("Results → %s", OUT_DIR)


# ── Dùng cho web app ───────────────────────────────────────────────────────
def predict_latest(history: pd.DataFrame, branch: str, horizon: int) -> dict:
    """
    history: dữ liệu dạng base_dataset (≥ 200 phiên gần nhất, có cột Date, Gold Price, *_logret, ...).
    Nhánh kmeans: gọi model K-Means để gán giai đoạn TRƯỚC, rồi mới dự đoán.
    """
    df = history.sort_values("Date").reset_index(drop=True)
    regime = None
    if branch == "kmeans":
        df = assign_regime(df)
        regime = df["market_phase"].iloc[-1]
    df, _ = build_features(df)
    feats = json.loads((MODEL_DIR / f"{branch}_h{horizon}_features.json").read_text(encoding="utf-8"))
    last = df.iloc[[-1]]
    X = last[feats].to_numpy(dtype=float)
    preds = []
    for path in sorted(MODEL_DIR.glob(f"{branch}_h{horizon}_s*.json")):
        m = xgb.XGBRegressor(); m.load_model(path)
        preds.append(float(m.predict(X)[0]))
    lr = float(np.mean(preds)) / TARGET_SCALE
    return latest_result(MODEL_DIR, branch, horizon, last["Date"].iloc[0], float(last["Gold Price"].iloc[0]),
                         lr, regime, all(c in feats for c in REGIME_FEATURES))


if __name__ == "__main__":
    run()
