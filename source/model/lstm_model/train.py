"""
LSTM — Dự đoán giá vàng cho 2 nhánh (base / kmeans) × 3 khoảng dự đoán (h = 1, 7, 30).

Chạy từ thư mục gốc dự án (DTMining/), sau Stage 1 + Stage 2:
    python -m source.model.lstm_model.train

Quy trình cho mỗi (nhánh, h) — giống hệt nhau giữa 2 nhánh:
  1. Cửa sổ L phiên của feature từng bước (features.py), chuẩn hóa theo tập fit; target log-return h phiên
  2. Optuna TPE (ít trial vì mạng nơ-ron tốn thời gian) trên các fold walk-forward cuối của Train (có purge):
     độ dài cửa sổ, số nơ-ron ẩn, dropout, learning rate, weight decay
  3. Model Val : train trên Train, early stopping theo Val → số epoch tốt nhất
  4. Model Test: train lại trên Train+Val đúng số epoch đó
     Val/Test lấy TRUNG BÌNH N_SEEDS lần khởi tạo ngẫu nhiên → giảm nhiễu do khởi tạo (quan trọng khi so 2 nhánh)
  5. Dự đoán out-of-fold trên các fold walk-forward → hiệu chỉnh khoảng dự đoán conformal

Hàm loss: Huber trên target chuẩn hóa (bền với các phiên biến động cực đoan).

Output: results/forecasting/lstm/ (metrics, predictions, training_history, metadata, models/*.pt)
Web app: `predict_latest(history, branch, horizon)`.
"""
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from source.model.common.data import (
    prediction_frame, read_branch, target_col, target_date_col, usable_mask,
)
from source.model.common.metrics import forecast_metrics
from source.model.common.runner import (
    MIN_FOLD_TRAIN, MIN_FOLD_VAL, clean_dir, latest_result, load_folds, save_intervals, save_json, setup_logging,
    write_results,
)
from source.model.lstm_model.features import (
    REGIME_ONEHOT, Scaler, build_step_features, step_columns, valid_end_rows, windows,
)
from source.preprocessing_v3.config import BRANCHES, FORECAST_RESULTS, HORIZONS, TRAIN_END, VAL_END
from source.preprocessing_v3.step08_clustering import assign_regime

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

MODEL_NAME   = "lstm"
OUT_DIR      = FORECAST_RESULTS / MODEL_NAME
MODEL_DIR    = OUT_DIR / "models"
N_TRIALS     = 10
TUNE_FOLDS   = 2
MAX_EPOCHS   = 80
PATIENCE     = 8
BATCH        = 128
N_SEEDS      = 3
SEED         = 42
TARGET_SCALE = 100.0
WINDOW_GRID  = [20, 40, 60]

torch.set_num_threads(max(1, min(8, torch.get_num_threads())))


class LSTMRegressor(nn.Module):
    def __init__(self, n_feat: int, hidden: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


# ── dữ liệu ────────────────────────────────────────────────────────────────
class Data:
    """Chuỗi liên tục của một nhánh + feature từng bước (chưa chuẩn hóa)."""

    def __init__(self, branch: str):
        self.df, self.base_feats = build_step_features(read_branch(branch))
        self.cols = step_columns(self.base_feats, branch)
        self.X = self.df[self.cols].to_numpy(dtype=float)
        self.dates = self.df["Date"]

    def rows(self, h: int, window: int, start=None, end=None, target_end=None) -> np.ndarray:
        """Chỉ số dòng mẫu: đủ cửa sổ, có target, purge theo split và theo `target_end` (nếu có)."""
        ok = valid_end_rows(self.df, self.base_feats, window) & usable_mask(self.df, h).to_numpy()
        if start is not None:
            ok &= (self.dates >= pd.Timestamp(start)).to_numpy()
        if end is not None:
            ok &= (self.dates <= pd.Timestamp(end)).to_numpy()
        if target_end is not None:
            ok &= (pd.to_datetime(self.df[target_date_col(h)]) <= pd.Timestamp(target_end)).to_numpy()
        return np.flatnonzero(ok)

    def y(self, rows: np.ndarray, h: int) -> np.ndarray:
        return self.df[target_col(h)].to_numpy()[rows] * TARGET_SCALE


# ── huấn luyện ─────────────────────────────────────────────────────────────
def _train(Xtr, ytr, p: dict, seed: int, epochs: int, Xvl=None, yvl=None):
    """Trả về (model, epoch tốt nhất, lịch sử loss). Có (Xvl, yvl) → early stopping theo MAE trên tập đó."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = LSTMRegressor(Xtr.shape[2], p["hidden"], p["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn = nn.HuberLoss(delta=1.0)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv = torch.from_numpy(Xvl) if Xvl is not None else None
    best, best_ep, best_state, wait, hist = np.inf, epochs, None, 0, []
    gen = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        tot = 0.0
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        rec = {"epoch": ep, "train_loss": tot / len(Xt)}
        if Xv is not None:
            mae = float(np.mean(np.abs(_predict(model, Xvl) - yvl)))
            rec["val_mae_std"] = mae
            if mae < best - 1e-5:
                best, best_ep, wait = mae, ep, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    hist.append(rec)
                    break
        hist.append(rec)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, hist


@torch.no_grad()
def _predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[i:i + 2048])).numpy() for i in range(0, len(X), 2048)])


def _prepare(data: Data, fit_rows: np.ndarray, eval_rows: list[np.ndarray], h: int, window: int):
    """Chuẩn hóa theo tập fit (feature + target), cắt cửa sổ. Trả về (Xfit, yfit, [Xeval...], scaler, y_std)."""
    first = max(0, fit_rows.min() - window + 1)
    scaler = Scaler().fit(data.X[first:fit_rows.max() + 1])
    Xs = scaler.transform(data.X)
    y_fit = data.y(fit_rows, h)
    y_std = float(np.std(y_fit)) or 1.0
    return (windows(Xs, fit_rows, window), (y_fit / y_std).astype(np.float32),
            [windows(Xs, r, window) for r in eval_rows], scaler, y_std)


def _search_space(trial: optuna.Trial) -> dict:
    return {
        "window":       trial.suggest_categorical("window", WINDOW_GRID),
        "hidden":       trial.suggest_categorical("hidden", [16, 32, 64]),
        "dropout":      trial.suggest_float("dropout", 0.0, 0.4),
        "lr":           trial.suggest_float("lr", 3e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }


def _tune_shared(datas: dict, h: int, folds: list[dict]) -> tuple[dict, float]:
    """Một bộ tham số cho cả 2 nhánh: mục tiêu = MAE trung bình trên (nhánh × fold)."""
    def objective(trial):
        p, maes = _search_space(trial), []
        for data in datas.values():
            for f in folds[-TUNE_FOLDS:]:
                fit = data.rows(h, p["window"], end=f["train_end"], target_end=f["train_end"])
                ev = data.rows(h, p["window"], start=f["val_start"], end=f["val_end"], target_end=f["val_end"])
                Xf, yf, (Xe,), _, y_std = _prepare(data, fit, [ev], h, p["window"])
                ye = data.y(ev, h) / y_std
                _, _, hist = _train(Xf, yf, p, SEED, MAX_EPOCHS, Xe, ye)
                maes.append(min(r["val_mae_std"] for r in hist) * y_std)
        return float(np.mean(maes))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study.best_params, study.best_value


def _split_rows(data: Data, h: int, w: int):
    return (data.rows(h, w, end=TRAIN_END),
            data.rows(h, w, start=pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1), end=VAL_END),
            data.rows(h, w, start=pd.Timestamp(VAL_END) + pd.Timedelta(days=1)))


def _shared_epochs(datas: dict, h: int, p: dict) -> tuple[int, dict, list]:
    """Early stopping theo Val (N_SEEDS lần) ở từng nhánh → số epoch chung = trung vị mọi lần chạy."""
    epochs, history = {}, []
    for b, data in datas.items():
        tr, va, _ = _split_rows(data, h, p["window"])
        Xf, yf, (Xva,), _, y_std = _prepare(data, tr, [va], h, p["window"])
        yva = data.y(va, h) / y_std
        epochs[b] = []
        for s in range(N_SEEDS):
            _, ep, hist = _train(Xf, yf, p, SEED + s, MAX_EPOCHS, Xva, yva)
            epochs[b].append(ep)
            history += [{"branch": b, "horizon": h, "seed": SEED + s, **r} for r in hist]
    n_epochs = max(1, int(round(np.median(sum(epochs.values(), [])))))
    return n_epochs, epochs, history


def train_one(data: Data, branch: str, h: int, folds: list[dict], p: dict, n_epochs: int) -> dict:
    t0 = time.time()
    w = p["window"]
    tr, va, te = _split_rows(data, h, w)

    # Model Val: fit Train, số epoch chung (trung bình N_SEEDS)
    Xf, yf, (Xva,), _, y_std = _prepare(data, tr, [va], h, w)
    lr_val = np.mean([_predict(_train(Xf, yf, p, SEED + s, n_epochs)[0], Xva) * y_std
                      for s in range(N_SEEDS)], axis=0) / TARGET_SCALE

    # Model Test: Train+Val, số epoch cố định (trung bình N_SEEDS) → lưu cho web app
    trva = np.concatenate([tr, va])
    Xf, yf, (Xte,), scaler, y_std_t = _prepare(data, trva, [te], h, w)
    test_preds, states = [], []
    for s in range(N_SEEDS):
        m, _, _ = _train(Xf, yf, p, SEED + s, n_epochs)
        test_preds.append(_predict(m, Xte) * y_std_t); states.append(m.state_dict())
    lr_test = np.mean(test_preds, axis=0) / TARGET_SCALE

    # Out-of-fold (1 seed) cho khoảng dự đoán
    oof = []
    for f in folds:
        fit = data.rows(h, w, end=f["train_end"], target_end=f["train_end"])
        ev = data.rows(h, w, start=f["val_start"], end=f["val_end"], target_end=f["val_end"])
        if len(fit) < MIN_FOLD_TRAIN or len(ev) < MIN_FOLD_VAL:
            continue
        Xo, yo, (Xe,), _, ys = _prepare(data, fit, [ev], h, w)
        m, _, _ = _train(Xo, yo, p, SEED, n_epochs)
        oof.append(prediction_frame(data.df.iloc[ev].reset_index(drop=True), _predict(m, Xe) * ys / TARGET_SCALE,
                                    MODEL_NAME, branch, h, "cv"))
    oof = pd.concat(oof)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"params": p, "cols": data.cols, "n_epochs": n_epochs, "y_std": y_std_t,
                "scaler_mean": scaler.mean, "scaler_std": scaler.std, "states": states},
               MODEL_DIR / f"{branch}_h{h}.pt")
    save_intervals(MODEL_DIR, branch, h, oof)

    val_df, te_df = data.df.iloc[va].reset_index(drop=True), data.df.iloc[te].reset_index(drop=True)
    preds = pd.concat([oof, prediction_frame(val_df, lr_val, MODEL_NAME, branch, h, "val"),
                       prediction_frame(te_df, lr_test, MODEL_NAME, branch, h, "test")])
    tm = forecast_metrics(te_df["Gold Price"], te_df[f"target_price_h{h}"], te_df["Gold Price"] * np.exp(lr_test),
                          te_df[target_col(h)], lr_test)
    logger.info("%-6s h=%-2d | epochs=%d | Test MAE=%.2f MASE=%.4f DA=%.1f%% | %.0fs",
                branch, h, n_epochs, tm["MAE"], tm["MASE"], tm["DA"], time.time() - t0)
    return dict(preds=preds, meta=dict(n_step_features=len(data.cols),
                                       rows={"train": len(tr), "val": len(va), "test": len(te)}))


def run():
    setup_logging()
    folds = load_folds()
    clean_dir(MODEL_DIR)
    datas = {b: Data(b) for b in BRANCHES}
    preds, hists, meta = [], [], {}
    for h in HORIZONS:
        t0 = time.time()
        p, cv_mae = _tune_shared(datas, h, folds)
        n_epochs, per_branch, history = _shared_epochs(datas, h, p)
        hists.append(pd.DataFrame(history))
        logger.info("h=%-2d | tham số chung %s (CV MAE TB 2 nhánh = %.4f%%) | epoch chung=%d (ES: %s) | %.0fs",
                    h, p, cv_mae, n_epochs, per_branch, time.time() - t0)
        meta[f"h{h}"] = dict(params=p, n_epochs=n_epochs, es_epochs_per_branch=per_branch, cv_mae_pct=cv_mae)
        for b in BRANCHES:
            r = train_one(datas[b], b, h, folds, p, n_epochs)
            preds.append(r["preds"])
            meta[f"h{h}"][b] = r["meta"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(hists, ignore_index=True).to_csv(OUT_DIR / "training_history.csv", index=False)
    write_results(OUT_DIR, MODEL_NAME, preds, {
        "torch_version": torch.__version__,
        "architecture": "LSTM 1 lớp → Dropout → Linear; loss Huber trên target chuẩn hóa; AdamW",
        "shared_params": True,
        "tuning": f"Optuna TPE, {N_TRIALS} trials, {TUNE_FOLDS} walk-forward folds cuối (purged); "
                  "mục tiêu = MAE trung bình của cả 2 nhánh → CHUNG tham số cho 2 nhánh",
        "final_fit": f"Số epoch chung = trung vị early stopping (patience {PATIENCE}) theo Val của 2 nhánh × "
                     f"{N_SEEDS} seed; Val: fit Train; Test: refit Train+Val với số epoch "
                     f"trung vị; dự đoán Val/Test = trung bình {N_SEEDS} seed",
        "runs": meta,
    })
    logger.info("Results → %s", OUT_DIR)


# ── Dùng cho web app ───────────────────────────────────────────────────────
_CACHE: dict = {}


def predict_latest(history: pd.DataFrame, branch: str, horizon: int) -> dict:
    """history: dữ liệu dạng base_dataset (≥ 260 phiên). Nhánh kmeans: gán giai đoạn bằng K-Means TRƯỚC."""
    key = (branch, horizon)
    if key not in _CACHE:
        _CACHE[key] = torch.load(MODEL_DIR / f"{branch}_h{horizon}.pt", weights_only=False)
    ck = _CACHE[key]
    df = history.sort_values("Date").reset_index(drop=True)
    regime = None
    if branch == "kmeans":
        df = assign_regime(df)
        regime = df["market_phase"].iloc[-1]
    df, _ = build_step_features(df)
    w = ck["params"]["window"]
    Xs = Scaler(ck["scaler_mean"], ck["scaler_std"]).transform(df[ck["cols"]].to_numpy(dtype=float))
    X = windows(Xs, np.array([len(df) - 1]), w)
    preds = []
    for st in ck["states"]:
        m = LSTMRegressor(X.shape[2], ck["params"]["hidden"], ck["params"]["dropout"])
        m.load_state_dict(st)
        preds.append(_predict(m, X)[0])
    lr = float(np.mean(preds)) * ck["y_std"] / TARGET_SCALE
    last = df.iloc[-1]
    return latest_result(MODEL_DIR, branch, horizon, last["Date"], float(last["Gold Price"]), lr, regime,
                         all(c in ck["cols"] for c in REGIME_ONEHOT))


if __name__ == "__main__":
    run()
