"""
Prophet — Dự đoán giá vàng cho 2 nhánh (base / kmeans) × 3 khoảng dự đoán (h = 1, 7, 30).

Chạy từ thư mục gốc dự án (DTMining/), sau Stage 1 + Stage 2:
    python -m source.model.prophet_model.train

Prophet không cập nhật theo từng ngày như ARIMA, nên đánh giá theo kiểu ROLLING-ORIGIN:
  - Chia giai đoạn đánh giá thành các khối REFIT phiên; đầu mỗi khối fit lại Prophet trên mọi dữ liệu
    TRƯỚC khối (không nhìn tương lai), rồi dự đoán cho từng ngày t trong khối:
        log-return h phiên = ŷ(t+h) − ŷ(t)   (giá dự đoán neo vào giá thực tế ngày t)
  - Một lần fit phục vụ cả 3 khoảng h.

Quy trình cho mỗi nhánh (giống hệt nhau giữa 2 nhánh):
  1. Chọn cấu hình (changepoint_prior_scale × cửa sổ fit) trên các fold walk-forward cuối của Train
  2. Val  : rolling-origin qua 2018–2019 (refit mỗi tháng)
  3. Test : rolling-origin qua 2020–2022 (refit mỗi tháng, dữ liệu fit gồm cả Val)
  4. Out-of-fold trên mọi fold walk-forward (refit mỗi quý) → hiệu chỉnh khoảng dự đoán
  5. Lưu model fit trên Train+Val cho web app

Output: results/forecasting/prophet/ (metrics, predictions, feature_importance (nhánh kmeans), metadata, models/)
Web app: `predict_latest(history, branch, horizon)`.
"""
import itertools
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import prophet
from joblib import Parallel, delayed
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json
from prophet.utilities import regressor_coefficients

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from source.model.common.data import (
    prediction_frame, read_branch, target_col, target_date_col, usable_mask,
)
from source.model.common.metrics import forecast_metrics
from source.model.common.runner import (
    MIN_FOLD_VAL, latest_result, load_folds, save_intervals, save_json, setup_logging, write_results,
)
from source.model.prophet_model.features import (
    REGIME_REGRESSORS, build_frame, future_regressors, regressors,
)
from source.preprocessing_v3.config import BRANCHES, FORECAST_RESULTS, HORIZONS, TEST_START, VAL_START, VAL_END
from source.preprocessing_v3.step08_clustering import assign_regime

for name in ("cmdstanpy", "prophet"):
    logging.getLogger(name).disabled = True
warnings.filterwarnings("ignore", module="prophet")
logger = logging.getLogger(__name__)

MODEL_NAME   = "prophet"
OUT_DIR      = FORECAST_RESULTS / MODEL_NAME
MODEL_DIR    = OUT_DIR / "models"
REFIT_EVAL   = 21    # refit mỗi tháng giao dịch trên Val / Test
REFIT_CV     = 63    # refit mỗi quý trên các fold walk-forward (nhiều fold → giảm thời gian)
TUNE_FOLDS   = 3
CPS_GRID     = [0.01, 0.05, 0.3]      # changepoint_prior_scale: xu hướng cứng ↔ linh hoạt
WINDOW_GRID  = [None, 5]              # fit trên toàn bộ lịch sử hoặc 5 năm gần nhất
MIN_FIT_ROWS = 500
N_JOBS       = -1    # các khối rolling-origin độc lập → fit song song


def _fit(hist: pd.DataFrame, branch: str, cfg: dict) -> Prophet:
    if cfg["window_years"]:
        hist = hist[hist["ds"] > hist["ds"].iloc[-1] - pd.DateOffset(years=cfg["window_years"])]
    m = Prophet(changepoint_prior_scale=cfg["cps"], yearly_seasonality=True, weekly_seasonality=True,
                daily_seasonality=False, uncertainty_samples=0)
    for c in regressors(branch):
        m.add_regressor(c)
    return m.fit(hist[["ds", "y", *regressors(branch)]])


def _predict_lr(m: Prophet, rows: pd.DataFrame, branch: str, regime_col: str) -> dict[int, np.ndarray]:
    """Log-return dự đoán h phiên cho từng dòng gốc t trong `rows`, mọi h."""
    regs = regressors(branch)
    now = m.predict(rows[["ds", *regs]])["yhat"].to_numpy()
    out = {}
    for h in HORIZONS:
        ds_h = pd.to_datetime(rows[target_date_col(h)]) if target_date_col(h) in rows else pd.Series(pd.NaT, index=rows.index)
        ds_h = ds_h.fillna(rows["ds"] + pd.offsets.BDay(h))
        fut = ds_h.rename("ds").to_frame()
        if regs:
            fut = pd.concat([fut, future_regressors(rows, regime_col, h)[regs]], axis=1)
        out[h] = m.predict(fut)["yhat"].to_numpy() - now
    return out


def rolling_origin(df: pd.DataFrame, start, end, branch: str, cfg: dict, refit: int) -> pd.DataFrame:
    """Dự đoán mọi ngày trong [start, end], refit mỗi `refit` phiên chỉ trên dữ liệu trước khối."""
    idx = np.flatnonzero(((df["ds"] >= pd.Timestamp(start)) & (df["ds"] <= pd.Timestamp(end))).to_numpy())
    blocks = [idx[b:b + refit] for b in range(0, len(idx), refit) if idx[b] >= MIN_FIT_ROWS]
    cols = ["Date", "ds", "y", "regime_label", *REGIME_REGRESSORS, *[target_date_col(h) for h in HORIZONS]]
    parts = Parallel(n_jobs=N_JOBS)(delayed(_block)(df[cols].iloc[:blk[-1] + 1], blk, branch, cfg) for blk in blocks)
    return pd.concat(parts).set_index("row")


def _block(df: pd.DataFrame, block: np.ndarray, branch: str, cfg: dict) -> pd.DataFrame:
    """Fit trên dữ liệu TRƯỚC khối, dự đoán cho các ngày trong khối."""
    m = _fit(df.iloc[:block[0]], branch, cfg)
    lr = _predict_lr(m, df.iloc[block], branch, "regime_label")
    return pd.DataFrame({"row": block, **{f"lr_h{h}": v for h, v in lr.items()}})


def _frames(df, lr_tab, mask_fn, split, branch) -> dict[int, pd.DataFrame]:
    out = {}
    for h in HORIZONS:
        sub = df.loc[lr_tab.index]
        keep = mask_fn(sub, h).to_numpy()
        sub = sub[keep]
        out[h] = prediction_frame(sub.reset_index(drop=True), lr_tab.loc[sub.index, f"lr_h{h}"].to_numpy(),
                                  MODEL_NAME, branch, h, split)
    return out


def _score(df: pd.DataFrame, lr_tab: pd.DataFrame, end) -> float:
    """Trung bình theo h của MAE(log-return) / MAE(naive) — < 1 là tốt hơn naive."""
    sub = df.loc[lr_tab.index]
    vals = []
    for h in HORIZONS:
        ok = (usable_mask(sub, h) & (pd.to_datetime(sub[target_date_col(h)]) <= pd.Timestamp(end))).to_numpy()
        y = sub[target_col(h)].to_numpy()[ok]
        vals.append(np.mean(np.abs(y - lr_tab[f"lr_h{h}"].to_numpy()[ok])) / np.mean(np.abs(y)))
    return float(np.mean(vals))


def _tune_shared(frames: dict, folds) -> tuple[dict, pd.DataFrame]:
    """Một cấu hình chung cho 2 nhánh: điểm = trung bình trên (nhánh × fold)."""
    rows = []
    for cps, win in itertools.product(CPS_GRID, WINDOW_GRID):
        cfg = {"cps": cps, "window_years": win}
        per = {b: float(np.mean([_score(df, rolling_origin(df, f["val_start"], f["val_end"], b, cfg, REFIT_CV),
                                        f["val_end"]) for f in folds[-TUNE_FOLDS:]]))
               for b, df in frames.items()}
        rows.append({**cfg, **{f"score_{b}": v for b, v in per.items()}, "score": float(np.mean(list(per.values())))})
    grid = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)
    best = grid.iloc[0]
    return {"cps": float(best["cps"]),
            "window_years": None if pd.isna(best["window_years"]) else int(best["window_years"])}, grid


def train_branch(branch: str, folds: list[dict], df: pd.DataFrame, cfg: dict, grid: pd.DataFrame) -> dict:
    t0 = time.time()

    def eval_mask(split):
        return lambda sub, h: usable_mask(sub, h) & (sub["split"] == split)

    val_tab  = rolling_origin(df, VAL_START, VAL_END, branch, cfg, REFIT_EVAL)
    test_tab = rolling_origin(df, TEST_START, df["ds"].max(), branch, cfg, REFIT_EVAL)
    val_f, test_f = _frames(df, val_tab, eval_mask("val"), "val", branch), _frames(df, test_tab, eval_mask("test"), "test", branch)

    oof = {h: [] for h in HORIZONS}
    for f in folds:
        tab = rolling_origin(df, f["val_start"], f["val_end"], branch, cfg, REFIT_CV)
        v_e = pd.Timestamp(f["val_end"])
        fr = _frames(df, tab, lambda sub, h: usable_mask(sub, h) & (pd.to_datetime(sub[target_date_col(h)]) <= v_e),
                     "cv", branch)
        for h in HORIZONS:
            if len(fr[h]) >= MIN_FOLD_VAL:
                oof[h].append(fr[h])

    # Model cuối cho web app: fit trên Train + Val
    final = _fit(df[df["ds"] <= pd.Timestamp(VAL_END)], branch, cfg)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / f"{branch}.json").write_text(model_to_json(final), encoding="utf-8")
    save_json(MODEL_DIR / f"{branch}_config.json", {**cfg, "regressors": regressors(branch)})

    preds, imps = [], []
    for h in HORIZONS:
        cv = pd.concat(oof[h])
        save_intervals(MODEL_DIR, branch, h, cv)
        preds += [cv, val_f[h], test_f[h]]
        t = test_f[h]
        tm = forecast_metrics(t["price_t"], t["y_true"], t["y_pred"], t["lr_true"], t["lr_pred"])
        logger.info("%-6s h=%-2d | Test MAE=%.2f MASE=%.4f DA=%.1f%%", branch, h, tm["MAE"], tm["MASE"], tm["DA"])
        if branch == "kmeans":
            # drift/ngày cộng thêm của từng giai đoạn so với Bull (đơn vị log-return), độ lớn làm "importance"
            beta = dict(zip(*regressor_coefficients(final)[["regressor", "coef"]].to_numpy().T))
            mag = np.abs(np.array(list(beta.values())))
            imps.append(pd.DataFrame({"model": MODEL_NAME, "branch": branch, "horizon": h,
                                      "feature": list(beta), "importance_gain": mag / mag.sum(),
                                      "drift_per_day": list(beta.values())}))
    logger.info("%-6s done in %.0fs", branch, time.time() - t0)
    return dict(preds=preds, importance=imps,
                meta=dict(config=cfg, tuning_grid=grid.to_dict("records"), regressors=regressors(branch)))


def run():
    setup_logging()
    folds = load_folds()
    frames = {b: build_frame(read_branch(b)) for b in BRANCHES}
    cfg, grid = _tune_shared(frames, folds)
    logger.info("Cấu hình chung cho 2 nhánh: %s (điểm TB %.4f)", cfg, grid["score"].iloc[0])
    preds, imps, meta = [], [], {}
    for branch in BRANCHES:
        r = train_branch(branch, folds, frames[branch], cfg, grid)
        preds += r["preds"]; imps += r["importance"]
        meta[branch] = r["meta"]
    write_results(OUT_DIR, MODEL_NAME, preds, {
        "prophet_version": prophet.__version__,
        "y": "log(Gold Price); dự đoán log-return h = ŷ(t+h) − ŷ(t), neo vào giá thực tế ngày t",
        "evaluation": f"rolling-origin: refit mỗi {REFIT_EVAL} phiên (Val/Test), {REFIT_CV} phiên (fold walk-forward)",
        "shared_params": True,
        "tuning": f"CHUNG cho 2 nhánh: changepoint_prior_scale∈{CPS_GRID} × cửa sổ fit∈{WINDOW_GRID} năm, "
                  f"{TUNE_FOLDS} fold walk-forward cuối, điểm = MAE/MAE_naive trung bình theo h",
        "kmeans_branch": "regressor số phiên tích lũy ở mỗi giai đoạn (Bull = gốc) → drift theo giai đoạn",
        "importance": "nhánh kmeans: |drift/ngày| của từng giai đoạn (chuẩn hóa tổng = 1)",
        "runs": meta,
    }, imps)
    logger.info("Results → %s", OUT_DIR)


# ── Dùng cho web app ───────────────────────────────────────────────────────
def predict_latest(history: pd.DataFrame, branch: str, horizon: int) -> dict:
    """
    history: dữ liệu dạng base_dataset. Nhánh kmeans: gán giai đoạn bằng K-Means TRƯỚC.
    Regressor tích lũy chỉ cần đúng chênh lệch giữa t và t+h nên tính trên cửa sổ history là đủ.
    """
    df = history.sort_values("Date").reset_index(drop=True)
    regime = None
    if branch == "kmeans":
        df = assign_regime(df)
        regime = df["market_phase"].iloc[-1]
    df = build_frame(df, regime_col="market_phase")
    m = model_from_json((MODEL_DIR / f"{branch}.json").read_text(encoding="utf-8"))
    last = df.iloc[[-1]]
    lr = float(_predict_lr(m, last, branch, "market_phase")[horizon][0])
    return latest_result(MODEL_DIR, branch, horizon, last["Date"].iloc[0], float(last["Gold Price"].iloc[0]),
                         lr, regime, branch == "kmeans")


if __name__ == "__main__":
    run()
