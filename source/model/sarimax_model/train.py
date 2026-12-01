"""
SARIMAX — Dự đoán giá vàng cho 2 nhánh (base / kmeans) × 3 khoảng dự đoán (h = 1, 7, 30).

Chạy từ thư mục gốc dự án (DTMining/), sau Stage 1 + Stage 2:
    python -m source.model.sarimax_model.train

Khác model cây: SARIMAX là MỘT model sinh chuỗi cho mỗi nhánh, dùng cho mọi h.
Quy trình cho mỗi nhánh (giống hệt nhau giữa 2 nhánh):
  1. Chuỗi log-return ngày × 100 + exog (features.py)
  2. Chọn bậc (p, q)(P, Q)_5 theo AIC trên Train (d = 0 vì chuỗi đã dừng; s = 5 = một tuần giao dịch)
  3. Model Val : ước lượng tham số trên Train → lọc Kalman tiến qua Val với tham số CỐ ĐỊNH:
                 tại mỗi ngày t chỉ dùng dữ liệu đến t, dự đoán log-return tích lũy t+1 … t+h
  4. Model Test: ước lượng lại trên Train+Val → lọc tiến qua Test như trên
  5. Dự đoán out-of-fold (mỗi fold walk-forward ước lượng riêng) → hiệu chỉnh khoảng dự đoán

Dự đoán h bước từ trạng thái lọc a(t+1|t):  Σ_k [ x(t+k)·β + Z·T^(k-1)·a(t+1|t) ]  — tính vector hóa
cho mọi ngày, kết quả trùng `get_forecast()` của statsmodels (đã kiểm tra trong `_check_forecast`).

Output: results/forecasting/sarimax/ (metrics, predictions, feature_importance (|z| hệ số exog), metadata, models/)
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
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from source.model.common.data import (
    prediction_frame, read_branch, target_col, target_date_col, usable_mask,
)
from source.model.common.metrics import forecast_metrics
from source.model.common.runner import (
    MIN_FOLD_TRAIN, MIN_FOLD_VAL, latest_result, load_folds, save_intervals, save_json, setup_logging,
    write_results,
)
from source.model.sarimax_model.features import (
    ENDOG_SCALE, REGIME_DUMMIES, build_series, clip_bounds, future_matrix, now_columns,
)
from source.preprocessing_v3.config import BRANCHES, FORECAST_RESULTS, HORIZONS, TRAIN_END, VAL_END
from source.preprocessing_v3.step08_clustering import assign_regime

warnings.filterwarnings("ignore", module="statsmodels")
logger = logging.getLogger(__name__)

MODEL_NAME = "sarimax"
OUT_DIR    = FORECAST_RESULTS / MODEL_NAME
MODEL_DIR  = OUT_DIR / "models"
SEASON     = 5
P_GRID     = [0, 1, 2]
Q_GRID     = [0, 1, 2]
SEASONAL_GRID = [(0, 0), (1, 0), (0, 1)]


def _seasonal_order(seasonal) -> tuple:
    """(P, D, Q, s); không có thành phần mùa vụ → (0, 0, 0, 0)."""
    return (seasonal[0], 0, seasonal[1], SEASON if any(seasonal) else 0)


def _model(endog, exog, order, seasonal) -> SARIMAX:
    return SARIMAX(endog.to_numpy(), exog=exog.to_numpy(), order=order,
                   seasonal_order=_seasonal_order(seasonal), trend="n")


def _fit(endog, exog, order, seasonal):
    return _model(endog, exog, order, seasonal).fit(disp=False, maxiter=200)


def _series(branch: str):
    raw = read_branch(branch)
    bounds = clip_bounds(raw[raw["split"] == "train"])
    frame, endog, exog, u = build_series(raw, branch, bounds)
    exog.columns = u.columns
    return dict(frame=frame, endog=endog, exog=exog, u=u, bounds=bounds)


def _select_order_shared(series: dict) -> tuple[tuple, tuple, pd.DataFrame]:
    """Một bậc chung cho 2 nhánh: chọn theo TỔNG AIC trên Train của cả 2 nhánh (cùng các dòng dữ liệu)."""
    rows = []
    for p, q, s in itertools.product(P_GRID, Q_GRID, SEASONAL_GRID):
        row = {"p": p, "q": q, "P": s[0], "Q": s[1]}
        try:
            for b, sr in series.items():
                tr = sr["frame"]["Date"] <= pd.Timestamp(TRAIN_END)
                row[f"aic_{b}"] = _fit(sr["endog"][tr], sr["exog"][tr], (p, 0, q), s).aic
        except Exception as exc:  # bậc không hội tụ → bỏ qua
            logger.debug("order (%d,0,%d)%s failed: %s", p, q, s, exc)
            continue
        row["aic_sum"] = sum(v for k, v in row.items() if k.startswith("aic_"))
        rows.append(row)
    grid = pd.DataFrame(rows).sort_values("aic_sum").reset_index(drop=True)
    b = grid.iloc[0]
    return (int(b.p), 0, int(b.q)), (int(b.P), int(b.Q)), grid


def cumulative_forecast(model: SARIMAX, params: np.ndarray, u: pd.DataFrame, horizon: int) -> np.ndarray:
    """
    Với tham số cố định, lọc Kalman trên toàn chuỗi; tại mỗi dòng t trả về dự đoán
    Σ_{k=1..h} y(t+k) (đơn vị endog), chỉ dùng thông tin đến ngày t.
    """
    res = model.filter(params)
    fr = res.filter_results
    Z, T = fr.design[:, :, 0], fr.transition[:, :, 0]
    a_next = fr.predicted_state[:, 1:]                          # a(t+1|t) cho t = 0 … n-1
    M, P = np.zeros_like(Z), np.eye(T.shape[0])
    for _ in range(horizon):                                   # M = Z · Σ_{k=0}^{h-1} T^k
        M += Z @ P
        P = T @ P
    beta = np.asarray(params[:model.k_exog])
    reg = u.to_numpy() @ beta + (horizon - 1) * (future_matrix(u).to_numpy() @ beta)
    return (M @ a_next).ravel() + reg


def _forecast_rows(endog, exog, u, frame, order, seasonal, params, mask, horizon, split, branch):
    model = _model(endog, exog, order, seasonal)
    cum = cumulative_forecast(model, params, u, horizon) / ENDOG_SCALE
    sel = mask.to_numpy()
    return prediction_frame(frame[sel].reset_index(drop=True), cum[sel], MODEL_NAME, branch, horizon, split)


def _check_forecast(endog, exog, u, order, seasonal, params, horizon: int = 7):
    """Kiểm tra công thức vector hóa khớp get_forecast() của statsmodels tại một gốc dự đoán."""
    t = len(endog) // 2
    model = _model(endog.iloc[:t + 1], exog.iloc[:t + 1], order, seasonal)
    fut = pd.concat([u.iloc[[t]]] + [future_matrix(u.iloc[[t]])] * (horizon - 1))
    ref = model.filter(params).get_forecast(horizon, exog=fut.to_numpy()).predicted_mean.sum()
    mine = cumulative_forecast(model, params, u.iloc[:t + 1], horizon)[-1]
    if not np.isclose(ref, mine, atol=1e-6):
        raise AssertionError(f"Dự đoán tích lũy lệch statsmodels: {mine} vs {ref}")


def train_branch(branch: str, folds: list[dict], sr: dict, order, seasonal, grid) -> dict:
    t0 = time.time()
    frame, endog, exog, u, bounds = sr["frame"], sr["endog"], sr["exog"], sr["u"], sr["bounds"]
    d = frame["Date"]
    in_train, in_trva = d <= pd.Timestamp(TRAIN_END), d <= pd.Timestamp(VAL_END)

    res_tr   = _fit(endog[in_train], exog[in_train], order, seasonal)
    res_trva = _fit(endog[in_trva], exog[in_trva], order, seasonal)
    _check_forecast(endog, exog, u, order, seasonal, res_trva.params)

    # Ước lượng tham số cho từng fold walk-forward (dùng chung cho mọi h)
    fold_params = []
    for fold in folds:
        f_end = pd.Timestamp(fold["train_end"])
        if (d <= f_end).sum() < MIN_FOLD_TRAIN:
            continue
        r = _fit(endog[d <= f_end], exog[d <= f_end], order, seasonal)
        fold_params.append((fold, r.params))

    preds, imps = [], []
    for h in HORIZONS:
        ok = usable_mask(frame, h)
        tdate = pd.to_datetime(frame[target_date_col(h)])
        oof = []
        for fold, params in fold_params:
            v_s, v_e = pd.Timestamp(fold["val_start"]), pd.Timestamp(fold["val_end"])
            m = ok & (d >= v_s) & (d <= v_e) & (tdate <= v_e)
            if m.sum() < MIN_FOLD_VAL:
                continue
            oof.append(_forecast_rows(endog, exog, u, frame, order, seasonal, params, m, h, "cv", branch))
        oof = pd.concat(oof)
        val  = _forecast_rows(endog, exog, u, frame, order, seasonal, res_tr.params,
                              ok & (frame["split"] == "val"), h, "val", branch)
        test = _forecast_rows(endog, exog, u, frame, order, seasonal, res_trva.params,
                              ok & (frame["split"] == "test"), h, "test", branch)
        save_intervals(MODEL_DIR, branch, h, oof)
        preds += [oof, val, test]

        names = list(u.columns)
        z = np.abs(np.asarray(res_trva.tvalues[:len(names)]))
        imp = pd.DataFrame({"model": MODEL_NAME, "branch": branch, "horizon": h, "feature": names,
                            "importance_gain": z / z.sum(),
                            "coef": np.asarray(res_trva.params[:len(names)]),
                            "p_value": np.asarray(res_trva.pvalues[:len(names)])})
        imps.append(imp[imp["feature"] != "const"])
        tm = forecast_metrics(test["price_t"], test["y_true"], test["y_pred"], test["lr_true"], test["lr_pred"])
        logger.info("%-6s h=%-2d | SARIMAX%s%s | Test MAE=%.2f MASE=%.4f DA=%.1f%%",
                    branch, h, order, _seasonal_order(seasonal), tm["MAE"], tm["MASE"], tm["DA"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_json(MODEL_DIR / f"{branch}.json", {
        "order": order, "seasonal": seasonal, "season": SEASON, "exog": list(u.columns),
        "params": dict(zip(res_trva.model.param_names, map(float, res_trva.params))),
        "clip_bounds": bounds,
    })
    meta = dict(order=order, seasonal_order=_seasonal_order(seasonal), aic_train=float(res_tr.aic),
                exog=list(u.columns), n_fold_fits=len(fold_params),
                order_grid_top5=grid.head(5).to_dict("records"),
                params_train_val=dict(zip(res_trva.model.param_names, map(float, res_trva.params))),
                rows=int(len(frame)))
    logger.info("%-6s done in %.0fs", branch, time.time() - t0)
    return dict(preds=preds, importance=imps, meta=meta)


def run():
    setup_logging()
    folds = load_folds()
    series = {b: _series(b) for b in BRANCHES}
    order, seasonal, grid = _select_order_shared(series)
    logger.info("Bậc chung cho 2 nhánh (tổng AIC): SARIMAX%s%s", order, _seasonal_order(seasonal))
    preds, imps, meta = [], [], {}
    for branch in BRANCHES:
        r = train_branch(branch, folds, series[branch], order, seasonal, grid)
        preds += r["preds"]; imps += r["importance"]
        meta[branch] = r["meta"]
    write_results(OUT_DIR, MODEL_NAME, preds, {
        "statsmodels_version": statsmodels.__version__,
        "endog": "Gold Price_logret × 100 (d = 0)",
        "shared_params": True,
        "order_selection": f"CHUNG cho 2 nhánh: tổng AIC trên Train của 2 nhánh, p∈{P_GRID}, q∈{Q_GRID}, "
                           f"(P,Q)∈{SEASONAL_GRID}, s={SEASON}",
        "final_fit": "Val: tham số ước lượng trên Train; Test: ước lượng lại trên Train+Val; "
                     "lọc Kalman tiến qua từng ngày với tham số cố định",
        "importance": "|z| của hệ số exog (chuẩn hóa tổng = 1); có cột coef, p_value",
        "runs": meta,
    }, imps)
    logger.info("Results → %s", OUT_DIR)


# ── Dùng cho web app ───────────────────────────────────────────────────────
def predict_latest(history: pd.DataFrame, branch: str, horizon: int) -> dict:
    """history: dữ liệu dạng base_dataset. Nhánh kmeans: gán giai đoạn bằng K-Means TRƯỚC."""
    cfg = json.loads((MODEL_DIR / f"{branch}.json").read_text(encoding="utf-8"))
    df = assign_regime(history.sort_values("Date").reset_index(drop=True))   # để bắt đầu chuỗi giống lúc train
    df["regime_label"] = df["market_phase"]
    frame, endog, exog, u = build_series(df, branch, cfg["clip_bounds"])
    exog.columns = u.columns
    model = _model(endog, exog, tuple(cfg["order"]), tuple(cfg["seasonal"]))
    params = np.array([cfg["params"][n] for n in model.param_names])
    lr = float(cumulative_forecast(model, params, u, horizon)[-1]) / ENDOG_SCALE
    regime = frame["market_phase"].iloc[-1] if branch == "kmeans" else None
    last = frame.iloc[-1]
    return latest_result(MODEL_DIR, branch, horizon, last["Date"], float(last["Gold Price"]), lr, regime,
                         all(c in cfg["exog"] for c in REGIME_DUMMIES))


if __name__ == "__main__":
    run()
