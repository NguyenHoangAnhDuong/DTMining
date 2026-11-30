"""
Feature RIÊNG của SARIMAX — tính trong bộ nhớ, không lưu ra file.

SARIMAX là model tuyến tính cho MỘT chuỗi theo thời gian, nên feature khác hẳn model cây:
  - endog : log-return ngày của vàng × 100 (đã dừng theo kiểm định ADF/KPSS ở step05 → d = 0).
            Dự đoán h phiên = tổng dự đoán log-return của t+1 … t+h  (= target_logret_h).
  - exog  : hằng số + log-return TRỄ 1 phiên của bạc, USD index, S&P 500, lợi suất Treasury
            (giá trị biết được tại thời điểm dự đoán). Cắt đuôi theo phân vị Train (0.5% / 99.5%)
            vì model tuyến tính rất nhạy với ngoại lai.
  - Nhánh kmeans: thêm dummy giai đoạn (Bull làm mức gốc để tránh đa cộng tuyến với hằng số).
    Ý nghĩa: mỗi giai đoạn có độ trôi (drift) log-return riêng. Đây là khác biệt DUY NHẤT với nhánh base.

Giá trị exog tương lai khi dự đoán nhiều bước (k ≥ 2): return = 0 (kỳ vọng ≈ 0),
giai đoạn giữ nguyên như hiện tại (giai đoạn K-Means bền, trung bình ~14 phiên/đợt).

Cả 2 nhánh bắt đầu chuỗi từ cùng một ngày (khi nhãn giai đoạn đã có) → cùng các dòng dữ liệu.
"""
import numpy as np
import pandas as pd

from source.model.common.data import GOLD_LR
from source.preprocessing_v3.step08_clustering import REGIMES

ENDOG_SCALE  = 100.0
EXOG_RETURNS = ["Silver_logret", "U.S dollar index_logret", "S&P 500_logret", "U.S Treasury_logret"]
BASE_REGIME  = "Bull"
REGIME_DUMMIES = [f"kmeans_{r}" for r in REGIMES if r != BASE_REGIME]
CLIP_Q = (0.005, 0.995)


def now_columns(branch: str) -> list[str]:
    """Tên các cột exog (giá trị tại ngày t, dùng để dự đoán ngày t+1)."""
    return ["const"] + EXOG_RETURNS + (REGIME_DUMMIES if branch == "kmeans" else [])


def clip_bounds(train: pd.DataFrame) -> dict:
    return {c: (float(train[c].quantile(CLIP_Q[0])), float(train[c].quantile(CLIP_Q[1]))) for c in EXOG_RETURNS}


def now_matrix(df: pd.DataFrame, branch: str, bounds: dict) -> pd.DataFrame:
    """U[t]: thông tin biết được cuối ngày t (chưa trễ). exog của ngày t+1 chính là U[t]."""
    u = pd.DataFrame({"const": 1.0}, index=df.index)
    for c in EXOG_RETURNS:
        lo, hi = bounds[c]
        u[c] = df[c].clip(lo, hi).fillna(0.0)
    if branch == "kmeans":
        for c in REGIME_DUMMIES:
            u[c] = df[c].astype(float)
    return u


def future_matrix(u: pd.DataFrame) -> pd.DataFrame:
    """Ū[t]: exog giả định cho t+2 … t+h — return = 0, hằng số và giai đoạn giữ nguyên."""
    fut = u.copy()
    fut[EXOG_RETURNS] = 0.0
    return fut


def build_series(df: pd.DataFrame, branch: str, bounds: dict):
    """
    Trả về (endog, exog, U, Ū) trên cùng index (đã bỏ các dòng đầu thiếu lịch sử).
    endog[t] = log-return vàng ngày t × 100 ; exog[t] = U[t-1].
    """
    df = df.sort_values("Date").reset_index(drop=True)
    u = now_matrix(df, branch, bounds)
    exog = u.shift(1)
    endog = df[GOLD_LR] * ENDOG_SCALE
    ok = endog.notna() & exog.notna().all(axis=1) & u.notna().all(axis=1)
    # Bắt đầu chuỗi khi nhãn giai đoạn đã có (giống nhau cho 2 nhánh, nhánh base vẫn đọc nhãn từ file kmeans)
    if "regime_label" in df.columns:
        ok &= df["regime_label"].notna() & df["regime_label"].shift(1).notna()
    start = int(np.argmax(ok.to_numpy()))
    sl = slice(start, None)
    return (df.iloc[sl].reset_index(drop=True), endog.iloc[sl].reset_index(drop=True),
            exog.iloc[sl].reset_index(drop=True), u.iloc[sl].reset_index(drop=True))
