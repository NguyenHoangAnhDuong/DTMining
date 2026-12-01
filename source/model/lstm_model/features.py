"""
Feature RIÊNG của LSTM — tính trong bộ nhớ, không lưu ra file.

LSTM học từ CHUỖI (cửa sổ L phiên gần nhất), nên khác model cây ở 3 điểm:
  - Không cần tự tạo trễ / rolling dài: mạng tự học quan hệ thời gian trong cửa sổ.
    Mỗi bước thời gian chỉ gồm biến động trong ngày (*_logret, *_diff của mọi tài sản / vĩ mô),
    vài trạng thái chậm của vàng (độ biến động 20 phiên, khoảng cách MA50 / MA200) và tổng số sự kiện.
  - PHẢI chuẩn hóa: z-score với mean/std tính trên phần dữ liệu dùng để fit (không rò rỉ),
    cắt ±5 để ngoại lai không làm bão hòa cổng LSTM.
  - Target log-return h phiên (×100) cũng chuẩn hóa theo std của tập fit → hàm loss cùng thang đo mọi h.
  - Nhánh kmeans: thêm one-hot giai đoạn ở MỌI bước thời gian của cửa sổ (mạng thấy cả lịch sử chuyển giai đoạn).
    Đây là khác biệt DUY NHẤT với nhánh base.

Dòng hợp lệ xác định theo feature GỐC → 2 nhánh có cùng các dòng mẫu.
"""
import numpy as np
import pandas as pd

from source.model.common.data import GOLD_LR, GOLD_PX
from source.preprocessing_v3.config import EVENTS
from source.preprocessing_v3.step08_clustering import REGIMES

REGIME_ONEHOT = [f"kmeans_{r}" for r in REGIMES]
CLIP = 5.0


def _event_cols(df: pd.DataFrame) -> list[str]:
    names = {e.strip() for e in EVENTS}
    return [c for c in df.columns if c.strip() in names]


def build_step_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Feature của MỘT bước thời gian (chưa chuẩn hóa). df phải liên tục theo thời gian."""
    df = df.sort_values("Date").reset_index(drop=True)
    lr, px = df[GOLD_LR], df[GOLD_PX]
    f = {c: df[c] for c in df.columns if c.endswith("_logret") or c.endswith("_diff")}
    f["gold_lr_std20"]  = lr.rolling(20).std()
    f["gold_ma50_gap"]  = px / px.rolling(50).mean() - 1
    f["gold_ma200_gap"] = px / px.rolling(200).mean() - 1
    f["events_total"]   = df[_event_cols(df)].sum(axis=1)
    feats = pd.DataFrame(f, index=df.index).add_prefix("s_")
    return pd.concat([df, feats], axis=1), list(feats.columns)


def step_columns(base_feats: list[str], branch: str) -> list[str]:
    return base_feats + (REGIME_ONEHOT if branch == "kmeans" else [])


def valid_end_rows(df: pd.DataFrame, base_feats: list[str], window: int) -> np.ndarray:
    """Dòng t dùng làm mẫu được nếu cả cửa sổ [t-window+1, t] có đủ feature gốc."""
    ok = df[base_feats].notna().all(axis=1).astype(int)
    return (ok.rolling(window).sum() == window).to_numpy()


class Scaler:
    """z-score + cắt ±CLIP; fit trên các dòng của tập fit."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, X: np.ndarray) -> "Scaler":
        self.mean = np.nanmean(X, axis=0)
        self.std = np.nanstd(X, axis=0)
        self.std[self.std < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(np.clip((X - self.mean) / self.std, -CLIP, CLIP))


def windows(X: np.ndarray, end_rows: np.ndarray, window: int) -> np.ndarray:
    """(n_mẫu, window, n_feat) — mẫu tại dòng t gồm X[t-window+1 … t]."""
    view = np.lib.stride_tricks.sliding_window_view(X, window, axis=0)   # (n-window+1, n_feat, window)
    return np.ascontiguousarray(view[end_rows - window + 1].transpose(0, 2, 1), dtype=np.float32)
