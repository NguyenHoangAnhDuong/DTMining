"""
Feature RIÊNG của Prophet — tính trong bộ nhớ, không lưu ra file.

Prophet phân rã chuỗi thành  y(t) = xu hướng từng đoạn (changepoints) + mùa vụ năm/tuần + regressor.
  - y   = log(giá vàng): Prophet được thiết kế cho chuỗi mức (level), không phải return.
  - Dự đoán log-return h phiên = ŷ(t+h) − ŷ(t), rồi neo vào giá thực tế hôm nay:
        giá dự đoán = P_t · exp(ŷ(t+h) − ŷ(t))
    → cùng target với mọi model, và không bị lệch mức khi xu hướng Prophet trượt khỏi giá thực.

Nhánh kmeans — regressor `regime_days_<R>` = số phiên TÍCH LŨY đã ở giai đoạn R tính đến t.
  Hệ số của nó là độ dốc (drift/ngày) cộng thêm khi thị trường ở giai đoạn R → xu hướng thay đổi
  theo giai đoạn K-Means thay vì chỉ ở các changepoint cố định.
  Không dùng dummy 0/1: dummy chỉ dịch mức, giữ nguyên giai đoạn thì bị triệt tiêu trong ŷ(t+h) − ŷ(t).
  Bull là mức gốc (tổng các regressor tích lũy = chỉ số thời gian, trùng với xu hướng).
  Tương lai t+k: giai đoạn giữ nguyên → regime_days_R(t+k) = regime_days_R(t) + k·[giai đoạn t = R].
"""
import numpy as np
import pandas as pd

from source.model.common.data import GOLD_PX
from source.preprocessing_v3.step08_clustering import REGIMES

BASE_REGIME = "Bull"
REGIME_REGRESSORS = [f"regime_days_{r}" for r in REGIMES if r != BASE_REGIME]


def regressors(branch: str) -> list[str]:
    return REGIME_REGRESSORS if branch == "kmeans" else []


def build_frame(df: pd.DataFrame, regime_col: str = "regime_label") -> pd.DataFrame:
    """Thêm ds, y = log(giá) và regressor giai đoạn tích lũy (tính cho cả 2 nhánh, nhánh base không dùng)."""
    df = df.sort_values("Date").reset_index(drop=True).copy()
    df["ds"] = pd.to_datetime(df["Date"])
    df["y"] = np.log(df[GOLD_PX])
    phase = df[regime_col] if regime_col in df else pd.Series(np.nan, index=df.index)
    for c in REGIME_REGRESSORS:
        r = c.removeprefix("regime_days_")
        df[c] = (phase == r).astype(float).cumsum()
    return df


def future_regressors(df: pd.DataFrame, regime_col: str, k: int) -> pd.DataFrame:
    """Giá trị regressor tại t+k khi giữ nguyên giai đoạn hiện tại."""
    out = pd.DataFrame(index=df.index)
    for c in REGIME_REGRESSORS:
        r = c.removeprefix("regime_days_")
        out[c] = df[c] + k * (df[regime_col] == r).astype(float)
    return out
