"""
Feature của LightGBM — dùng lại đúng bộ feature dạng bảng của XGBoost.

Lý do: LightGBM cũng là model cây gradient boosting nên có cùng đặc thù
(chỉ dùng đại lượng dừng, không ngoại suy được giá tuyệt đối, không cần chuẩn hóa).
Dùng chung feature giúp so sánh XGBoost ↔ LightGBM chỉ khác ở thuật toán và tham số.
Nhánh kmeans: thêm REGIME_FEATURES (nhãn giai đoạn) — khác biệt duy nhất với nhánh base.
"""
from source.model.xgboost_model.features import build_features, feature_columns, make_dataset

__all__ = ["build_features", "feature_columns", "make_dataset"]
