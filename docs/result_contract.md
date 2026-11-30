# Định dạng kết quả của model dự đoán

Mọi model ghi kết quả vào `results/forecasting/<model>/` theo cùng một định dạng, để báo cáo
(`source/model/report_forecast.py`) và web app đọc được mọi model như nhau.
Phần ghi file dùng chung nằm ở `source/model/common/runner.py` và `common/data.py::prediction_frame`.

## File bắt buộc

| File | Nội dung |
| --- | --- |
| `predictions.csv` | Một dòng cho mỗi (ngày, nhánh, h, tập). Cột: `Date, model, branch, horizon, split, regime_label, price_t, y_true, y_pred, lr_true, lr_pred` |
| `metrics.csv` | MAE, RMSE, MAPE, R², MASE, DA, n theo (model, branch, horizon, split), kèm dòng `naive` trên cùng các dòng |
| `metadata.json` | `model`, `created`, `tasks`, `clustering_algorithm`, `horizons`, `dataset_version`, `target`, `shared_params`, cách tune / fit, `runs` (tham số từng h) |
| `models/` | Model đã fit trên Train+Val + `<branch>_h<h>_intervals.json` (độ rộng khoảng conformal) cho web app |

Giá trị của các cột:

- `branch`: `base` (không phân lớp) hoặc `kmeans` (có phân lớp K-Means).
- `split`: `cv` (dự đoán out-of-fold walk-forward trên Train, dùng hiệu chỉnh khoảng dự đoán), `val`, `test`.
- `horizon`: 1, 7, 30 (phiên giao dịch).
- `lr_*`: log-return h phiên; `y_*`: giá (USD/oz) = `price_t · exp(lr)`.
- `regime_label`: giai đoạn K-Means của ngày đó — có ở **cả 2 nhánh** chỉ để báo cáo theo giai đoạn,
  nhánh `base` không dùng làm input.

## File tùy chọn

| File | Khi nào có |
| --- | --- |
| `feature_importance.csv` | XGBoost, LightGBM (gain), SARIMAX (\|z\| hệ số exog), Prophet (drift theo giai đoạn, chỉ nhánh kmeans). Cột: `model, branch, horizon, feature, importance_gain` (+ cột riêng của model) |
| `training_history.csv` | LSTM: loss theo epoch |

## Giao diện dự đoán cho web app

Mỗi `source/model/<model>_model/train.py` có:

```python
predict_latest(history: pd.DataFrame, branch: str, horizon: int) -> dict
```

- `history`: ≥ 260 phiên gần nhất dạng `base_dataset.csv`.
- Nhánh `kmeans`: gọi `step08_clustering.assign_regime` TRƯỚC để gán giai đoạn, rồi mới dự đoán.
- Trả về: `date, price_t, pred_price, pred_logret, intervals {"0.8": (lo, hi), "0.95": (lo, hi)}, regime, branch, horizon, uses_regime_features`
  (định dạng chung qua `common/runner.py::latest_result`).

## Mọi kết quả phải xác định được

Model · Nhánh (task) · Thuật toán phân cụm (`kmeans`) · Khoảng dự đoán h · Phiên bản dữ liệu (`processed_v3`).
