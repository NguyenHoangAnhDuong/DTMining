# Kết quả dự đoán — Có phân lớp K-Means vs Không phân lớp

> Sinh tự động bởi `python -m source.model.report_forecast`. Không sửa tay.

## 1. Thiết kế thí nghiệm

- **Câu hỏi:** phân lớp giai đoạn thị trường bằng K-Means trước khi dự đoán có giúp dự đoán giá vàng tốt hơn không?
- **Nhánh không phân lớp (base):** dữ liệu `*_base.csv` → feature riêng của từng model.
- **Nhánh có phân lớp (kmeans):** dữ liệu `*_kmeans.csv` → cùng feature đó + thông tin giai đoạn do `kmeans.joblib` gán; mỗi model đưa giai đoạn vào theo cách phù hợp với nó (xem mục 3).
- Trong cùng một model, hai nhánh dùng **cùng các dòng dữ liệu, cùng feature gốc, cùng target và CÙNG MỘT bộ tham số** → khác biệt chỉ đến từ thông tin phân lớp.
- Target: log-return h phiên tới; giá dự đoán = giá hôm nay × exp(ŷ). Đánh giá trên giá (USD/oz).
- **Tham số dùng chung cho 2 nhánh:** mỗi model tune MỘT lần cho mỗi h trên các fold walk-forward của Train (có purge theo ngày target), mục tiêu = sai số trung bình của CẢ 2 nhánh (SARIMAX: tổng AIC), nên tham số không nghiêng về nhánh nào; số cây / số epoch cũng dùng chung. Model cây và LSTM lấy trung bình nhiều seed. Validation = model fit trên Train, Test = model fit lại trên Train+Val, đánh giá trên 2020–2022.
- **Naive baseline:** giá t+h = giá t. **MASE < 1** nghĩa là tốt hơn naive.
- **Diebold-Mariano (DM):** kiểm định sai số tuyệt đối của 2 nhánh có khác nhau thật không (DM < 0: K-Means sai số nhỏ hơn; có ý nghĩa nếu p < 0.05).

## 2. Tóm tắt kết luận (Test 2020–2022)

1. **Dự đoán điểm (giá):** K-Means tốt hơn có ý nghĩa ở 0/15 khoảng dự đoán, kém hơn ở 1, không khác biệt ở 14; MAE thay đổi trung bình +1.58%. 9/30 cấu hình tốt hơn naive.
2. **Khoảng dự đoán (độ tin cậy):** K-Means tốt hơn có ý nghĩa ở 0/30 cấu hình (h × mức tin cậy), kém hơn ở 1; Winkler score thay đổi trung bình -1.91% (âm = tốt hơn).
3. **Độ tin cậy theo giai đoạn (mục 6):** số cấu hình (model × h × giai đoạn) có khoảng dự đoán lệch có ý nghĩa thống kê: không phân lớp 17, có phân lớp 0 (trên 120).

### Theo từng model

| model | MASE_TB_base | MASE_TB_kmeans | ΔMAE_TB_% | DM: kmeans tốt hơn | DM: kmeans kém hơn | ΔWinkler_TB_% | dùng giai đoạn |
|---|---|---|---|---|---|---|---|
| lightgbm | 1.011 | 1.011 | -0.021 | 0/3 | 0/3 | -2.841 | 0.3% |
| lstm | 1.001 | 1.010 | 0.943 | 0/3 | 0/3 | -2.483 | không đo được |
| prophet | 1.047 | 1.127 | 7.444 | 0/3 | 1/3 | -0.584 | drift theo giai đoạn |
| sarimax | 1.015 | 1.011 | -0.456 | 0/3 | 0/3 | -0.899 | 27.1% |
| xgboost | 1.010 | 1.010 | -0.006 | 0/3 | 0/3 | -2.734 | 0.0% |

Cột *dùng giai đoạn*: tỷ trọng importance của feature giai đoạn trong nhánh kmeans (XGBoost/LightGBM: gain, SARIMAX: |z|). Nếu ≈ 0% thì model không dùng thông tin phân lớp (2 nhánh gần như trùng nhau).

### Nhận xét

- Cấu hình tốt nhất theo MASE trung bình 3 khoảng: **lstm · base** (MASE 1.0009); 0/10 cấu hình có MASE trung bình < 1. Không model nào vượt naive rõ rệt, phù hợp với giả thuyết giá vàng ngắn hạn gần như bước ngẫu nhiên.
- Kém nhất: **prophet · kmeans** (MASE 1.1268).
- prophet h=1: k-means kém hơn có ý nghĩa (ΔMAE +2.24%, p = 0.0002).
- Vì sao dự đoán điểm không cải thiện: nhãn K-Means là hàm của xu hướng 60 phiên và biến động 20 phiên — những đại lượng model đã có sẵn trong feature (vd. `gold_lr_mean60`, `gold_lr_std20`), nên nhãn không mang thêm thông tin về HƯỚNG giá. Thông tin nó nén lại là về MỨC RỦI RO.
- Khoảng dự đoán theo giai đoạn giảm Winkler trung bình ở 5/5 model (lightgbm, lstm, prophet, sarimax, xgboost); Winkler gộp mọi ngày nên chênh lệch nhỏ (ngày Volatile chỉ chiếm ít).
- **Hiệu chỉnh theo giai đoạn (mục 6) — nơi K-Means thực sự có ích:** khoảng 80%: lệch coverage TB theo giai đoạn 7.9 → 6.1 điểm %, số cấu hình lệch có ý nghĩa 10 → 0/60, coverage ở Volatile 66.7% → 79.3% (Wilcoxon p = 0.037); khoảng 95%: lệch coverage TB theo giai đoạn 6.1 → 2.9 điểm %, số cấu hình lệch có ý nghĩa 7 → 0/60, coverage ở Volatile 81.4% → 97.7% (Wilcoxon p = 8.1e-05).
- Prophet nhánh kmeans học drift theo giai đoạn rất lớn (Bear -53%/năm, Volatile -53%/năm) và giữ nguyên khi dự đoán xa, nên sai số tăng mạnh theo h — lý do nhánh kmeans của Prophet kém nhất.
- **Kết luận chung:** trên Test 2020–2022, phân lớp K-Means trước khi dự đoán **không cải thiện có ý nghĩa dự đoán giá** (hướng đi của giá). Ngược lại, K-Means **giúp khoảng dự đoán đáng tin cậy trong từng giai đoạn**: không phân lớp thì khoảng bị lệch có ý nghĩa thống kê ở 17 cấu hình (chủ yếu giai đoạn biến động mạnh — đúng lúc rủi ro cao nhất), có phân lớp còn 0.

## 3. Các model và so sánh giữa các model

| model | loại | đầu vào | nhánh kmeans |
|---|---|---|---|
| lightgbm | Cây gradient boosting (bảng, mọc theo lá) | dùng chung feature với XGBoost | thêm cột nhãn giai đoạn (one-hot + regime_id) |
| lstm | Mạng nơ-ron hồi quy | cửa sổ chuỗi feature từng bước đã chuẩn hóa; trung bình 3 seed | one-hot giai đoạn ở mọi bước thời gian của cửa sổ |
| prophet | Phân rã xu hướng + mùa vụ | log-giá, xu hướng từng đoạn, mùa vụ năm/tuần; refit cuốn chiếu mỗi tháng | số phiên tích lũy ở mỗi giai đoạn → độ dốc xu hướng theo giai đoạn |
| sarimax | Thống kê, không gian trạng thái | ARMA trên log-return ngày + exog trễ 1 phiên, mùa vụ tuần (s=5) | dummy giai đoạn làm exog → drift riêng mỗi giai đoạn |
| xgboost | Cây gradient boosting (bảng) | lag/rolling của return, MA gap, sự kiện, lịch | thêm cột nhãn giai đoạn (one-hot + regime_id) |

### So sánh giữa các model (MASE trên Test, < 1 là tốt hơn naive)

| cấu hình | MASE h=1 | MASE h=7 | MASE h=30 | MASE TB |
|---|---|---|---|---|
| naive | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| lstm · base | 1.0097 | 0.9931 | 0.9999 | 1.0009 |
| xgboost · kmeans | 1.0033 | 0.9958 | 1.0314 | 1.0101 |
| xgboost · base | 1.0032 | 0.9961 | 1.0313 | 1.0102 |
| lstm · kmeans | 1.0108 | 0.9991 | 1.0211 | 1.0103 |
| lightgbm · kmeans | 1.0045 | 0.9947 | 1.0326 | 1.0106 |
| sarimax · kmeans | 1.0190 | 0.9984 | 1.0144 | 1.0106 |
| lightgbm · base | 1.0040 | 0.9952 | 1.0333 | 1.0108 |
| sarimax · base | 1.0206 | 0.9938 | 1.0317 | 1.0154 |
| prophet · base | 1.0110 | 1.0280 | 1.1011 | 1.0467 |
| prophet · kmeans | 1.0336 | 1.0767 | 1.2701 | 1.1268 |

![So sánh giữa các model](figures/all_models_mase.png)

## 4. Dự đoán điểm — có phân lớp vs không phân lớp

| model | horizon | MAE_base | MAE_kmeans | ΔMAE_% | MASE_base | MASE_kmeans | DA_base | DA_kmeans | DM_stat | p_value | kết_luận |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 1 | 12.7739 | 12.7804 | 0.0506 | 1.0040 | 1.0045 | 46.3320 | 46.3320 | 1.4760 | 0.1403 | Không khác biệt có ý nghĩa |
| lightgbm | 7 | 35.5067 | 35.4890 | -0.0500 | 0.9952 | 0.9947 | 55.2529 | 55.1232 | -0.6591 | 0.5100 | Không khác biệt có ý nghĩa |
| lightgbm | 30 | 70.6598 | 70.6158 | -0.0623 | 1.0333 | 1.0326 | 48.9305 | 48.9305 | -1.7285 | 0.0843 | Không khác biệt có ý nghĩa |
| lstm | 1 | 12.8472 | 12.8610 | 0.1079 | 1.0097 | 1.0108 | 45.9459 | 45.1737 | 0.6822 | 0.4953 | Không khác biệt có ý nghĩa |
| lstm | 7 | 35.4320 | 35.6460 | 0.6039 | 0.9931 | 0.9991 | 55.5123 | 56.6796 | 0.6274 | 0.5306 | Không khác biệt có ý nghĩa |
| lstm | 30 | 68.3808 | 69.8280 | 2.1163 | 0.9999 | 1.0211 | 50.6684 | 50.5348 | 0.9799 | 0.3274 | Không khác biệt có ý nghĩa |
| prophet | 1 | 12.8630 | 13.1511 | 2.2393 | 1.0110 | 1.0336 | 44.7876 | 41.5701 | 3.6848 | 0.0002 | K-Means KÉM HƠN |
| prophet | 7 | 36.6747 | 38.4139 | 4.7424 | 1.0280 | 1.0767 | 48.1193 | 51.7510 | 1.3824 | 0.1673 | Không khác biệt có ý nghĩa |
| prophet | 30 | 75.2976 | 86.8571 | 15.3517 | 1.1011 | 1.2701 | 41.0428 | 49.3316 | 1.0791 | 0.2809 | Không khác biệt có ý nghĩa |
| sarimax | 1 | 12.9862 | 12.9654 | -0.1607 | 1.0206 | 1.0190 | 43.7580 | 44.2728 | -0.5547 | 0.5792 | Không khác biệt có ý nghĩa |
| sarimax | 7 | 35.4549 | 35.6205 | 0.4670 | 0.9938 | 0.9984 | 55.3826 | 53.0480 | 0.6526 | 0.5142 | Không khác biệt có ý nghĩa |
| sarimax | 30 | 70.5531 | 69.3723 | -1.6736 | 1.0317 | 1.0144 | 48.9305 | 52.1390 | -0.4556 | 0.6488 | Không khác biệt có ý nghĩa |
| xgboost | 1 | 12.7638 | 12.7652 | 0.0105 | 1.0032 | 1.0033 | 46.3320 | 46.0746 | 0.3260 | 0.7445 | Không khác biệt có ý nghĩa |
| xgboost | 7 | 35.5376 | 35.5262 | -0.0320 | 0.9961 | 0.9958 | 55.2529 | 55.2529 | -1.5389 | 0.1243 | Không khác biệt có ý nghĩa |
| xgboost | 30 | 70.5285 | 70.5313 | 0.0039 | 1.0313 | 1.0314 | 48.9305 | 48.9305 | 0.5374 | 0.5911 | Không khác biệt có ý nghĩa |

![MASE lightgbm](figures/lightgbm_mase_by_horizon.png)

![Lợi thế tích lũy lightgbm](figures/lightgbm_cumulative_advantage.png)

![MASE lstm](figures/lstm_mase_by_horizon.png)

![Lợi thế tích lũy lstm](figures/lstm_cumulative_advantage.png)

![MASE prophet](figures/prophet_mase_by_horizon.png)

![Lợi thế tích lũy prophet](figures/prophet_cumulative_advantage.png)

![MASE sarimax](figures/sarimax_mase_by_horizon.png)

![Lợi thế tích lũy sarimax](figures/sarimax_cumulative_advantage.png)

![MASE xgboost](figures/xgboost_mase_by_horizon.png)

![Lợi thế tích lũy xgboost](figures/xgboost_cumulative_advantage.png)

## 5. Khoảng dự đoán — có phân lớp vs không phân lớp

Hiệu chỉnh trên sai số out-of-fold walk-forward 2004–2017 (đủ mọi giai đoạn), đánh giá trên Test. Nhánh base dùng một độ rộng chung; nhánh kmeans dùng độ rộng theo giai đoạn do K-Means gán. **Coverage** càng sát mức danh nghĩa càng tốt; **Winkler** (độ rộng + phạt khi giá thực nằm ngoài) càng nhỏ càng tốt.

| model | horizon | level_% | coverage_%_base | coverage_%_kmeans | width_usd_base | width_usd_kmeans | winkler_base | winkler_kmeans | Δwinkler_% | DM_winkler | p_value | kết_luận |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 1 | 80 | 81.853 | 81.081 | 46.461 | 45.012 | 72.734 | 72.119 | -0.847 | -0.937 | 0.349 | Không khác biệt có ý nghĩa |
| lightgbm | 1 | 95 | 95.882 | 94.981 | 83.176 | 79.900 | 115.009 | 110.620 | -3.817 | -1.504 | 0.133 | Không khác biệt có ý nghĩa |
| lightgbm | 7 | 80 | 84.176 | 82.620 | 127.301 | 125.925 | 175.214 | 172.932 | -1.303 | -0.608 | 0.543 | Không khác biệt có ý nghĩa |
| lightgbm | 7 | 95 | 96.368 | 95.979 | 213.698 | 202.630 | 261.809 | 241.181 | -7.879 | -1.546 | 0.122 | Không khác biệt có ý nghĩa |
| lightgbm | 30 | 80 | 88.369 | 86.631 | 260.654 | 258.689 | 299.059 | 296.907 | -0.720 | -0.375 | 0.708 | Không khác biệt có ý nghĩa |
| lightgbm | 30 | 95 | 99.599 | 99.465 | 462.225 | 450.297 | 464.425 | 452.887 | -2.485 | -0.807 | 0.420 | Không khác biệt có ý nghĩa |
| lstm | 1 | 80 | 81.982 | 80.824 | 46.158 | 44.997 | 72.449 | 72.040 | -0.565 | -0.572 | 0.568 | Không khác biệt có ý nghĩa |
| lstm | 1 | 95 | 95.882 | 94.723 | 83.760 | 78.921 | 114.692 | 110.480 | -3.673 | -1.445 | 0.149 | Không khác biệt có ý nghĩa |
| lstm | 7 | 80 | 85.344 | 81.453 | 127.954 | 124.737 | 174.016 | 174.690 | 0.387 | 0.181 | 0.857 | Không khác biệt có ý nghĩa |
| lstm | 7 | 95 | 96.368 | 95.460 | 212.881 | 203.919 | 260.908 | 242.103 | -7.207 | -1.349 | 0.178 | Không khác biệt có ý nghĩa |
| lstm | 30 | 80 | 89.439 | 87.968 | 266.709 | 261.669 | 302.790 | 298.346 | -1.468 | -0.786 | 0.432 | Không khác biệt có ý nghĩa |
| lstm | 30 | 95 | 99.332 | 99.465 | 448.895 | 437.518 | 453.556 | 442.802 | -2.371 | -0.841 | 0.401 | Không khác biệt có ý nghĩa |
| prophet | 1 | 80 | 82.239 | 81.467 | 47.367 | 46.148 | 73.586 | 73.127 | -0.624 | -0.657 | 0.511 | Không khác biệt có ý nghĩa |
| prophet | 1 | 95 | 95.882 | 94.466 | 84.514 | 80.314 | 115.105 | 112.286 | -2.449 | -0.992 | 0.322 | Không khác biệt có ý nghĩa |
| prophet | 7 | 80 | 86.252 | 84.565 | 142.079 | 141.670 | 182.659 | 183.369 | 0.388 | 0.135 | 0.892 | Không khác biệt có ý nghĩa |
| prophet | 7 | 95 | 96.887 | 96.498 | 236.343 | 222.615 | 269.832 | 251.911 | -6.642 | -1.771 | 0.077 | Không khác biệt có ý nghĩa |
| prophet | 30 | 80 | 93.984 | 84.893 | 325.431 | 320.940 | 350.120 | 374.593 | 6.990 | 0.994 | 0.321 | Không khác biệt có ý nghĩa |
| prophet | 30 | 95 | 99.866 | 99.866 | 539.902 | 533.648 | 540.096 | 533.798 | -1.166 | -0.236 | 0.814 | Không khác biệt có ý nghĩa |
| sarimax | 1 | 80 | 82.239 | 81.081 | 46.571 | 45.282 | 72.364 | 71.782 | -0.804 | -0.781 | 0.435 | Không khác biệt có ý nghĩa |
| sarimax | 1 | 95 | 96.010 | 94.981 | 84.716 | 80.022 | 114.321 | 109.655 | -4.081 | -1.615 | 0.107 | Không khác biệt có ý nghĩa |
| sarimax | 7 | 80 | 85.344 | 84.436 | 129.469 | 131.116 | 175.675 | 171.496 | -2.379 | -0.829 | 0.407 | Không khác biệt có ý nghĩa |
| sarimax | 7 | 95 | 96.109 | 97.017 | 214.236 | 215.061 | 261.907 | 243.300 | -7.104 | -1.130 | 0.259 | Không khác biệt có ý nghĩa |
| sarimax | 30 | 80 | 89.706 | 91.711 | 266.511 | 300.656 | 301.468 | 322.053 | 6.828 | 2.890 | 0.004 | K-Means KÉM HƠN |
| sarimax | 30 | 95 | 99.599 | 99.733 | 461.152 | 470.363 | 463.456 | 473.413 | 2.148 | 0.553 | 0.581 | Không khác biệt có ý nghĩa |
| xgboost | 1 | 80 | 82.111 | 80.824 | 46.480 | 45.201 | 72.769 | 72.180 | -0.810 | -0.890 | 0.374 | Không khác biệt có ý nghĩa |
| xgboost | 1 | 95 | 95.882 | 94.852 | 83.183 | 79.478 | 115.132 | 110.694 | -3.854 | -1.507 | 0.132 | Không khác biệt có ý nghĩa |
| xgboost | 7 | 80 | 84.306 | 82.361 | 127.476 | 125.563 | 175.207 | 173.015 | -1.251 | -0.561 | 0.575 | Không khác biệt có ý nghĩa |
| xgboost | 7 | 95 | 96.368 | 95.590 | 213.077 | 203.977 | 261.803 | 241.724 | -7.669 | -1.344 | 0.179 | Không khác biệt có ý nghĩa |
| xgboost | 30 | 80 | 88.636 | 87.166 | 261.200 | 260.042 | 299.131 | 297.411 | -0.575 | -0.292 | 0.770 | Không khác biệt có ý nghĩa |
| xgboost | 30 | 95 | 99.599 | 99.465 | 461.070 | 450.459 | 463.393 | 452.996 | -2.244 | -0.729 | 0.466 | Không khác biệt có ý nghĩa |

### Coverage và độ rộng theo giai đoạn

| model | horizon | level_% | regime | n | coverage_%_base | coverage_%_kmeans | width_usd_base | width_usd_kmeans |
|---|---|---|---|---|---|---|---|---|
| lightgbm | 1 | 80 | Bear | 357 | 84.31 | 82.07 | 46.21 | 42.60 |
| lightgbm | 1 | 80 | Bull | 286 | 82.52 | 77.97 | 46.65 | 38.78 |
| lightgbm | 1 | 80 | StrongBull | 105 | 77.14 | 86.67 | 47.87 | 63.60 |
| lightgbm | 1 | 80 | Volatile | 29 | 62.07 | 79.31 | 42.66 | 68.89 |
| lightgbm | 1 | 95 | Bear | 357 | 97.20 | 96.08 | 82.72 | 73.79 |
| lightgbm | 1 | 95 | Bull | 286 | 96.85 | 93.36 | 83.51 | 70.00 |
| lightgbm | 1 | 95 | StrongBull | 105 | 93.33 | 96.19 | 85.70 | 114.16 |
| lightgbm | 1 | 95 | Volatile | 29 | 79.31 | 93.10 | 76.36 | 128.72 |
| lightgbm | 7 | 80 | Bear | 357 | 87.68 | 86.27 | 126.62 | 119.20 |
| lightgbm | 7 | 80 | Bull | 285 | 82.46 | 77.89 | 127.82 | 111.92 |
| lightgbm | 7 | 80 | StrongBull | 100 | 83.00 | 87.00 | 131.30 | 169.80 |
| lightgbm | 7 | 80 | Volatile | 29 | 62.07 | 68.97 | 116.70 | 194.98 |
| lightgbm | 7 | 95 | Bear | 357 | 99.44 | 96.92 | 212.56 | 186.06 |
| lightgbm | 7 | 95 | Bull | 285 | 96.84 | 95.44 | 214.58 | 183.00 |
| lightgbm | 7 | 95 | StrongBull | 100 | 92.00 | 93.00 | 220.42 | 266.77 |
| lightgbm | 7 | 95 | Volatile | 29 | 68.97 | 100.00 | 195.90 | 378.35 |
| lightgbm | 30 | 80 | Bear | 355 | 87.61 | 86.48 | 259.26 | 252.02 |
| lightgbm | 30 | 80 | Bull | 268 | 91.79 | 85.45 | 261.90 | 228.17 |
| lightgbm | 30 | 80 | StrongBull | 96 | 85.42 | 92.71 | 269.11 | 345.47 |
| lightgbm | 30 | 80 | Volatile | 29 | 75.86 | 79.31 | 238.26 | 335.13 |
| lightgbm | 30 | 95 | Bear | 355 | 100.00 | 100.00 | 459.75 | 440.52 |
| lightgbm | 30 | 95 | Bull | 268 | 100.00 | 98.51 | 464.43 | 380.06 |
| lightgbm | 30 | 95 | StrongBull | 96 | 97.92 | 100.00 | 477.22 | 634.95 |
| lightgbm | 30 | 95 | Volatile | 29 | 96.55 | 100.00 | 422.52 | 607.82 |
| lstm | 1 | 80 | Bear | 357 | 84.59 | 82.07 | 45.90 | 42.82 |
| lstm | 1 | 80 | Bull | 286 | 82.87 | 77.27 | 46.34 | 37.75 |
| lstm | 1 | 80 | StrongBull | 105 | 76.19 | 86.67 | 47.56 | 64.36 |
| lstm | 1 | 80 | Volatile | 29 | 62.07 | 79.31 | 42.37 | 73.16 |
| lstm | 1 | 95 | Bear | 357 | 97.20 | 95.24 | 83.30 | 72.17 |
| lstm | 1 | 95 | Bull | 286 | 96.85 | 93.36 | 84.10 | 69.21 |
| lstm | 1 | 95 | StrongBull | 105 | 93.33 | 97.14 | 86.30 | 114.63 |
| lstm | 1 | 95 | Volatile | 29 | 79.31 | 93.10 | 76.89 | 128.42 |
| lstm | 7 | 80 | Bear | 357 | 89.64 | 84.31 | 127.27 | 118.10 |
| lstm | 7 | 80 | Bull | 285 | 83.16 | 77.54 | 128.46 | 109.81 |
| lstm | 7 | 80 | StrongBull | 100 | 83.00 | 88.00 | 131.98 | 173.92 |
| lstm | 7 | 80 | Volatile | 29 | 62.07 | 62.07 | 117.49 | 183.46 |
| lstm | 7 | 95 | Bear | 357 | 99.44 | 97.20 | 211.74 | 188.67 |
| lstm | 7 | 95 | Bull | 285 | 96.84 | 93.68 | 213.72 | 181.49 |
| lstm | 7 | 95 | StrongBull | 100 | 92.00 | 93.00 | 219.58 | 271.23 |
| lstm | 7 | 95 | Volatile | 29 | 68.97 | 100.00 | 195.47 | 379.93 |
| lstm | 30 | 80 | Bear | 355 | 90.14 | 87.61 | 265.40 | 252.25 |
| lstm | 30 | 80 | Bull | 268 | 91.04 | 87.69 | 267.77 | 241.01 |
| lstm | 30 | 80 | StrongBull | 96 | 86.46 | 91.67 | 275.10 | 327.47 |
| lstm | 30 | 80 | Volatile | 29 | 75.86 | 82.76 | 245.12 | 350.08 |
| lstm | 30 | 95 | Bear | 355 | 100.00 | 100.00 | 446.70 | 421.57 |
| lstm | 30 | 95 | Bull | 268 | 100.00 | 98.51 | 450.68 | 384.31 |
| lstm | 30 | 95 | StrongBull | 96 | 97.92 | 100.00 | 463.02 | 604.04 |
| lstm | 30 | 95 | Volatile | 29 | 89.66 | 100.00 | 412.57 | 573.23 |
| prophet | 1 | 80 | Bear | 357 | 85.71 | 82.91 | 47.11 | 43.73 |
| prophet | 1 | 80 | Bull | 286 | 82.17 | 79.02 | 47.56 | 40.14 |
| prophet | 1 | 80 | StrongBull | 105 | 77.14 | 84.76 | 48.79 | 64.25 |
| prophet | 1 | 80 | Volatile | 29 | 58.62 | 75.86 | 43.46 | 69.63 |
| prophet | 1 | 95 | Bear | 357 | 97.48 | 95.24 | 84.06 | 73.97 |
| prophet | 1 | 95 | Bull | 286 | 96.85 | 92.66 | 84.85 | 70.37 |
| prophet | 1 | 95 | StrongBull | 105 | 92.38 | 97.14 | 87.06 | 115.05 |
| prophet | 1 | 95 | Volatile | 29 | 79.31 | 93.10 | 77.55 | 130.66 |
| prophet | 7 | 80 | Bear | 357 | 90.20 | 89.36 | 141.42 | 132.89 |
| prophet | 7 | 80 | Bull | 285 | 84.91 | 79.30 | 142.63 | 124.89 |
| prophet | 7 | 80 | StrongBull | 100 | 83.00 | 85.00 | 146.37 | 182.39 |
| prophet | 7 | 80 | Volatile | 29 | 62.07 | 75.86 | 130.00 | 274.25 |
| prophet | 7 | 95 | Bear | 357 | 99.72 | 98.04 | 235.25 | 204.52 |
| prophet | 7 | 95 | Bull | 285 | 97.54 | 95.79 | 237.25 | 203.85 |
| prophet | 7 | 95 | StrongBull | 100 | 93.00 | 92.00 | 243.47 | 278.25 |
| prophet | 7 | 95 | Volatile | 29 | 68.97 | 100.00 | 216.25 | 437.88 |
| prophet | 30 | 80 | Bear | 355 | 95.49 | 76.34 | 324.66 | 263.54 |
| prophet | 30 | 80 | Bull | 268 | 96.27 | 95.15 | 326.60 | 329.18 |
| prophet | 30 | 80 | StrongBull | 96 | 86.46 | 83.33 | 333.90 | 420.92 |
| prophet | 30 | 80 | Volatile | 29 | 79.31 | 100.00 | 295.96 | 616.44 |
| prophet | 30 | 95 | Bear | 355 | 100.00 | 99.72 | 538.63 | 481.54 |
| prophet | 30 | 95 | Bull | 268 | 100.00 | 100.00 | 541.85 | 489.91 |
| prophet | 30 | 95 | StrongBull | 96 | 98.96 | 100.00 | 553.95 | 697.66 |
| prophet | 30 | 95 | Volatile | 29 | 100.00 | 100.00 | 491.00 | 1032.83 |
| sarimax | 1 | 80 | Bear | 357 | 84.59 | 82.91 | 46.32 | 43.94 |
| sarimax | 1 | 80 | Bull | 286 | 82.87 | 76.92 | 46.76 | 37.32 |
| sarimax | 1 | 80 | StrongBull | 105 | 78.10 | 86.67 | 47.98 | 64.80 |
| sarimax | 1 | 80 | Volatile | 29 | 62.07 | 79.31 | 42.76 | 69.58 |
| sarimax | 1 | 95 | Bear | 357 | 97.48 | 95.80 | 84.25 | 74.97 |
| sarimax | 1 | 95 | Bull | 286 | 96.85 | 93.71 | 85.06 | 69.77 |
| sarimax | 1 | 95 | StrongBull | 105 | 93.33 | 96.19 | 87.28 | 111.15 |
| sarimax | 1 | 95 | Volatile | 29 | 79.31 | 93.10 | 77.79 | 130.52 |
| sarimax | 7 | 80 | Bear | 357 | 89.08 | 87.39 | 128.76 | 122.18 |
| sarimax | 7 | 80 | Bull | 285 | 84.21 | 79.30 | 130.00 | 118.02 |
| sarimax | 7 | 80 | StrongBull | 100 | 83.00 | 89.00 | 133.56 | 169.61 |
| sarimax | 7 | 80 | Volatile | 29 | 58.62 | 82.76 | 118.88 | 237.04 |
| sarimax | 7 | 95 | Bear | 357 | 99.16 | 98.60 | 213.07 | 202.24 |
| sarimax | 7 | 95 | Bull | 285 | 96.84 | 95.79 | 215.11 | 192.79 |
| sarimax | 7 | 95 | StrongBull | 100 | 91.00 | 94.00 | 221.00 | 278.23 |
| sarimax | 7 | 95 | Volatile | 29 | 68.97 | 100.00 | 196.71 | 373.89 |
| sarimax | 30 | 80 | Bear | 355 | 88.17 | 93.80 | 265.03 | 305.50 |
| sarimax | 30 | 80 | Bull | 268 | 94.03 | 88.81 | 267.75 | 252.85 |
| sarimax | 30 | 80 | StrongBull | 96 | 86.46 | 89.58 | 275.14 | 386.30 |
| sarimax | 30 | 80 | Volatile | 29 | 79.31 | 100.00 | 244.67 | 399.54 |
| sarimax | 30 | 95 | Bear | 355 | 100.00 | 100.00 | 458.59 | 468.85 |
| sarimax | 30 | 95 | Bull | 268 | 100.00 | 100.00 | 463.29 | 403.96 |
| sarimax | 30 | 95 | StrongBull | 96 | 97.92 | 97.92 | 476.09 | 537.14 |
| sarimax | 30 | 95 | Volatile | 29 | 96.55 | 100.00 | 423.37 | 881.46 |
| xgboost | 1 | 80 | Bear | 357 | 84.31 | 82.07 | 46.23 | 42.95 |
| xgboost | 1 | 80 | Bull | 286 | 82.87 | 77.62 | 46.67 | 38.70 |
| xgboost | 1 | 80 | StrongBull | 105 | 78.10 | 85.71 | 47.89 | 63.87 |
| xgboost | 1 | 80 | Volatile | 29 | 62.07 | 79.31 | 42.67 | 69.40 |
| xgboost | 1 | 95 | Bear | 357 | 97.20 | 95.80 | 82.73 | 73.46 |
| xgboost | 1 | 95 | Bull | 286 | 96.85 | 93.36 | 83.52 | 69.47 |
| xgboost | 1 | 95 | StrongBull | 105 | 93.33 | 96.19 | 85.71 | 113.93 |
| xgboost | 1 | 95 | Volatile | 29 | 79.31 | 93.10 | 76.37 | 127.45 |
| xgboost | 7 | 80 | Bear | 357 | 87.68 | 85.99 | 126.79 | 118.36 |
| xgboost | 7 | 80 | Bull | 285 | 82.81 | 77.89 | 127.99 | 111.43 |
| xgboost | 7 | 80 | StrongBull | 100 | 83.00 | 87.00 | 131.49 | 172.38 |
| xgboost | 7 | 80 | Volatile | 29 | 62.07 | 65.52 | 116.96 | 191.75 |
| xgboost | 7 | 95 | Bear | 357 | 99.72 | 97.48 | 211.94 | 189.08 |
| xgboost | 7 | 95 | Bull | 285 | 96.84 | 93.68 | 213.94 | 179.41 |
| xgboost | 7 | 95 | StrongBull | 100 | 91.00 | 93.00 | 219.79 | 273.98 |
| xgboost | 7 | 95 | Volatile | 29 | 68.97 | 100.00 | 195.49 | 387.41 |
| xgboost | 30 | 80 | Bear | 355 | 87.61 | 86.76 | 259.76 | 252.51 |
| xgboost | 30 | 80 | Bull | 268 | 92.54 | 86.57 | 262.40 | 229.87 |
| xgboost | 30 | 80 | StrongBull | 96 | 85.42 | 92.71 | 269.64 | 348.42 |
| xgboost | 30 | 80 | Volatile | 29 | 75.86 | 79.31 | 239.77 | 338.56 |
| xgboost | 30 | 95 | Bear | 355 | 100.00 | 100.00 | 458.53 | 440.58 |
| xgboost | 30 | 95 | Bull | 268 | 100.00 | 98.51 | 463.19 | 380.63 |
| xgboost | 30 | 95 | StrongBull | 96 | 97.92 | 100.00 | 475.98 | 632.79 |
| xgboost | 30 | 95 | Volatile | 29 | 96.55 | 100.00 | 423.24 | 613.16 |

- Giai đoạn **Volatile** (khoảng 80%, trung bình mọi model × h): coverage base 66.7% → kmeans 79.3%; độ rộng 138.5 → 231.5 USD.
- Giai đoạn **Bull** (khoảng 80%, trung bình mọi model × h): coverage base 86.4% → kmeans 81.6%; độ rộng 151.8 → 136.7 USD.

![Khoảng dự đoán lightgbm](figures/lightgbm_intervals_h7.png)

![Coverage theo giai đoạn lightgbm](figures/lightgbm_interval_coverage_by_regime.png)

![Khoảng dự đoán lstm](figures/lstm_intervals_h7.png)

![Coverage theo giai đoạn lstm](figures/lstm_interval_coverage_by_regime.png)

![Khoảng dự đoán prophet](figures/prophet_intervals_h7.png)

![Coverage theo giai đoạn prophet](figures/prophet_interval_coverage_by_regime.png)

![Khoảng dự đoán sarimax](figures/sarimax_intervals_h7.png)

![Coverage theo giai đoạn sarimax](figures/sarimax_interval_coverage_by_regime.png)

![Khoảng dự đoán xgboost](figures/xgboost_intervals_h7.png)

![Coverage theo giai đoạn xgboost](figures/xgboost_interval_coverage_by_regime.png)

## 6. Độ tin cậy của khoảng dự đoán trong từng giai đoạn

Một khoảng 80% tốt phải chứa giá thật khoảng 80% số lần **trong mọi điều kiện thị trường**, không chỉ trung bình. Bảng dưới đo coverage trong từng giai đoạn trên Test; *lệch có ý nghĩa* = kiểm định nhị thức coverage = mức danh nghĩa bác bỏ ở α = 0.05 (cỡ mẫu hiệu dụng n/h vì sai số h bước chồng lấn). Wilcoxon (một phía) kiểm định |lệch| của nhánh kmeans nhỏ hơn nhánh base trên cùng (model, h, giai đoạn).

| level_% | n_cấu_hình | lệch_TB_base | lệch_max_base | số_lệch_có_ý_nghĩa_base | coverage_Volatile_base | lệch_TB_kmeans | lệch_max_kmeans | số_lệch_có_ý_nghĩa_kmeans | coverage_Volatile_kmeans | Wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|
| 80 | 60 | 7.864 | 21.379 | 10 | 66.667 | 6.074 | 20.000 | 0 | 79.310 | 0.037 |
| 95 | 60 | 6.129 | 26.034 | 7 | 81.379 | 2.918 | 5.000 | 0 | 97.701 | 0.000 |

![Hiệu chỉnh theo giai đoạn](figures/calibration_by_regime.png)

Các cấu hình lệch có ý nghĩa:

| model | horizon | level_% | branch | regime | n | n_eff | coverage_% | lệch_% | p_binom |
|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 1 | 80 | base | Bear | 357 | 357 | 84.314 | 4.314 | 0.040 |
| lightgbm | 1 | 80 | base | Volatile | 29 | 29 | 62.069 | -17.931 | 0.032 |
| lstm | 1 | 80 | base | Bear | 357 | 357 | 84.594 | 4.594 | 0.029 |
| lstm | 1 | 80 | base | Volatile | 29 | 29 | 62.069 | -17.931 | 0.032 |
| prophet | 1 | 80 | base | Bear | 357 | 357 | 85.714 | 5.714 | 0.007 |
| prophet | 1 | 80 | base | Volatile | 29 | 29 | 58.621 | -21.379 | 0.008 |
| sarimax | 1 | 80 | base | Bear | 357 | 357 | 84.594 | 4.594 | 0.029 |
| sarimax | 1 | 80 | base | Volatile | 29 | 29 | 62.069 | -17.931 | 0.032 |
| xgboost | 1 | 80 | base | Bear | 357 | 357 | 84.314 | 4.314 | 0.040 |
| xgboost | 1 | 80 | base | Volatile | 29 | 29 | 62.069 | -17.931 | 0.032 |
| lightgbm | 1 | 95 | base | Volatile | 29 | 29 | 79.310 | -15.690 | 0.003 |
| lstm | 1 | 95 | base | Volatile | 29 | 29 | 79.310 | -15.690 | 0.003 |
| prophet | 1 | 95 | base | Bear | 357 | 357 | 97.479 | 2.479 | 0.028 |
| prophet | 1 | 95 | base | Volatile | 29 | 29 | 79.310 | -15.690 | 0.003 |
| sarimax | 1 | 95 | base | Bear | 357 | 357 | 97.479 | 2.479 | 0.028 |
| sarimax | 1 | 95 | base | Volatile | 29 | 29 | 79.310 | -15.690 | 0.003 |
| xgboost | 1 | 95 | base | Volatile | 29 | 29 | 79.310 | -15.690 | 0.003 |

- Không phân lớp: một độ rộng chung cho mọi ngày → **quá hẹp khi biến động mạnh** (giá thật rơi ra ngoài nhiều hơn danh nghĩa) và **quá rộng khi thị trường êm**.
- Có phân lớp: K-Means gán giai đoạn trước, độ rộng hiệu chỉnh riêng cho từng giai đoạn → khoảng nới ra đúng lúc rủi ro cao, thu hẹp khi êm.

## 7. Chi tiết chỉ số dự đoán điểm trên Test

MAE, RMSE: USD/oz · MAPE: % · DA: % dự đoán đúng chiều tăng/giảm.

| model | branch | horizon | MAE | RMSE | MAPE | R2 | MASE | DA | n |
|---|---|---|---|---|---|---|---|---|---|
| lightgbm | Không phân lớp | 1 | 12.7739 | 19.8086 | 0.7148 | 0.9614 | 1.0040 | 46.3320 | 777 |
| lightgbm | Có phân lớp K-Means | 1 | 12.7804 | 19.8051 | 0.7152 | 0.9614 | 1.0045 | 46.3320 | 777 |
| lstm | Không phân lớp | 1 | 12.8472 | 19.7521 | 0.7189 | 0.9616 | 1.0097 | 45.9459 | 777 |
| lstm | Có phân lớp K-Means | 1 | 12.8610 | 19.7816 | 0.7197 | 0.9615 | 1.0108 | 45.1737 | 777 |
| naive | Naive (giá t+h = giá t) | 1 | 12.7236 | 19.8206 | 0.7119 | 0.9614 | 1.0000 |  | 777 |
| naive | Naive (giá t+h = giá t) | 1 | 12.7236 | 19.8206 | 0.7119 | 0.9614 | 1.0000 |  | 777 |
| naive | Naive (giá t+h = giá t) | 1 | 12.7236 | 19.8206 | 0.7119 | 0.9614 | 1.0000 |  | 777 |
| naive | Naive (giá t+h = giá t) | 1 | 12.7236 | 19.8206 | 0.7119 | 0.9614 | 1.0000 |  | 777 |
| naive | Naive (giá t+h = giá t) | 1 | 12.7236 | 19.8206 | 0.7119 | 0.9614 | 1.0000 |  | 777 |
| prophet | Không phân lớp | 1 | 12.8630 | 19.9256 | 0.7196 | 0.9610 | 1.0110 | 44.7876 | 777 |
| prophet | Có phân lớp K-Means | 1 | 13.1511 | 20.0562 | 0.7356 | 0.9604 | 1.0336 | 41.5701 | 777 |
| sarimax | Không phân lớp | 1 | 12.9862 | 19.7837 | 0.7266 | 0.9615 | 1.0206 | 43.7580 | 777 |
| sarimax | Có phân lớp K-Means | 1 | 12.9654 | 19.7117 | 0.7254 | 0.9618 | 1.0190 | 44.2728 | 777 |
| xgboost | Không phân lớp | 1 | 12.7638 | 19.8064 | 0.7143 | 0.9614 | 1.0032 | 46.3320 | 777 |
| xgboost | Có phân lớp K-Means | 1 | 12.7652 | 19.8075 | 0.7143 | 0.9614 | 1.0033 | 46.0746 | 777 |
| lightgbm | Không phân lớp | 7 | 35.5067 | 47.4771 | 1.9944 | 0.7701 | 0.9952 | 55.2529 | 771 |
| lightgbm | Có phân lớp K-Means | 7 | 35.4890 | 47.4557 | 1.9935 | 0.7703 | 0.9947 | 55.1232 | 771 |
| lstm | Không phân lớp | 7 | 35.4320 | 47.1956 | 1.9895 | 0.7728 | 0.9931 | 55.5123 | 771 |
| lstm | Có phân lớp K-Means | 7 | 35.6460 | 47.7584 | 2.0034 | 0.7674 | 0.9991 | 56.6796 | 771 |
| naive | Naive (giá t+h = giá t) | 7 | 35.6765 | 47.3957 | 2.0022 | 0.7709 | 1.0000 |  | 771 |
| naive | Naive (giá t+h = giá t) | 7 | 35.6765 | 47.3957 | 2.0022 | 0.7709 | 1.0000 |  | 771 |
| naive | Naive (giá t+h = giá t) | 7 | 35.6765 | 47.3957 | 2.0022 | 0.7709 | 1.0000 |  | 771 |
| naive | Naive (giá t+h = giá t) | 7 | 35.6765 | 47.3957 | 2.0022 | 0.7709 | 1.0000 |  | 771 |
| naive | Naive (giá t+h = giá t) | 7 | 35.6765 | 47.3957 | 2.0022 | 0.7709 | 1.0000 |  | 771 |
| prophet | Không phân lớp | 7 | 36.6747 | 48.6404 | 2.0585 | 0.7587 | 1.0280 | 48.1193 | 771 |
| prophet | Có phân lớp K-Means | 7 | 38.4139 | 51.0344 | 2.1516 | 0.7343 | 1.0767 | 51.7510 | 771 |
| sarimax | Không phân lớp | 7 | 35.4549 | 47.4408 | 1.9916 | 0.7704 | 0.9938 | 55.3826 | 771 |
| sarimax | Có phân lớp K-Means | 7 | 35.6205 | 47.0896 | 1.9998 | 0.7738 | 0.9984 | 53.0480 | 771 |
| xgboost | Không phân lớp | 7 | 35.5376 | 47.4879 | 1.9962 | 0.7700 | 0.9961 | 55.2529 | 771 |
| xgboost | Có phân lớp K-Means | 7 | 35.5262 | 47.4741 | 1.9956 | 0.7701 | 0.9958 | 55.2529 | 771 |
| lightgbm | Không phân lớp | 30 | 70.6598 | 85.5217 | 3.9250 | 0.1327 | 1.0333 | 48.9305 | 748 |
| lightgbm | Có phân lớp K-Means | 30 | 70.6158 | 85.4613 | 3.9224 | 0.1339 | 1.0326 | 48.9305 | 748 |
| lstm | Không phân lớp | 30 | 68.3808 | 84.1162 | 3.7913 | 0.1610 | 0.9999 | 50.6684 | 748 |
| lstm | Có phân lớp K-Means | 30 | 69.8280 | 85.1502 | 3.8791 | 0.1402 | 1.0211 | 50.5348 | 748 |
| naive | Naive (giá t+h = giá t) | 30 | 68.3852 | 84.7256 | 3.7887 | 0.1488 | 1.0000 |  | 748 |
| naive | Naive (giá t+h = giá t) | 30 | 68.3852 | 84.7256 | 3.7887 | 0.1488 | 1.0000 |  | 748 |
| naive | Naive (giá t+h = giá t) | 30 | 68.3852 | 84.7256 | 3.7887 | 0.1488 | 1.0000 |  | 748 |
| naive | Naive (giá t+h = giá t) | 30 | 68.3852 | 84.7256 | 3.7887 | 0.1488 | 1.0000 |  | 748 |
| naive | Naive (giá t+h = giá t) | 30 | 68.3852 | 84.7256 | 3.7887 | 0.1488 | 1.0000 |  | 748 |
| prophet | Không phân lớp | 30 | 75.2976 | 91.0179 | 4.1805 | 0.0176 | 1.1011 | 41.0428 | 748 |
| prophet | Có phân lớp K-Means | 30 | 86.8571 | 108.1447 | 4.7792 | -0.3868 | 1.2701 | 49.3316 | 748 |
| sarimax | Không phân lớp | 30 | 70.5531 | 85.3234 | 3.9187 | 0.1367 | 1.0317 | 48.9305 | 748 |
| sarimax | Có phân lớp K-Means | 30 | 69.3723 | 85.5654 | 3.8620 | 0.1318 | 1.0144 | 52.1390 | 748 |
| xgboost | Không phân lớp | 30 | 70.5285 | 85.3588 | 3.9174 | 0.1360 | 1.0313 | 48.9305 | 748 |
| xgboost | Có phân lớp K-Means | 30 | 70.5313 | 85.3620 | 3.9175 | 0.1359 | 1.0314 | 48.9305 | 748 |

![Dự đoán lightgbm](figures/lightgbm_test_predictions.png)

![Dự đoán lstm](figures/lstm_test_predictions.png)

![Dự đoán prophet](figures/prophet_test_predictions.png)

![Dự đoán sarimax](figures/sarimax_test_predictions.png)

![Dự đoán xgboost](figures/xgboost_test_predictions.png)

## 8. Dự đoán điểm theo từng giai đoạn thị trường (Test)

Cho biết phân lớp giúp/hại ở giai đoạn nào.

| model | horizon | regime | nhãn | n | MAE_base | MAE_kmeans | ΔMAE_% |
|---|---|---|---|---|---|---|---|
| lightgbm | 1 | Bear | Giảm | 357.000 | 11.184 | 11.186 | 0.010 |
| lightgbm | 1 | Bull | Tăng | 286.000 | 12.515 | 12.520 | 0.039 |
| lightgbm | 1 | StrongBull | Tăng mạnh | 105.000 | 15.973 | 15.983 | 0.063 |
| lightgbm | 1 | Volatile | Biến động mạnh | 29.000 | 23.307 | 23.382 | 0.323 |
| lightgbm | 7 | Bear | Giảm | 357.000 | 31.723 | 31.714 | -0.031 |
| lightgbm | 7 | Bull | Tăng | 285.000 | 36.191 | 36.165 | -0.073 |
| lightgbm | 7 | StrongBull | Tăng mạnh | 100.000 | 40.176 | 40.107 | -0.171 |
| lightgbm | 7 | Volatile | Biến động mạnh | 29.000 | 59.252 | 59.397 | 0.245 |
| lightgbm | 30 | Bear | Giảm | 355.000 | 71.060 | 71.029 | -0.043 |
| lightgbm | 30 | Bull | Tăng | 268.000 | 64.943 | 64.910 | -0.050 |
| lightgbm | 30 | StrongBull | Tăng mạnh | 96.000 | 81.060 | 81.109 | 0.060 |
| lightgbm | 30 | Volatile | Biến động mạnh | 29.000 | 84.166 | 83.550 | -0.732 |
| lstm | 1 | Bear | Giảm | 357.000 | 11.273 | 11.293 | 0.179 |
| lstm | 1 | Bull | Tăng | 286.000 | 12.421 | 12.429 | 0.058 |
| lstm | 1 | StrongBull | Tăng mạnh | 105.000 | 16.321 | 16.378 | 0.347 |
| lstm | 1 | Volatile | Biến động mạnh | 29.000 | 23.845 | 23.691 | -0.646 |
| lstm | 7 | Bear | Giảm | 357.000 | 31.171 | 31.949 | 2.496 |
| lstm | 7 | Bull | Tăng | 285.000 | 36.493 | 36.178 | -0.863 |
| lstm | 7 | StrongBull | Tăng mạnh | 100.000 | 40.547 | 39.552 | -2.455 |
| lstm | 7 | Volatile | Biến động mạnh | 29.000 | 59.826 | 62.466 | 4.412 |
| lstm | 30 | Bear | Giảm | 355.000 | 68.105 | 70.314 | 3.244 |
| lstm | 30 | Bull | Tăng | 268.000 | 64.547 | 65.232 | 1.060 |
| lstm | 30 | StrongBull | Tăng mạnh | 96.000 | 75.265 | 75.260 | -0.006 |
| lstm | 30 | Volatile | Biến động mạnh | 29.000 | 84.396 | 88.370 | 4.709 |
| prophet | 1 | Bear | Giảm | 357.000 | 11.192 | 11.622 | 3.840 |
| prophet | 1 | Bull | Tăng | 286.000 | 12.689 | 12.703 | 0.109 |
| prophet | 1 | StrongBull | Tăng mạnh | 105.000 | 16.011 | 16.471 | 2.869 |
| prophet | 1 | Volatile | Biến động mạnh | 29.000 | 23.749 | 24.378 | 2.644 |
| prophet | 7 | Bear | Giảm | 357.000 | 32.251 | 34.059 | 5.608 |
| prophet | 7 | Bull | Tăng | 285.000 | 37.879 | 37.911 | 0.084 |
| prophet | 7 | StrongBull | Tăng mạnh | 100.000 | 41.478 | 45.876 | 10.604 |
| prophet | 7 | Volatile | Biến động mạnh | 29.000 | 62.735 | 71.234 | 13.548 |
| prophet | 30 | Bear | Giảm | 355.000 | 74.668 | 77.930 | 4.369 |
| prophet | 30 | Bull | Tăng | 268.000 | 69.165 | 73.403 | 6.128 |
| prophet | 30 | StrongBull | Tăng mạnh | 96.000 | 89.021 | 139.449 | 56.647 |
| prophet | 30 | Volatile | Biến động mạnh | 29.000 | 94.251 | 146.371 | 55.299 |
| sarimax | 1 | Bear | Giảm | 357.000 | 11.409 | 11.421 | 0.106 |
| sarimax | 1 | Bull | Tăng | 286.000 | 12.574 | 12.526 | -0.382 |
| sarimax | 1 | StrongBull | Tăng mạnh | 105.000 | 16.324 | 16.374 | 0.303 |
| sarimax | 1 | Volatile | Biến động mạnh | 29.000 | 24.382 | 23.969 | -1.693 |
| sarimax | 7 | Bear | Giảm | 357.000 | 31.602 | 31.596 | -0.021 |
| sarimax | 7 | Bull | Tăng | 285.000 | 36.027 | 36.037 | 0.027 |
| sarimax | 7 | StrongBull | Tăng mạnh | 100.000 | 40.315 | 41.932 | 4.011 |
| sarimax | 7 | Volatile | Biến động mạnh | 29.000 | 60.501 | 59.313 | -1.963 |
| sarimax | 30 | Bear | Giảm | 355.000 | 71.066 | 70.979 | -0.122 |
| sarimax | 30 | Bull | Tăng | 268.000 | 64.841 | 67.511 | 4.118 |
| sarimax | 30 | StrongBull | Tăng mạnh | 96.000 | 81.177 | 67.957 | -16.285 |
| sarimax | 30 | Volatile | Biến động mạnh | 29.000 | 81.900 | 71.590 | -12.588 |
| xgboost | 1 | Bear | Giảm | 357.000 | 11.173 | 11.175 | 0.021 |
| xgboost | 1 | Bull | Tăng | 286.000 | 12.500 | 12.504 | 0.036 |
| xgboost | 1 | StrongBull | Tăng mạnh | 105.000 | 15.968 | 15.960 | -0.051 |
| xgboost | 1 | Volatile | Biến động mạnh | 29.000 | 23.353 | 23.344 | -0.037 |
| xgboost | 7 | Bear | Giảm | 357.000 | 31.631 | 31.627 | -0.012 |
| xgboost | 7 | Bull | Tăng | 285.000 | 36.204 | 36.209 | 0.012 |
| xgboost | 7 | StrongBull | Tăng mạnh | 100.000 | 40.393 | 40.314 | -0.194 |
| xgboost | 7 | Volatile | Biến động mạnh | 29.000 | 60.331 | 60.304 | -0.045 |
| xgboost | 30 | Bear | Giảm | 355.000 | 71.022 | 71.018 | -0.006 |
| xgboost | 30 | Bull | Tăng | 268.000 | 64.895 | 64.888 | -0.011 |
| xgboost | 30 | StrongBull | Tăng mạnh | 96.000 | 81.104 | 81.150 | 0.056 |
| xgboost | 30 | Volatile | Biến động mạnh | 29.000 | 81.536 | 81.574 | 0.047 |

![Theo giai đoạn lightgbm](figures/lightgbm_mae_by_regime.png)

![Theo giai đoạn lstm](figures/lstm_mae_by_regime.png)

![Theo giai đoạn prophet](figures/prophet_mae_by_regime.png)

![Theo giai đoạn sarimax](figures/sarimax_mae_by_regime.png)

![Theo giai đoạn xgboost](figures/xgboost_mae_by_regime.png)

## 9. Model có dùng thông tin phân lớp không? (Feature importance, nhánh kmeans)

XGBoost/LightGBM: gain · SARIMAX: |z| của hệ số exog. Prophet: xem hệ số drift theo giai đoạn trong `prophet/feature_importance.csv`. LSTM không có importance.

| model | horizon | n_features | tổng_gain_regime_% | rank_tốt_nhất | feature_regime_mạnh_nhất |
|---|---|---|---|---|---|
| lightgbm | 1 | 77 | 0.00 | 73 | kmeans_Bear |
| lightgbm | 7 | 77 | 0.96 | 18 | kmeans_Volatile |
| lightgbm | 30 | 77 | 0.00 | 73 | kmeans_Bear |
| sarimax | 1 | 7 | 27.11 | 3 | kmeans_StrongBull |
| sarimax | 7 | 7 | 27.11 | 3 | kmeans_StrongBull |
| sarimax | 30 | 7 | 27.11 | 3 | kmeans_StrongBull |
| xgboost | 1 | 77 | 0.00 | 73 | kmeans_Bear |
| xgboost | 7 | 77 | 0.00 | 73 | kmeans_Bear |
| xgboost | 30 | 77 | 0.00 | 73 | kmeans_Bear |

### Prophet — độ dốc xu hướng cộng thêm theo giai đoạn (so với Bull)

Hệ số của regressor *số phiên tích lũy ở giai đoạn R*, quy ra %/năm (252 phiên).

| giai đoạn | drift_%/năm |
|---|---|
| Bear | -52.56 |
| StrongBull | +2.78 |
| Volatile | -53.18 |

## 10. Dự đoán điểm trên Validation (2018–2019)

| model | horizon | MAE_base | MAE_kmeans | ΔMAE_% | MASE_base | MASE_kmeans | DA_base | DA_kmeans | DM_stat | p_value | kết_luận |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 1 | 6.0173 | 6.0200 | 0.0443 | 1.0118 | 1.0123 | 43.1862 | 42.9942 | 0.9399 | 0.3477 | Không khác biệt có ý nghĩa |
| lightgbm | 7 | 16.4370 | 16.4495 | 0.0759 | 0.9853 | 0.9860 | 58.0583 | 58.0583 | 0.4473 | 0.6549 | Không khác biệt có ý nghĩa |
| lightgbm | 30 | 39.8924 | 39.9125 | 0.0502 | 1.0502 | 1.0507 | 49.5935 | 49.5935 | 0.6245 | 0.5326 | Không khác biệt có ý nghĩa |
| lstm | 1 | 6.2836 | 6.2152 | -1.0886 | 1.0566 | 1.0451 | 43.7620 | 43.5701 | -4.6558 | 0.0000 | K-Means TỐT HƠN |
| lstm | 7 | 16.5424 | 16.6335 | 0.5507 | 0.9916 | 0.9970 | 58.8350 | 56.3107 | 0.5177 | 0.6049 | Không khác biệt có ý nghĩa |
| lstm | 30 | 38.1280 | 38.2537 | 0.3297 | 1.0037 | 1.0070 | 51.8293 | 51.2195 | 0.2917 | 0.7706 | Không khác biệt có ý nghĩa |
| prophet | 1 | 6.0281 | 6.0364 | 0.1369 | 1.0136 | 1.0150 | 44.1459 | 44.9136 | 0.2428 | 0.8083 | Không khác biệt có ý nghĩa |
| prophet | 7 | 17.1740 | 17.4519 | 1.6179 | 1.0294 | 1.0461 | 49.3204 | 51.0680 | 0.7574 | 0.4492 | Không khác biệt có ý nghĩa |
| prophet | 30 | 38.0595 | 42.5444 | 11.7842 | 1.0019 | 1.1200 | 50.4065 | 49.3902 | 1.0870 | 0.2776 | Không khác biệt có ý nghĩa |
| sarimax | 1 | 6.1374 | 6.0966 | -0.6649 | 1.0320 | 1.0251 | 42.9942 | 42.9942 | -1.7315 | 0.0840 | Không khác biệt có ý nghĩa |
| sarimax | 7 | 16.4744 | 16.6063 | 0.8008 | 0.9875 | 0.9954 | 57.6699 | 57.0874 | 0.6194 | 0.5359 | Không khác biệt có ý nghĩa |
| sarimax | 30 | 39.8450 | 41.1796 | 3.3495 | 1.0489 | 1.0840 | 49.5935 | 51.0163 | 0.6706 | 0.5028 | Không khác biệt có ý nghĩa |
| xgboost | 1 | 6.0226 | 6.0200 | -0.0426 | 1.0127 | 1.0123 | 42.9942 | 42.9942 | -0.8864 | 0.3758 | Không khác biệt có ý nghĩa |
| xgboost | 7 | 16.4466 | 16.4467 | 0.0008 | 0.9858 | 0.9859 | 58.0583 | 58.0583 | 0.1844 | 0.8538 | Không khác biệt có ý nghĩa |
| xgboost | 30 | 39.8731 | 39.8640 | -0.0227 | 1.0497 | 1.0494 | 49.5935 | 49.5935 | -0.9157 | 0.3603 | Không khác biệt có ý nghĩa |

| model | branch | horizon | MAE | RMSE | MAPE | R2 | MASE | DA | n |
|---|---|---|---|---|---|---|---|---|---|
| lightgbm | Không phân lớp | 1 | 6.0173 | 8.9301 | 0.4491 | 0.9918 | 1.0118 | 43.1862 | 521 |
| lightgbm | Có phân lớp K-Means | 1 | 6.0200 | 8.9294 | 0.4494 | 0.9918 | 1.0123 | 42.9942 | 521 |
| lstm | Không phân lớp | 1 | 6.2836 | 9.0681 | 0.4693 | 0.9915 | 1.0566 | 43.7620 | 521 |
| lstm | Có phân lớp K-Means | 1 | 6.2152 | 9.0369 | 0.4640 | 0.9916 | 1.0451 | 43.5701 | 521 |
| naive | Naive (giá t+h = giá t) | 1 | 5.9470 | 8.9458 | 0.4438 | 0.9917 | 1.0000 |  | 521 |
| naive | Naive (giá t+h = giá t) | 1 | 5.9470 | 8.9458 | 0.4438 | 0.9917 | 1.0000 |  | 521 |
| naive | Naive (giá t+h = giá t) | 1 | 5.9470 | 8.9458 | 0.4438 | 0.9917 | 1.0000 |  | 521 |
| naive | Naive (giá t+h = giá t) | 1 | 5.9470 | 8.9458 | 0.4438 | 0.9917 | 1.0000 |  | 521 |
| naive | Naive (giá t+h = giá t) | 1 | 5.9470 | 8.9458 | 0.4438 | 0.9917 | 1.0000 |  | 521 |
| prophet | Không phân lớp | 1 | 6.0281 | 8.9984 | 0.4500 | 0.9916 | 1.0136 | 44.1459 | 521 |
| prophet | Có phân lớp K-Means | 1 | 6.0364 | 8.9863 | 0.4505 | 0.9917 | 1.0150 | 44.9136 | 521 |
| sarimax | Không phân lớp | 1 | 6.1374 | 8.9896 | 0.4576 | 0.9916 | 1.0320 | 42.9942 | 521 |
| sarimax | Có phân lớp K-Means | 1 | 6.0966 | 8.9685 | 0.4549 | 0.9917 | 1.0251 | 42.9942 | 521 |
| xgboost | Không phân lớp | 1 | 6.0226 | 8.9365 | 0.4496 | 0.9917 | 1.0127 | 42.9942 | 521 |
| xgboost | Có phân lớp K-Means | 1 | 6.0200 | 8.9316 | 0.4494 | 0.9918 | 1.0123 | 42.9942 | 521 |
| lightgbm | Không phân lớp | 7 | 16.4370 | 21.9979 | 1.2305 | 0.9505 | 0.9853 | 58.0583 | 515 |
| lightgbm | Có phân lớp K-Means | 7 | 16.4495 | 22.0010 | 1.2312 | 0.9505 | 0.9860 | 58.0583 | 515 |
| lstm | Không phân lớp | 7 | 16.5424 | 22.0423 | 1.2368 | 0.9503 | 0.9916 | 58.8350 | 515 |
| lstm | Có phân lớp K-Means | 7 | 16.6335 | 22.1296 | 1.2438 | 0.9500 | 0.9970 | 56.3107 | 515 |
| naive | Naive (giá t+h = giá t) | 7 | 16.6827 | 22.1328 | 1.2450 | 0.9499 | 1.0000 |  | 515 |
| naive | Naive (giá t+h = giá t) | 7 | 16.6827 | 22.1328 | 1.2450 | 0.9499 | 1.0000 |  | 515 |
| naive | Naive (giá t+h = giá t) | 7 | 16.6827 | 22.1328 | 1.2450 | 0.9499 | 1.0000 |  | 515 |
| naive | Naive (giá t+h = giá t) | 7 | 16.6827 | 22.1328 | 1.2450 | 0.9499 | 1.0000 |  | 515 |
| naive | Naive (giá t+h = giá t) | 7 | 16.6827 | 22.1328 | 1.2450 | 0.9499 | 1.0000 |  | 515 |
| prophet | Không phân lớp | 7 | 17.1740 | 22.8708 | 1.2821 | 0.9465 | 1.0294 | 49.3204 | 515 |
| prophet | Có phân lớp K-Means | 7 | 17.4519 | 23.0193 | 1.3041 | 0.9458 | 1.0461 | 51.0680 | 515 |
| sarimax | Không phân lớp | 7 | 16.4744 | 22.0058 | 1.2322 | 0.9505 | 0.9875 | 57.6699 | 515 |
| sarimax | Có phân lớp K-Means | 7 | 16.6063 | 22.0958 | 1.2421 | 0.9501 | 0.9954 | 57.0874 | 515 |
| xgboost | Không phân lớp | 7 | 16.4466 | 22.0030 | 1.2305 | 0.9505 | 0.9858 | 58.0583 | 515 |
| xgboost | Có phân lớp K-Means | 7 | 16.4467 | 22.0033 | 1.2305 | 0.9505 | 0.9859 | 58.0583 | 515 |
| lightgbm | Không phân lớp | 30 | 39.8924 | 48.1895 | 2.9782 | 0.7731 | 1.0502 | 49.5935 | 492 |
| lightgbm | Có phân lớp K-Means | 30 | 39.9125 | 48.2068 | 2.9796 | 0.7729 | 1.0507 | 49.5935 | 492 |
| lstm | Không phân lớp | 30 | 38.1280 | 48.2513 | 2.8389 | 0.7725 | 1.0037 | 51.8293 | 492 |
| lstm | Có phân lớp K-Means | 30 | 38.2537 | 48.2399 | 2.8463 | 0.7726 | 1.0070 | 51.2195 | 492 |
| naive | Naive (giá t+h = giá t) | 30 | 37.9870 | 48.6092 | 2.8204 | 0.7691 | 1.0000 |  | 492 |
| naive | Naive (giá t+h = giá t) | 30 | 37.9870 | 48.6092 | 2.8204 | 0.7691 | 1.0000 |  | 492 |
| naive | Naive (giá t+h = giá t) | 30 | 37.9870 | 48.6092 | 2.8204 | 0.7691 | 1.0000 |  | 492 |
| naive | Naive (giá t+h = giá t) | 30 | 37.9870 | 48.6092 | 2.8204 | 0.7691 | 1.0000 |  | 492 |
| naive | Naive (giá t+h = giá t) | 30 | 37.9870 | 48.6092 | 2.8204 | 0.7691 | 1.0000 |  | 492 |
| prophet | Không phân lớp | 30 | 38.0595 | 50.3439 | 2.8266 | 0.7524 | 1.0019 | 50.4065 | 492 |
| prophet | Có phân lớp K-Means | 30 | 42.5444 | 54.0228 | 3.1430 | 0.7148 | 1.1200 | 49.3902 | 492 |
| sarimax | Không phân lớp | 30 | 39.8450 | 48.1668 | 2.9743 | 0.7733 | 1.0489 | 49.5935 | 492 |
| sarimax | Có phân lớp K-Means | 30 | 41.1796 | 49.0371 | 3.0845 | 0.7650 | 1.0840 | 51.0163 | 492 |
| xgboost | Không phân lớp | 30 | 39.8731 | 48.1846 | 2.9767 | 0.7731 | 1.0497 | 49.5935 | 492 |
| xgboost | Có phân lớp K-Means | 30 | 39.8640 | 48.1809 | 2.9761 | 0.7732 | 1.0494 | 49.5935 | 492 |

## 11. Ghi chú khi đọc kết quả

- R² trên giá luôn cao vì giá hôm nay đã giải thích gần hết giá ngày mai; hãy so MASE và DA với naive.
- Dự đoán giá vàng ngắn hạn gần như bước ngẫu nhiên: MASE quanh 1 và DA quanh 50% là bình thường. Điểm cần đọc là **chênh lệch giữa 2 nhánh** và **kiểm định DM**.
- Val không có giai đoạn Volatile (xem `results/kmeans/result_k_mean.md`), nên Test là căn cứ chính.
- 2 nhánh dùng chung tham số nên chênh lệch không còn lẫn nhiễu do tuning. Một kết quả DM có ý nghĩa chỉ nên quy cho K-Means khi model thực sự dùng feature giai đoạn (mục 2, mục 9).
- Kiểm định trên 15 cặp (model × h): với α = 0.05, kỳ vọng khoảng 0.75 kết quả 'có ý nghĩa' chỉ do ngẫu nhiên.
