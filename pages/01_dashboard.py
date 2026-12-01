import streamlit as st

from components import charts, loaders
from components.metric_cards import callout, kpi_row, page_header, regime_badge
from source.services.constants import COLORS, MODEL_NAMES, REGIME_LABELS, REGIMES

page_header(
    "Phân lớp giai đoạn thị trường trước khi dự báo có giúp ích không?",
    "So sánh hai nhánh của cùng một mô hình: có và không gắn nhãn giai đoạn K-Means trước khi dự đoán giá vàng.",
    "Tổng quan",
)

data = loaders.base_dataset()
if data.empty:
    st.error("Chưa có `dataset/processed_v3/base_dataset.csv`. Chạy `python -m source.run_pipeline`.")
    st.stop()

regimes = loaders.regime_history()
last = data.iloc[-1]
prev_month = data.iloc[-22]
current_regime = regimes["market_phase"].iloc[-1] if not regimes.empty else None
cmp = loaders.forecast_summary("comparison")
cal = loaders.forecast_summary("calibration")
cal_sum = loaders.forecast_summary("calibration_summary")
models = loaders.available_models()

kpi_row([
    ("Giá vàng gần nhất (USD/oz)", f"{last['Gold Price']:,.1f}",
     f"{(last['Gold Price'] / prev_month['Gold Price'] - 1) * 100:+.2f}% / 1 tháng", f"Phiên {last['Date']:%d/%m/%Y}"),
    ("Số phiên giao dịch", f"{len(data):,}", None, f"{data['Date'].min():%Y} – {data['Date'].max():%Y}"),
    ("Mô hình", len(models), None, ", ".join(MODEL_NAMES.get(m, m) for m in models)),
    ("Khoảng dự đoán", "1 · 7 · 30", None, "Số phiên giao dịch phía trước"),
])

st.markdown("")
left, right = st.columns([2.3, 1])
with left:
    with st.container(border=True):
        st.markdown("##### Giá vàng theo giai đoạn thị trường")
        charts.show(charts.price_by_regime(regimes), key="dash_price")
with right:
    with st.container(border=True):
        st.markdown("##### Giai đoạn hiện tại")
        st.markdown(regime_badge(current_regime), unsafe_allow_html=True)
        if current_regime:
            run = (regimes["market_phase"] != regimes["market_phase"].shift()).cumsum()
            days = int((run == run.iloc[-1]).sum())
            st.caption(f"Đã kéo dài {days} phiên · tính đến {regimes['Date'].iloc[-1]:%d/%m/%Y}")
        st.markdown("##### Phân bố giai đoạn (toàn bộ lịch sử)")
        charts.show(charts.regime_share(regimes), key="dash_share")

st.markdown("### Kết quả chính · Test 2020–2022")
if cmp.empty:
    st.info("Chưa có báo cáo so sánh. Chạy `python -m source.model.report_forecast`.")
    st.stop()

sig = cmp["p_value"] < 0.05
better, worse, n = int((sig & (cmp["DM_stat"] < 0)).sum()), int((sig & (cmp["DM_stat"] > 0)).sum()), len(cmp)

c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("##### 1 · Dự đoán giá: K-Means không giúp")
    callout(
        f"Kiểm định Diebold-Mariano trên {n} cấu hình (model × h): K-Means tốt hơn có ý nghĩa ở <b>{better}</b>, "
        f"kém hơn ở <b>{worse}</b>. Nhãn giai đoạn được tạo từ xu hướng 60 phiên và biến động 20 phiên — "
        "những thông tin model đã có — nên không cho biết thêm về <b>hướng</b> đi của giá.",
        "info",
    )
    mase = (cmp.groupby("model")[["MASE_base", "MASE_kmeans"]].mean().reset_index()
            .assign(tên=lambda d: d["model"].map(lambda m: MODEL_NAMES.get(m, m))))
    fig = charts.grouped_bars(mase, "tên", {"MASE_base": ("Không phân lớp", COLORS["base"]),
                                            "MASE_kmeans": ("Có phân lớp", COLORS["kmeans"])},
                              height=300, yaxis_title="MASE trung bình 3 khoảng")
    charts.nominal_line(fig, 1, "Naive (giá t+h = giá t)")
    lo = min(0.95, mase[["MASE_base", "MASE_kmeans"]].min().min() - 0.02)
    fig.update_yaxes(range=[lo, max(1.05, mase[["MASE_base", "MASE_kmeans"]].max().max() + 0.02)])
    charts.show(fig, key="dash_mase")
    st.caption("Dưới đường naive (giá t+h = giá t) mới là tốt hơn dự đoán ngây thơ.")

with c2, st.container(border=True):
    st.markdown("##### 2 · Độ tin cậy theo giai đoạn: K-Means có ích")
    if cal.empty or cal_sum.empty:
        st.info("Chưa có phân tích hiệu chỉnh theo giai đoạn. Chạy `python -m source.model.report_forecast`.")
    else:
        n_b = int(cal_sum["số_lệch_có_ý_nghĩa_base"].sum())
        n_k = int(cal_sum["số_lệch_có_ý_nghĩa_kmeans"].sum())
        r95 = cal_sum[cal_sum["level_%"] == 95].iloc[0]
        callout(
            f"Khoảng dự đoán bị lệch có ý nghĩa thống kê trong một giai đoạn: <b>{n_b}</b> cấu hình khi không phân lớp, "
            f"<b>{n_k}</b> khi có phân lớp. Ở giai đoạn <b>Biến động mạnh</b>, khoảng 95% chỉ chứa giá thật "
            f"<b>{r95['coverage_Volatile_base']:.0f}%</b> số lần nếu không phân lớp, so với "
            f"<b>{r95['coverage_Volatile_kmeans']:.0f}%</b> khi có K-Means (Wilcoxon p = {r95['Wilcoxon_p']:.1g}).",
            "good",
        )
        lvl = st.segmented_control("Mức tin cậy", [95, 80], default=95, key="dash_lvl", required=True,
                                   format_func=lambda x: f"Khoảng {x}%")
        g = cal[cal["level_%"] == lvl]
        cov = (g.pivot_table(index="regime", columns="branch", values="coverage_%", observed=True)
               .reindex(REGIMES).reset_index())
        cov["nhãn"] = cov["regime"].map(REGIME_LABELS)
        fig = charts.grouped_bars(cov, "nhãn", {"base": ("Không phân lớp", COLORS["base"]),
                                                "kmeans": ("Có phân lớp", COLORS["kmeans"])},
                                  height=255, yaxis_title="Coverage thực tế (%)")
        charts.nominal_line(fig, lvl, f"Mức danh nghĩa {lvl}%")
        fig.update_yaxes(range=[50, 102])
        charts.show(fig, key="dash_cov")
        st.caption("Trung bình 5 model × 3 khoảng h. Cột càng sát đường chấm càng đáng tin.")

st.divider()
cols = st.columns(4)
links = [
    ("pages/06_forecast.py", "Dự đoán giá vàng", "Chọn nhánh, mô hình, h rồi chạy dự đoán."),
    ("pages/05_market_regime.py", "Giai đoạn thị trường", "Chất lượng cụm K-Means và thống kê từng giai đoạn."),
    ("pages/08_model_comparison.py", "So sánh có / không phân lớp", "Kiểm định DM, độ tin cậy theo giai đoạn."),
    ("pages/09_reports.py", "Báo cáo", "Đọc và tải báo cáo sinh từ pipeline."),
]
for col, (page, label, desc) in zip(cols, links):
    with col:
        st.page_link(page, label=label, icon=":material/arrow_forward:")
        st.caption(desc)
