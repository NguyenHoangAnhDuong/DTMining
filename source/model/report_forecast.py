"""
Báo cáo so sánh: dự đoán CÓ phân lớp K-Means vs KHÔNG phân lớp (cho mọi model đã train).

Chạy từ thư mục gốc dự án (DTMining/), sau khi train model:
    python -m source.model.report_forecast

Đọc   : results/forecasting/<model>/{metrics,predictions,feature_importance}.csv
Output: results/forecasting/result_forecast.md
        results/forecasting/result_forecast_comparison.csv
        results/forecasting/result_forecast_by_regime.csv
        results/forecasting/figures/*.png
"""
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from source.model.common.data import REGIME_FEATURES
from source.model.common.intervals import LEVELS, apply_widths, fit_widths, interval_scores, winkler
from source.model.common.metrics import diebold_mariano, dm_on_losses, metrics_by_group
from source.preprocessing_v3.config import BRANCHES, FORECAST_RESULTS, HORIZONS, ROOT_DIR
from source.preprocessing_v3.step08_clustering import REGIME_LABELS_VI, REGIMES

logger = logging.getLogger(__name__)

FIG_DIR = FORECAST_RESULTS / "figures"
COLORS  = {"naive": "#9aa5b1", "base": "#1f77b4", "kmeans": "#ff7f0e"}
LABELS  = {"naive": "Naive (giá t+h = giá t)", **BRANCHES}
ALPHA   = 0.05


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep  = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _load():
    metrics, preds, imps = [], [], []
    for d in sorted(p for p in FORECAST_RESULTS.iterdir() if p.is_dir() and (p / "metrics.csv").exists()):
        metrics.append(pd.read_csv(d / "metrics.csv"))
        preds.append(pd.read_csv(d / "predictions.csv", parse_dates=["Date"]))
        if (d / "feature_importance.csv").exists():
            imps.append(pd.read_csv(d / "feature_importance.csv"))
    if not metrics:
        raise FileNotFoundError(f"Chưa có kết quả model nào trong {FORECAST_RESULTS}")
    return (pd.concat(metrics, ignore_index=True), pd.concat(preds, ignore_index=True),
            pd.concat(imps, ignore_index=True) if imps else pd.DataFrame())


# ── phân tích ──────────────────────────────────────────────────────────────
def comparison(metrics: pd.DataFrame, preds: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for (model, h), g in preds[preds["split"] == split].groupby(["model", "horizon"]):
        b = g[g["branch"] == "base"].set_index("Date")
        k = g[g["branch"] == "kmeans"].set_index("Date")
        idx = b.index.intersection(k.index)
        e_b = (b.loc[idx, "y_true"] - b.loc[idx, "y_pred"]).to_numpy()
        e_k = (k.loc[idx, "y_true"] - k.loc[idx, "y_pred"]).to_numpy()
        stat, p = diebold_mariano(e_k, e_b, int(h))
        m = metrics[(metrics["model"] == model) & (metrics["horizon"] == h) & (metrics["split"] == split)]
        mb, mk = m[m["branch"] == "base"].iloc[0], m[m["branch"] == "kmeans"].iloc[0]
        delta = 100 * (mk["MAE"] - mb["MAE"]) / mb["MAE"]
        if p < ALPHA:
            verdict = "K-Means TỐT HƠN" if stat < 0 else "K-Means KÉM HƠN"
        else:
            verdict = "Không khác biệt có ý nghĩa"
        rows.append({"model": model, "horizon": int(h),
                     "MAE_base": mb["MAE"], "MAE_kmeans": mk["MAE"], "ΔMAE_%": delta,
                     "MASE_base": mb["MASE"], "MASE_kmeans": mk["MASE"],
                     "DA_base": mb["DA"], "DA_kmeans": mk["DA"],
                     "DM_stat": stat, "p_value": p, "kết_luận": verdict})
    return pd.DataFrame(rows)


def by_regime(preds: pd.DataFrame) -> pd.DataFrame:
    test = preds[(preds["split"] == "test") & preds["branch"].isin(["base", "kmeans"])]
    rows = []
    for (model, h, branch), g in test.groupby(["model", "horizon", "branch"]):
        t = metrics_by_group(g, "regime_label").assign(model=model, horizon=h, branch=branch)
        rows.append(t)
    df = pd.concat(rows)
    wide = df.pivot_table(index=["model", "horizon", "regime_label"], columns="branch",
                          values=["MAE", "n"]).reset_index()
    wide.columns = ["model", "horizon", "regime", "MAE_base", "MAE_kmeans", "n", "_n2"]
    wide = wide.drop(columns="_n2")
    wide["ΔMAE_%"] = 100 * (wide["MAE_kmeans"] - wide["MAE_base"]) / wide["MAE_base"]
    wide["nhãn"] = wide["regime"].map(REGIME_LABELS_VI)
    wide["regime"] = pd.Categorical(wide["regime"], REGIMES, ordered=True)
    wide = wide.sort_values(["model", "horizon", "regime"])
    return wide[["model", "horizon", "regime", "nhãn", "n", "MAE_base", "MAE_kmeans", "ΔMAE_%"]]


def interval_analysis(preds: pd.DataFrame):
    """Khoảng dự đoán trên Test: base (độ rộng chung) vs kmeans (độ rộng theo giai đoạn)."""
    summary, per_regime, curves = [], [], {}
    for (model, h), g in preds.groupby(["model", "horizon"]):
        winklers = {}
        for branch in ("base", "kmeans"):
            gb   = g[g["branch"] == branch]
            cal  = gb[gb["split"] == "cv"]
            test = gb[gb["split"] == "test"].sort_values("Date").reset_index(drop=True)
            widths = fit_widths(cal, conditional=(branch == "kmeans"))
            for lv in LEVELS:
                lo, hi = apply_widths(test, widths, lv)
                summary.append({"model": model, "horizon": int(h), "level_%": int(lv * 100),
                                "branch": branch, "n_cal": len(cal),
                                **interval_scores(test["y_true"], lo, hi, lv)})
                winklers[(branch, lv)] = winkler(test["y_true"], lo, hi, lv)
                curves[(model, int(h), branch, lv)] = (test, lo, hi)
                for r, idx in test.groupby("regime_label").groups.items():
                    per_regime.append({"model": model, "horizon": int(h), "level_%": int(lv * 100),
                                       "branch": branch, "regime": r, "n": len(idx),
                                       **interval_scores(test.loc[idx, "y_true"], lo[idx], hi[idx], lv)})
        for lv in LEVELS:
            stat, p = dm_on_losses(winklers[("kmeans", lv)], winklers[("base", lv)], int(h))
            for row in summary:
                if (row["model"], row["horizon"], row["level_%"]) == (model, int(h), int(lv * 100)):
                    row["DM_winkler"], row["p_value"] = stat, p

    summ = pd.DataFrame(summary)
    wide = summ.pivot_table(index=["model", "horizon", "level_%"], columns="branch",
                            values=["coverage_%", "width_usd", "winkler"]).reset_index()
    wide.columns = [f"{a}_{b}" if b else a for a, b in wide.columns]
    tests = summ.drop_duplicates(["model", "horizon", "level_%"])[["model", "horizon", "level_%", "DM_winkler", "p_value"]]
    wide = wide.merge(tests, on=["model", "horizon", "level_%"])
    wide["Δwinkler_%"] = 100 * (wide["winkler_kmeans"] - wide["winkler_base"]) / wide["winkler_base"]
    wide["kết_luận"] = np.where(wide["p_value"] < ALPHA,
                                np.where(wide["DM_winkler"] < 0, "K-Means TỐT HƠN", "K-Means KÉM HƠN"),
                                "Không khác biệt có ý nghĩa")
    cols = ["model", "horizon", "level_%", "coverage_%_base", "coverage_%_kmeans", "width_usd_base",
            "width_usd_kmeans", "winkler_base", "winkler_kmeans", "Δwinkler_%", "DM_winkler", "p_value", "kết_luận"]

    reg = pd.DataFrame(per_regime)
    reg_w = reg.pivot_table(index=["model", "horizon", "level_%", "regime", "n"], columns="branch",
                            values=["coverage_%", "width_usd"]).reset_index()
    reg_w.columns = [f"{a}_{b}" if b else a for a, b in reg_w.columns]
    reg_w["regime"] = pd.Categorical(reg_w["regime"], REGIMES, ordered=True)
    reg_w = reg_w.sort_values(["model", "horizon", "level_%", "regime"])
    return wide[cols], reg_w, curves


MODEL_INFO = {
    "xgboost":  ("Cây gradient boosting (bảng)", "lag/rolling của return, MA gap, sự kiện, lịch",
                 "thêm cột nhãn giai đoạn (one-hot + regime_id)"),
    "lightgbm": ("Cây gradient boosting (bảng, mọc theo lá)", "dùng chung feature với XGBoost",
                 "thêm cột nhãn giai đoạn (one-hot + regime_id)"),
    "sarimax":  ("Thống kê, không gian trạng thái", "ARMA trên log-return ngày + exog trễ 1 phiên, mùa vụ tuần (s=5)",
                 "dummy giai đoạn làm exog → drift riêng mỗi giai đoạn"),
    "prophet":  ("Phân rã xu hướng + mùa vụ", "log-giá, xu hướng từng đoạn, mùa vụ năm/tuần; refit cuốn chiếu mỗi tháng",
                 "số phiên tích lũy ở mỗi giai đoạn → độ dốc xu hướng theo giai đoạn"),
    "lstm":     ("Mạng nơ-ron hồi quy", "cửa sổ chuỗi feature từng bước đã chuẩn hóa; trung bình 3 seed",
                 "one-hot giai đoạn ở mọi bước thời gian của cửa sổ"),
}


def model_table(models: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"model": m, "loại": MODEL_INFO.get(m, ("", "", ""))[0],
                          "đầu vào": MODEL_INFO.get(m, ("", "", ""))[1],
                          "nhánh kmeans": MODEL_INFO.get(m, ("", "", ""))[2]} for m in models])


def cross_model(metrics: pd.DataFrame) -> pd.DataFrame:
    """Bảng MASE Test: hàng = model × nhánh, cột = h; thêm hàng naive."""
    t = metrics[metrics["split"] == "test"].copy()
    t["cấu hình"] = np.where(t["branch"] == "naive", "naive", t["model"] + " · " + t["branch"])
    wide = t.drop_duplicates(["cấu hình", "horizon"]).pivot(index="cấu hình", columns="horizon", values="MASE")
    wide.columns = [f"MASE h={h}" for h in wide.columns]
    wide["MASE TB"] = wide.mean(axis=1)
    return wide.sort_values("MASE TB").reset_index()


def _is_regime_feature(f: str) -> bool:
    return f in REGIME_FEATURES or f.startswith("regime_days_")


def calibration_analysis(curves: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hiệu chỉnh CÓ ĐIỀU KIỆN theo giai đoạn: trong từng giai đoạn, khoảng p% có thực sự chứa giá thật p% số lần?
    Kiểm định nhị thức coverage = mức danh nghĩa; sai số h bước chồng lấn nên dùng cỡ mẫu hiệu dụng n/h (thận trọng).
    So sánh 2 nhánh: Wilcoxon cặp trên |lệch coverage| ghép theo (model, h, giai đoạn).
    """
    rows = []
    for (model, h, branch, lv), (test, lo, hi) in curves.items():
        hit = ((test["y_true"] >= lo) & (test["y_true"] <= hi)).to_numpy()
        for r, idx in test.groupby("regime_label").groups.items():
            idx = np.asarray(idx)
            n, cov = len(idx), float(hit[idx].mean())
            n_eff = max(1, int(round(n / h)))
            rows.append({"model": model, "horizon": h, "level_%": int(lv * 100), "branch": branch, "regime": r,
                         "n": n, "n_eff": n_eff, "coverage_%": cov * 100, "lệch_%": cov * 100 - lv * 100,
                         "p_binom": binomtest(int(round(cov * n_eff)), n_eff, lv).pvalue})
    det = pd.DataFrame(rows)
    det["lệch_có_ý_nghĩa"] = det["p_binom"] < ALPHA
    det["regime"] = pd.Categorical(det["regime"], REGIMES, ordered=True)
    det = det.sort_values(["level_%", "model", "horizon", "regime", "branch"]).reset_index(drop=True)

    summ = []
    for lv, g in det.groupby("level_%"):
        w = g.pivot_table(index=["model", "horizon", "regime"], columns="branch", values="lệch_%", observed=True).dropna()
        stat = wilcoxon(w["kmeans"].abs(), w["base"].abs(), alternative="less")
        row = {"level_%": lv, "n_cấu_hình": len(w)}
        for b in ("base", "kmeans"):
            gb = g[g["branch"] == b]
            row[f"lệch_TB_{b}"] = gb["lệch_%"].abs().mean()
            row[f"lệch_max_{b}"] = gb["lệch_%"].abs().max()
            row[f"số_lệch_có_ý_nghĩa_{b}"] = int(gb["lệch_có_ý_nghĩa"].sum())
            vol = gb[gb["regime"] == "Volatile"]["coverage_%"]
            row[f"coverage_Volatile_{b}"] = vol.mean() if len(vol) else np.nan
        row["Wilcoxon_p"] = float(stat.pvalue)
        summ.append(row)
    return det, pd.DataFrame(summ)


def regime_importance(imps: pd.DataFrame) -> pd.DataFrame:
    if imps.empty:
        return pd.DataFrame()
    rows = []
    for (model, h), g in imps[imps["branch"] == "kmeans"].groupby(["model", "horizon"]):
        if g["feature"].map(_is_regime_feature).all():
            continue   # model chỉ báo cáo hệ số giai đoạn (Prophet) → tỷ trọng luôn 100%, không có ý nghĩa
        g = g.sort_values("importance_gain", ascending=False).reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        share = g["importance_gain"] / g["importance_gain"].sum() * 100
        reg = g[g["feature"].map(_is_regime_feature)]
        rows.append({"model": model, "horizon": h, "n_features": len(g),
                     "tổng_gain_regime_%": float(share[reg.index].sum()),
                     "rank_tốt_nhất": int(reg["rank"].min()) if len(reg) else np.nan,
                     "feature_regime_mạnh_nhất": reg.iloc[0]["feature"] if len(reg) else ""})
    return pd.DataFrame(rows)


def _regime_usage(model: str, reg_imp: pd.DataFrame) -> str:
    if not reg_imp.empty and model in set(reg_imp["model"]):
        return f"{reg_imp.loc[reg_imp['model'] == model, 'tổng_gain_regime_%'].mean():.1f}%"
    return {"prophet": "drift theo giai đoạn", "lstm": "không đo được"}.get(model, "")


def model_summary(metrics, cmp_test, int_tbl, reg_imp, models) -> pd.DataFrame:
    test = metrics[metrics["split"] == "test"]
    rows = []
    for m in models:
        c, i = cmp_test[cmp_test["model"] == m], int_tbl[int_tbl["model"] == m]
        mase = {b: test[(test["model"] == m) & (test["branch"] == b)]["MASE"].mean() for b in ("base", "kmeans")}
        rows.append({
            "model": m, "MASE_TB_base": mase["base"], "MASE_TB_kmeans": mase["kmeans"],
            "ΔMAE_TB_%": c["ΔMAE_%"].mean(),
            "DM: kmeans tốt hơn": f"{(c['kết_luận'] == 'K-Means TỐT HƠN').sum()}/{len(c)}",
            "DM: kmeans kém hơn": f"{(c['kết_luận'] == 'K-Means KÉM HƠN').sum()}/{len(c)}",
            "ΔWinkler_TB_%": i["Δwinkler_%"].mean(),
            "dùng giai đoạn": _regime_usage(m, reg_imp),
        })
    return pd.DataFrame(rows)


def conclusion_lines(metrics, cmp_test, summ, cal_summ) -> list[str]:
    out = []
    cm = cross_model(metrics)
    cm = cm[cm["cấu hình"] != "naive"]
    best, worst = cm.iloc[0], cm.iloc[-1]
    n_below = int((cm["MASE TB"] < 1).sum())
    out.append(f"Cấu hình tốt nhất theo MASE trung bình 3 khoảng: **{best['cấu hình']}** (MASE {best['MASE TB']:.4f}); "
               f"{n_below}/{len(cm)} cấu hình có MASE trung bình < 1. Không model nào vượt naive rõ rệt, "
               "phù hợp với giả thuyết giá vàng ngắn hạn gần như bước ngẫu nhiên.")
    out.append(f"Kém nhất: **{worst['cấu hình']}** (MASE {worst['MASE TB']:.4f}).")
    flagged = False
    for _, r in cmp_test[cmp_test["kết_luận"] != "Không khác biệt có ý nghĩa"].iterrows():
        usage = summ.loc[summ["model"] == r["model"], "dùng giai đoạn"].iloc[0]
        txt = (f"{r['model']} h={int(r['horizon'])}: {r['kết_luận'].lower()} có ý nghĩa "
               f"(ΔMAE {r['ΔMAE_%']:+.2f}%, p = {r['p_value']:.4f}).")
        if usage.endswith("%") and float(usage[:-1]) < 1:
            flagged = True
            txt += (f" **Lưu ý:** feature giai đoạn chỉ chiếm {usage} importance trong nhánh kmeans, nên khác biệt "
                    "nhiều khả năng là nhiễu ngẫu nhiên (bốc mẫu/cột), không phải từ thông tin phân lớp.")
        out.append(txt)
    out.append("Vì sao dự đoán điểm không cải thiện: nhãn K-Means là hàm của xu hướng 60 phiên và biến động 20 phiên — "
               "những đại lượng model đã có sẵn trong feature (vd. `gold_lr_mean60`, `gold_lr_std20`), nên nhãn không "
               "mang thêm thông tin về HƯỚNG giá. Thông tin nó nén lại là về MỨC RỦI RO.")
    better = summ[summ["ΔWinkler_TB_%"] < 0]["model"].tolist()
    out.append(f"Khoảng dự đoán theo giai đoạn giảm Winkler trung bình ở {len(better)}/{len(summ)} model "
               f"({', '.join(better)}); Winkler gộp mọi ngày nên chênh lệch nhỏ (ngày Volatile chỉ chiếm ít).")
    cal_txt = ""
    if not cal_summ.empty:
        parts = []
        for _, r in cal_summ.iterrows():
            parts.append(f"khoảng {int(r['level_%'])}%: lệch coverage TB theo giai đoạn {r['lệch_TB_base']:.1f} → "
                         f"{r['lệch_TB_kmeans']:.1f} điểm %, số cấu hình lệch có ý nghĩa {int(r['số_lệch_có_ý_nghĩa_base'])}"
                         f" → {int(r['số_lệch_có_ý_nghĩa_kmeans'])}/{int(r['n_cấu_hình'])}, coverage ở Volatile "
                         f"{r['coverage_Volatile_base']:.1f}% → {r['coverage_Volatile_kmeans']:.1f}% "
                         f"(Wilcoxon p = {r['Wilcoxon_p']:.2g})")
        out.append("**Hiệu chỉnh theo giai đoạn (mục 6) — nơi K-Means thực sự có ích:** " + "; ".join(parts) + ".")
        n_b = int(cal_summ["số_lệch_có_ý_nghĩa_base"].sum())
        n_k = int(cal_summ["số_lệch_có_ý_nghĩa_kmeans"].sum())
        cal_txt = (f" Ngược lại, K-Means **giúp khoảng dự đoán đáng tin cậy trong từng giai đoạn**: không phân lớp thì "
                   f"khoảng bị lệch có ý nghĩa thống kê ở {n_b} cấu hình (chủ yếu giai đoạn biến động mạnh — đúng lúc "
                   f"rủi ro cao nhất), có phân lớp còn {n_k}.")
    out.append("**Kết luận chung:** trên Test 2020–2022, phân lớp K-Means trước khi dự đoán **không cải thiện có ý nghĩa "
               "dự đoán giá** (hướng đi của giá)" + (" khi xét đúng nguồn gốc khác biệt" if flagged else "") + "." + cal_txt)
    return out


def prophet_drift(imps: pd.DataFrame) -> pd.DataFrame:
    if imps.empty or "drift_per_day" not in imps:
        return pd.DataFrame()
    d = imps[(imps["model"] == "prophet") & imps["drift_per_day"].notna()].drop_duplicates("feature")
    return pd.DataFrame({"giai đoạn": d["feature"].str.removeprefix("regime_days_").to_numpy(),
                         "drift_%/năm": (pd.to_numeric(d["drift_per_day"]) * 252 * 100).to_numpy()})


def drift_note(drift: pd.DataFrame) -> list[str]:
    if drift.empty:
        return []
    big = drift[drift["drift_%/năm"].abs() >= 20]
    if big.empty:
        return []
    parts = ", ".join(f"{r['giai đoạn']} {r['drift_%/năm']:+.0f}%/năm" for _, r in big.iterrows())
    return [f"Prophet nhánh kmeans học drift theo giai đoạn rất lớn ({parts}) và giữ nguyên khi dự đoán xa, "
            "nên sai số tăng mạnh theo h — lý do nhánh kmeans của Prophet kém nhất."]


# ── hình ───────────────────────────────────────────────────────────────────
def fig_all_models(metrics: pd.DataFrame):
    """MASE trên Test của mọi model × nhánh, mỗi khoảng dự đoán một ô."""
    test = metrics[(metrics["split"] == "test") & (metrics["branch"] != "naive")]
    models = sorted(test["model"].unique())
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(16, 4.8), sharey=True)
    x = np.arange(len(models))
    for ax, h in zip(axes, HORIZONS):
        g = test[test["horizon"] == h]
        for j, br in enumerate(["base", "kmeans"]):
            vals = [g[(g["model"] == m) & (g["branch"] == br)]["MASE"].mean() for m in models]
            ax.bar(x + (j - .5) * .38, vals, .38, color=COLORS[br], label=LABELS[br])
        ax.axhline(1, color="black", ls="--", lw=.8)
        ax.set_xticks(x, [m.upper() for m in models], fontsize=8)
        ax.set_title(f"h = {h}"); ax.grid(alpha=.3, axis="y")
    axes[0].set_ylim(max(0, test["MASE"].min() - .05), test["MASE"].max() + .03)
    axes[0].set_ylabel("MASE (< 1 là tốt hơn naive, đường đứt)"); axes[0].legend(fontsize=8)
    fig.suptitle("So sánh mọi model — MASE trên Test (2020–2022)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "all_models_mase.png", dpi=120); plt.close(fig)
def fig_calibration(det: pd.DataFrame):
    """Coverage theo giai đoạn: cột = trung bình mọi model × h, chấm = từng cấu hình; đường đứt = mức danh nghĩa."""
    levels = sorted(det["level_%"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(15, 5), sharey=True)
    rng = np.random.default_rng(0)
    x = np.arange(len(REGIMES))
    for ax, lv in zip(np.atleast_1d(axes), levels):
        g = det[det["level_%"] == lv]
        for j, br in enumerate(["base", "kmeans"]):
            gb = g[g["branch"] == br]
            means = [gb[gb["regime"] == r]["coverage_%"].mean() for r in REGIMES]
            pos = x + (j - .5) * .38
            ax.bar(pos, means, .38, color=COLORS[br], alpha=.85, label=LABELS[br])
            for i, r in enumerate(REGIMES):
                v = gb[gb["regime"] == r]
                for sig_flag, mk, sz in ((False, "o", 9), (True, "x", 26)):
                    vv = v[v["lệch_có_ý_nghĩa"] == sig_flag]
                    ax.scatter(pos[i] + rng.uniform(-.1, .1, len(vv)), vv["coverage_%"], s=sz, marker=mk,
                               color="black", alpha=.45 if not sig_flag else .8, zorder=3, linewidths=1)
            sig = gb.groupby("regime", observed=True)["lệch_có_ý_nghĩa"].sum()
            for i, r in enumerate(REGIMES):
                if sig.get(r, 0):
                    ax.annotate(f"{int(sig[r])} lệch\ncó ý nghĩa", (pos[i], 101), ha="center", fontsize=7,
                                color=COLORS[br])
        ax.axhline(lv, color="black", ls="--", lw=1)
        ax.set_xticks(x, [f"{r}\n({REGIME_LABELS_VI[r]})" for r in REGIMES], fontsize=8)
        ax.set_title(f"Khoảng {lv}%"); ax.grid(alpha=.3, axis="y"); ax.set_ylim(45, 106)
    np.atleast_1d(axes)[0].set_ylabel("Coverage thực tế trên Test (%)")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Khoảng dự đoán có đáng tin trong TỪNG giai đoạn không? (đường đứt = mức danh nghĩa; "
                 "chấm = từng model × h)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "calibration_by_regime.png", dpi=120); plt.close(fig)


def fig_mase(metrics: pd.DataFrame, model: str):
    test = metrics[(metrics["split"] == "test") & metrics["model"].isin([model, "naive"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.27
    for i, br in enumerate(["naive", "base", "kmeans"]):
        vals = [test[(test["branch"] == br) & (test["horizon"] == h)]["MASE"].iloc[0] for h in HORIZONS]
        bars = ax.bar(np.arange(len(HORIZONS)) + (i - 1) * w, vals, w, color=COLORS[br], label=LABELS[br])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.axhline(1, color="black", ls="--", lw=.8)
    ax.set_xticks(range(len(HORIZONS)), [f"h = {h}" for h in HORIZONS])
    ax.set_ylabel("MASE (< 1 là tốt hơn naive)"); ax.set_title(f"{model.upper()} — MASE trên Test (2020–2022)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{model}_mase_by_horizon.png", dpi=120); plt.close(fig)


def fig_predictions(preds: pd.DataFrame, model: str):
    test = preds[(preds["split"] == "test") & (preds["model"] == model)]
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(15, 3.6 * len(HORIZONS)), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        g = test[test["horizon"] == h]
        b = g[g["branch"] == "base"].sort_values("Date")
        k = g[g["branch"] == "kmeans"].sort_values("Date")
        tgt_date = b["Date"]  # trục x: ngày dự đoán được đưa ra
        ax.plot(tgt_date, b["y_true"], color="black", lw=1, label=f"Giá thực tế t+{h}")
        ax.plot(tgt_date, b["y_pred"], color=COLORS["base"], lw=.9, alpha=.8, label=LABELS["base"])
        ax.plot(k["Date"], k["y_pred"], color=COLORS["kmeans"], lw=.9, alpha=.8, label=LABELS["kmeans"])
        ax.set_title(f"h = {h}"); ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{model.upper()} — Dự đoán trên Test (trục x: ngày đưa ra dự đoán)")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{model}_test_predictions.png", dpi=110); plt.close(fig)


def fig_cum_error(preds: pd.DataFrame, model: str):
    test = preds[(preds["split"] == "test") & (preds["model"] == model)]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for h, ls in zip(HORIZONS, ["-", "--", ":"]):
        g = test[test["horizon"] == h]
        b = g[g["branch"] == "base"].set_index("Date").sort_index()
        k = g[g["branch"] == "kmeans"].set_index("Date").sort_index()
        d = ((b["y_true"] - b["y_pred"]).abs() - (k["y_true"] - k["y_pred"]).abs()).cumsum()
        ax.plot(d.index, d.values, ls=ls, label=f"h = {h}")
    ax.axhline(0, color="black", lw=.8)
    ax.set_ylabel("Σ (|e_base| − |e_kmeans|)  (USD)")
    ax.set_title(f"{model.upper()} — Lợi thế tích lũy của nhánh K-Means trên Test (đi lên = K-Means tốt hơn)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{model}_cumulative_advantage.png", dpi=120); plt.close(fig)


def fig_regime(reg: pd.DataFrame, model: str):
    sub = reg[reg["model"] == model]
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(16, 4.5))
    for ax, h in zip(axes, HORIZONS):
        g = sub[sub["horizon"] == h]
        x = np.arange(len(g))
        ax.bar(x - .2, g["MAE_base"], .4, color=COLORS["base"], label=LABELS["base"])
        ax.bar(x + .2, g["MAE_kmeans"], .4, color=COLORS["kmeans"], label=LABELS["kmeans"])
        ax.set_xticks(x, [f"{r}\n(n={int(n)})" for r, n in zip(g["regime"], g["n"])], fontsize=8)
        ax.set_title(f"h = {h}"); ax.set_ylabel("MAE (USD)"); ax.grid(alpha=.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{model.upper()} — MAE trên Test theo giai đoạn thị trường")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{model}_mae_by_regime.png", dpi=120); plt.close(fig)


def fig_intervals(curves: dict, model: str, horizon: int = 7, level: float = 0.80):
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, sharey=True)
    for ax, branch in zip(axes, ("base", "kmeans")):
        test, lo, hi = curves[(model, horizon, branch, level)]
        inside = (test["y_true"] >= lo) & (test["y_true"] <= hi)
        ax.fill_between(test["Date"], lo, hi, color=COLORS[branch], alpha=.3,
                        label=f"Khoảng {int(level * 100)}%")
        ax.plot(test["Date"], test["y_true"], color="black", lw=.8, label=f"Giá thực tế t+{horizon}")
        ax.scatter(test["Date"][~inside], test["y_true"][~inside], s=6, color="red", zorder=3,
                   label="Nằm ngoài khoảng")
        ax.set_title(f"{LABELS[branch]} — coverage {inside.mean() * 100:.1f}%, "
                     f"độ rộng TB {np.mean(hi - lo):.1f} USD")
        ax.grid(alpha=.3); ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{model.upper()} — Khoảng dự đoán {int(level * 100)}% trên Test, h = {horizon}")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{model}_intervals_h{horizon}.png", dpi=110); plt.close(fig)


def fig_interval_regime(reg_int: pd.DataFrame, model: str, level: int = 80):
    sub = reg_int[(reg_int["model"] == model) & (reg_int["level_%"] == level)]
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(16, 4.5), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        g = sub[sub["horizon"] == h]
        x = np.arange(len(g))
        ax.bar(x - .2, g["coverage_%_base"], .4, color=COLORS["base"], label=LABELS["base"])
        ax.bar(x + .2, g["coverage_%_kmeans"], .4, color=COLORS["kmeans"], label=LABELS["kmeans"])
        ax.axhline(level, color="black", ls="--", lw=1, label=f"Mức danh nghĩa {level}%")
        ax.set_xticks(x, [f"{r}\n(n={int(n)})" for r, n in zip(g["regime"], g["n"])], fontsize=8)
        ax.set_title(f"h = {h}"); ax.grid(alpha=.3, axis="y")
    axes[0].set_ylabel("Coverage (%)"); axes[0].legend(fontsize=8)
    fig.suptitle(f"{model.upper()} — Coverage khoảng {level}% theo giai đoạn (Test): càng sát đường đứt càng tốt")
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{model}_interval_coverage_by_regime.png", dpi=120); plt.close(fig)


# ── báo cáo ────────────────────────────────────────────────────────────────
def write_markdown(metrics, cmp_test, cmp_val, reg, reg_imp, int_tbl, int_reg, models, imps, cal_det, cal_summ):
    summ = model_summary(metrics, cmp_test, int_tbl, reg_imp, models)
    conclusions = conclusion_lines(metrics, cmp_test, summ, cal_summ)
    drift = prophet_drift(imps)
    conclusions[-1:-1] = drift_note(drift)   # chèn trước dòng kết luận chung
    disp = lambda df: df.assign(branch=df["branch"].map(LABELS))[
        ["model", "branch", "horizon", "MAE", "RMSE", "MAPE", "R2", "MASE", "DA", "n"]]
    test_tbl = disp(metrics[metrics["split"] == "test"].sort_values(["horizon", "model", "branch"]))
    val_tbl  = disp(metrics[metrics["split"] == "val"].sort_values(["horizon", "model", "branch"]))

    n_better = int((cmp_test["kết_luận"] == "K-Means TỐT HƠN").sum())
    n_worse  = int((cmp_test["kết_luận"] == "K-Means KÉM HƠN").sum())
    n_same   = len(cmp_test) - n_better - n_worse
    avg_delta = cmp_test["ΔMAE_%"].mean()
    naive_test = metrics[(metrics["split"] == "test") & (metrics["branch"] != "naive")]
    beats_naive = int((naive_test["MASE"] < 1).sum())
    i_better = int((int_tbl["kết_luận"] == "K-Means TỐT HƠN").sum())
    i_worse  = int((int_tbl["kết_luận"] == "K-Means KÉM HƠN").sum())
    i_delta  = int_tbl["Δwinkler_%"].mean()
    vol_rows = int_reg[(int_reg["regime"] == "Volatile")]
    cal_rows = int_reg[(int_reg["regime"] == "Bull")]

    lines = [
        "# Kết quả dự đoán — Có phân lớp K-Means vs Không phân lớp",
        "",
        "> Sinh tự động bởi `python -m source.model.report_forecast`. Không sửa tay.",
        "",
        "## 1. Thiết kế thí nghiệm",
        "",
        "- **Câu hỏi:** phân lớp giai đoạn thị trường bằng K-Means trước khi dự đoán có giúp dự đoán giá vàng tốt hơn không?",
        "- **Nhánh không phân lớp (base):** dữ liệu `*_base.csv` → feature riêng của từng model.",
        "- **Nhánh có phân lớp (kmeans):** dữ liệu `*_kmeans.csv` → cùng feature đó + thông tin giai đoạn do `kmeans.joblib` gán; "
        "mỗi model đưa giai đoạn vào theo cách phù hợp với nó (xem mục 3).",
        "- Trong cùng một model, hai nhánh dùng **cùng các dòng dữ liệu, cùng feature gốc, cùng target và CÙNG MỘT bộ tham số** "
        "→ khác biệt chỉ đến từ thông tin phân lớp.",
        "- Target: log-return h phiên tới; giá dự đoán = giá hôm nay × exp(ŷ). Đánh giá trên giá (USD/oz).",
        "- **Tham số dùng chung cho 2 nhánh:** mỗi model tune MỘT lần cho mỗi h trên các fold walk-forward của Train "
        "(có purge theo ngày target), mục tiêu = sai số trung bình của CẢ 2 nhánh (SARIMAX: tổng AIC), nên tham số "
        "không nghiêng về nhánh nào; số cây / số epoch cũng dùng chung. Model cây và LSTM lấy trung bình nhiều seed. "
        "Validation = model fit trên Train, Test = model fit lại trên Train+Val, đánh giá trên 2020–2022.",
        "- **Naive baseline:** giá t+h = giá t. **MASE < 1** nghĩa là tốt hơn naive.",
        "- **Diebold-Mariano (DM):** kiểm định sai số tuyệt đối của 2 nhánh có khác nhau thật không "
        f"(DM < 0: K-Means sai số nhỏ hơn; có ý nghĩa nếu p < {ALPHA}).",
        "",
        "## 2. Tóm tắt kết luận (Test 2020–2022)",
        "",
        f"1. **Dự đoán điểm (giá):** K-Means tốt hơn có ý nghĩa ở {n_better}/{len(cmp_test)} khoảng dự đoán, "
        f"kém hơn ở {n_worse}, không khác biệt ở {n_same}; MAE thay đổi trung bình {avg_delta:+.2f}%. "
        f"{beats_naive}/{len(naive_test)} cấu hình tốt hơn naive.",
        f"2. **Khoảng dự đoán (độ tin cậy):** K-Means tốt hơn có ý nghĩa ở {i_better}/{len(int_tbl)} cấu hình "
        f"(h × mức tin cậy), kém hơn ở {i_worse}; Winkler score thay đổi trung bình {i_delta:+.2f}% (âm = tốt hơn).",
        f"3. **Độ tin cậy theo giai đoạn (mục 6):** số cấu hình (model × h × giai đoạn) có khoảng dự đoán lệch "
        f"có ý nghĩa thống kê: không phân lớp {int(cal_summ['số_lệch_có_ý_nghĩa_base'].sum())}, có phân lớp "
        f"{int(cal_summ['số_lệch_có_ý_nghĩa_kmeans'].sum())} (trên {int(cal_summ['n_cấu_hình'].sum())}).",
        "",
        "### Theo từng model",
        "",
        _md_table(summ, "{:.3f}"),
        "",
        "Cột *dùng giai đoạn*: tỷ trọng importance của feature giai đoạn trong nhánh kmeans (XGBoost/LightGBM: gain, "
        "SARIMAX: |z|). Nếu ≈ 0% thì model không dùng thông tin phân lớp (2 nhánh gần như trùng nhau).",
        "",
        "### Nhận xét",
        "",
        *[f"- {c}" for c in conclusions],
        "",
        "## 3. Các model và so sánh giữa các model",
        "",
        _md_table(model_table(models)),
        "",
        "### So sánh giữa các model (MASE trên Test, < 1 là tốt hơn naive)",
        "",
        _md_table(cross_model(metrics), "{:.4f}"),
        "",
        "![So sánh giữa các model](figures/all_models_mase.png)",
        "",
        "## 4. Dự đoán điểm — có phân lớp vs không phân lớp",
        "",
        _md_table(cmp_test, "{:.4f}"),
        "",
    ]
    for m in models:
        lines += [f"![MASE {m}](figures/{m}_mase_by_horizon.png)", "",
                  f"![Lợi thế tích lũy {m}](figures/{m}_cumulative_advantage.png)", ""]

    lines += [
        "## 5. Khoảng dự đoán — có phân lớp vs không phân lớp",
        "",
        "Hiệu chỉnh trên sai số out-of-fold walk-forward 2004–2017 (đủ mọi giai đoạn), đánh giá trên Test. "
        "Nhánh base dùng một độ rộng chung; nhánh kmeans dùng độ rộng theo giai đoạn do K-Means gán. "
        "**Coverage** càng sát mức danh nghĩa càng tốt; **Winkler** (độ rộng + phạt khi giá thực nằm ngoài) càng nhỏ càng tốt.",
        "",
        _md_table(int_tbl, "{:.3f}"),
        "",
        "### Coverage và độ rộng theo giai đoạn",
        "",
        _md_table(int_reg, "{:.2f}"),
        "",
    ]
    if len(vol_rows) and len(cal_rows):
        v80 = vol_rows[vol_rows["level_%"] == 80]
        c80 = cal_rows[cal_rows["level_%"] == 80]
        lines += [
            f"- Giai đoạn **Volatile** (khoảng 80%, trung bình mọi model × h): coverage base {v80['coverage_%_base'].mean():.1f}% "
            f"→ kmeans {v80['coverage_%_kmeans'].mean():.1f}%; độ rộng {v80['width_usd_base'].mean():.1f} → "
            f"{v80['width_usd_kmeans'].mean():.1f} USD.",
            f"- Giai đoạn **Bull** (khoảng 80%, trung bình mọi model × h): coverage base {c80['coverage_%_base'].mean():.1f}% → "
            f"kmeans {c80['coverage_%_kmeans'].mean():.1f}%; độ rộng {c80['width_usd_base'].mean():.1f} → "
            f"{c80['width_usd_kmeans'].mean():.1f} USD.",
            "",
        ]
    for m in models:
        lines += [f"![Khoảng dự đoán {m}](figures/{m}_intervals_h7.png)", "",
                  f"![Coverage theo giai đoạn {m}](figures/{m}_interval_coverage_by_regime.png)", ""]

    lines += [
        f"## 6. Độ tin cậy của khoảng dự đoán trong từng giai đoạn",
        "",
        "Một khoảng 80% tốt phải chứa giá thật khoảng 80% số lần **trong mọi điều kiện thị trường**, không chỉ trung bình. "
        "Bảng dưới đo coverage trong từng giai đoạn trên Test; *lệch có ý nghĩa* = kiểm định nhị thức coverage = mức danh "
        f"nghĩa bác bỏ ở α = {ALPHA} (cỡ mẫu hiệu dụng n/h vì sai số h bước chồng lấn). Wilcoxon (một phía) kiểm định "
        "|lệch| của nhánh kmeans nhỏ hơn nhánh base trên cùng (model, h, giai đoạn).",
        "",
        _md_table(cal_summ, "{:.3f}"),
        "",
        "![Hiệu chỉnh theo giai đoạn](figures/calibration_by_regime.png)",
        "",
        "Các cấu hình lệch có ý nghĩa:",
        "",
        _md_table(cal_det[cal_det["lệch_có_ý_nghĩa"]].drop(columns="lệch_có_ý_nghĩa"), "{:.3f}"),
        "",
        "- Không phân lớp: một độ rộng chung cho mọi ngày → **quá hẹp khi biến động mạnh** (giá thật rơi ra ngoài "
        "nhiều hơn danh nghĩa) và **quá rộng khi thị trường êm**.",
        "- Có phân lớp: K-Means gán giai đoạn trước, độ rộng hiệu chỉnh riêng cho từng giai đoạn → khoảng nới ra đúng "
        "lúc rủi ro cao, thu hẹp khi êm.",
        "",
        "## 7. Chi tiết chỉ số dự đoán điểm trên Test",
        "",
        "MAE, RMSE: USD/oz · MAPE: % · DA: % dự đoán đúng chiều tăng/giảm.",
        "",
        _md_table(test_tbl),
        "",
    ]
    for m in models:
        lines += [f"![Dự đoán {m}](figures/{m}_test_predictions.png)", ""]

    lines += [
        "## 8. Dự đoán điểm theo từng giai đoạn thị trường (Test)",
        "",
        "Cho biết phân lớp giúp/hại ở giai đoạn nào.",
        "",
        _md_table(reg, "{:.3f}"),
        "",
    ]
    for m in models:
        lines += [f"![Theo giai đoạn {m}](figures/{m}_mae_by_regime.png)", ""]

    if not reg_imp.empty:
        lines += [
            "## 9. Model có dùng thông tin phân lớp không? (Feature importance, nhánh kmeans)",
            "",
            "XGBoost/LightGBM: gain · SARIMAX: |z| của hệ số exog. Prophet: xem hệ số drift theo giai đoạn "
            "trong `prophet/feature_importance.csv`. LSTM không có importance.",
            "",
            _md_table(reg_imp, "{:.2f}"),
            "",
        ]
    if not drift.empty:
        lines += [
            "### Prophet — độ dốc xu hướng cộng thêm theo giai đoạn (so với Bull)",
            "",
            "Hệ số của regressor *số phiên tích lũy ở giai đoạn R*, quy ra %/năm (252 phiên).",
            "",
            _md_table(drift, "{:+.2f}"),
            "",
        ]

    lines += [
        "## 10. Dự đoán điểm trên Validation (2018–2019)",
        "",
        _md_table(cmp_val, "{:.4f}"),
        "",
        _md_table(val_tbl),
        "",
        "## 11. Ghi chú khi đọc kết quả",
        "",
        "- R² trên giá luôn cao vì giá hôm nay đã giải thích gần hết giá ngày mai; hãy so MASE và DA với naive.",
        "- Dự đoán giá vàng ngắn hạn gần như bước ngẫu nhiên: MASE quanh 1 và DA quanh 50% là bình thường. "
        "Điểm cần đọc là **chênh lệch giữa 2 nhánh** và **kiểm định DM**.",
        "- Val không có giai đoạn Volatile (xem `results/kmeans/result_k_mean.md`), nên Test là căn cứ chính.",
        "- 2 nhánh dùng chung tham số nên chênh lệch không còn lẫn nhiễu do tuning. Một kết quả DM có ý nghĩa chỉ nên "
        "quy cho K-Means khi model thực sự dùng feature giai đoạn (mục 2, mục 9).",
        f"- Kiểm định trên {len(cmp_test)} cặp (model × h): với α = {ALPHA}, kỳ vọng khoảng "
        f"{len(cmp_test) * ALPHA:.2f} kết quả 'có ý nghĩa' chỉ do ngẫu nhiên.",
        "",
    ]
    (FORECAST_RESULTS / "result_forecast.md").write_text("\n".join(lines), encoding="utf-8")


def run():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics, preds, imps = _load()
    models = sorted(preds["model"].unique())

    cmp_test = comparison(metrics, preds, "test")
    cmp_val  = comparison(metrics, preds, "val")
    reg      = by_regime(preds)
    reg_imp  = regime_importance(imps)
    int_tbl, int_reg, curves = interval_analysis(preds)

    cmp_test.to_csv(FORECAST_RESULTS / "result_forecast_comparison.csv", index=False)
    reg.to_csv(FORECAST_RESULTS / "result_forecast_by_regime.csv", index=False)
    int_tbl.to_csv(FORECAST_RESULTS / "result_forecast_intervals.csv", index=False)
    int_reg.to_csv(FORECAST_RESULTS / "result_forecast_intervals_by_regime.csv", index=False)
    cal_det, cal_summ = calibration_analysis(curves)
    cal_det.to_csv(FORECAST_RESULTS / "result_forecast_calibration.csv", index=False)
    cal_summ.to_csv(FORECAST_RESULTS / "result_forecast_calibration_summary.csv", index=False)
    fig_calibration(cal_det)

    for m in models:
        fig_mase(metrics, m)
        fig_predictions(preds, m)
        fig_cum_error(preds, m)
        fig_regime(reg, m)
        fig_intervals(curves, m)
        fig_interval_regime(int_reg, m)

    fig_all_models(metrics)
    write_markdown(metrics, cmp_test, cmp_val, reg, reg_imp, int_tbl, int_reg, models, imps, cal_det, cal_summ)
    logger.info("Forecast report → %s", FORECAST_RESULTS / "result_forecast.md")


if __name__ == "__main__":
    run()
