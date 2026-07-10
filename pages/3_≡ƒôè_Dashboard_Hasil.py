import pandas as pd
import plotly.express as px
import streamlit as st

from utils import config as cfg
from utils import style
from utils import dashboard_data as dd

st.set_page_config(page_title="Dashboard Hasil Penelitian", page_icon="📊", layout="wide")
style.inject_global_css()

st.title("📊 Dashboard Hasil Penelitian")
st.caption("Ringkasan hasil evaluasi model dari notebook penelitian (test set, efisiensi, dan robustness).")

if not dd.any_result_available():
    st.warning(
        "Belum ada file hasil evaluasi yang ditemukan di folder `results/`. "
        "Silakan salin hasil export dari notebook penelitian (all_models_test_comparison.csv, "
        "all_models_efficiency_comparison.csv, comparative_final_summary.csv, "
        "comparative_recommendation_table.csv, dst.) ke folder `results/` pada project ini."
    )
    st.stop()

test_df = dd.load_test_comparison()
efficiency_df = dd.load_efficiency_comparison()
summary_df = dd.load_final_summary()
recommendation_df = dd.load_recommendation_table()
robustness_df = dd.load_robustness_comparison()
breakdown_df = dd.load_robustness_breakdown()

# ----------------------------------------------------------------------
# METRIC CARDS
# ----------------------------------------------------------------------
st.subheader("Ringkasan Model Terbaik")

metric_cols = st.columns(6)


def _best_row(df, col, ascending=False):
    if df is None or col not in df.columns or df.empty:
        return None
    return df.sort_values(col, ascending=ascending).iloc[0]


if test_df is not None:
    with metric_cols[0]:
        row = _best_row(test_df, "accuracy")
        st.metric("Accuracy Terbaik", row["model"] if row is not None else "-",
                   f'{row["accuracy"] * 100:.1f}%' if row is not None else "")
    with metric_cols[1]:
        row = _best_row(test_df, "precision_weighted")
        st.metric("Precision Terbaik", row["model"] if row is not None else "-",
                   f'{row["precision_weighted"] * 100:.1f}%' if row is not None else "")
    with metric_cols[2]:
        row = _best_row(test_df, "recall_weighted")
        st.metric("Recall Terbaik", row["model"] if row is not None else "-",
                   f'{row["recall_weighted"] * 100:.1f}%' if row is not None else "")
    with metric_cols[3]:
        row = _best_row(test_df, "f1_weighted")
        st.metric("F1-Score Terbaik", row["model"] if row is not None else "-",
                   f'{row["f1_weighted"] * 100:.1f}%' if row is not None else "")

if robustness_df is not None and "f1_drop" in robustness_df.columns:
    with metric_cols[4]:
        row = _best_row(robustness_df, "f1_drop", ascending=True)
        st.metric("Paling Robust", row["model"] if row is not None else "-",
                   f'F1 drop {row["f1_drop"]:.3f}' if row is not None else "")

if efficiency_df is not None and "inference_time_per_sample_ms" in efficiency_df.columns:
    with metric_cols[5]:
        row = _best_row(efficiency_df, "inference_time_per_sample_ms", ascending=True)
        st.metric("Inferensi Tercepat", row["model"] if row is not None else "-",
                   f'{row["inference_time_per_sample_ms"]:.2f} ms/sampel' if row is not None else "")

st.divider()

# ----------------------------------------------------------------------
# VISUALISASI PERFORMA KLASIFIKASI
# ----------------------------------------------------------------------
if test_df is not None:
    st.subheader("Performa Klasifikasi pada Test Set")
    metric_options = [c for c in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"] if c in test_df.columns]
    plot_df = test_df.melt(id_vars="model", value_vars=metric_options, var_name="metrik", value_name="nilai")
    fig = px.bar(
        plot_df, x="model", y="nilai", color="metrik", barmode="group",
        color_discrete_sequence=["#1E5FBF", "#5B9BFF", "#8FBFFF", "#123E7F"],
        labels={"model": "Model", "nilai": "Nilai Metrik", "metrik": "Metrik"},
    )
    fig.update_layout(yaxis=dict(range=[0, 1]), plot_bgcolor="white", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------
# EFISIENSI KOMPUTASI
# ----------------------------------------------------------------------
if efficiency_df is not None:
    st.subheader("Efisiensi Komputasi")
    eff_cols = st.columns(2)
    with eff_cols[0]:
        if "training_time_seconds" in efficiency_df.columns:
            fig = px.bar(
                efficiency_df, x="model", y="training_time_seconds",
                color="model", color_discrete_sequence=px.colors.qualitative.Set2,
                labels={"training_time_seconds": "Waktu Training (detik)", "model": "Model"},
            )
            fig.update_layout(plot_bgcolor="white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    with eff_cols[1]:
        if "inference_time_per_sample_ms" in efficiency_df.columns:
            fig = px.bar(
                efficiency_df, x="model", y="inference_time_per_sample_ms",
                color="model", color_discrete_sequence=px.colors.qualitative.Set2,
                labels={"inference_time_per_sample_ms": "Waktu Inferensi (ms/sampel)", "model": "Model"},
            )
            fig.update_layout(plot_bgcolor="white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with st.expander("Lihat tabel efisiensi lengkap"):
        st.dataframe(efficiency_df, use_container_width=True, hide_index=True)

st.divider()

# ----------------------------------------------------------------------
# ROBUSTNESS: CLEAN VS NOISY
# ----------------------------------------------------------------------
if robustness_df is not None:
    st.subheader("Robustness: Clean vs Noisy")
    rob_cols = st.columns(2)
    with rob_cols[0]:
        if {"clean_f1_weighted", "noisy_f1_weighted"}.issubset(robustness_df.columns):
            plot_df = robustness_df.melt(
                id_vars="model", value_vars=["clean_f1_weighted", "noisy_f1_weighted"],
                var_name="kondisi", value_name="f1_weighted",
            )
            plot_df["kondisi"] = plot_df["kondisi"].map({
                "clean_f1_weighted": "Clean", "noisy_f1_weighted": "Noisy"
            })
            fig = px.bar(
                plot_df, x="model", y="f1_weighted", color="kondisi", barmode="group",
                color_discrete_map={"Clean": "#1E5FBF", "Noisy": "#D93025"},
                labels={"f1_weighted": "F1-Score (Weighted)", "model": "Model", "kondisi": ""},
            )
            fig.update_layout(yaxis=dict(range=[0, 1]), plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)
    with rob_cols[1]:
        if "f1_drop" in robustness_df.columns:
            fig = px.bar(
                robustness_df, x="model", y="f1_drop", color="model",
                color_discrete_sequence=px.colors.qualitative.Set2,
                labels={"f1_drop": "Penurunan F1-Score (Clean - Noisy)", "model": "Model"},
            )
            fig.update_layout(plot_bgcolor="white", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

if breakdown_df is not None and {"noise_type", "model"}.issubset(breakdown_df.columns):
    st.subheader("Breakdown Robustness Berdasarkan Jenis Noise")
    value_col = "noisy_f1_weighted" if "noisy_f1_weighted" in breakdown_df.columns else breakdown_df.columns[-1]
    fig = px.bar(
        breakdown_df, x="noise_type", y=value_col, color="model", barmode="group",
        color_discrete_sequence=["#1E5FBF", "#5B9BFF", "#123E7F"],
        labels={"noise_type": "Jenis Noise", value_col: "F1-Score (Weighted)", "model": "Model"},
    )
    fig.update_layout(plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ----------------------------------------------------------------------
# CONFUSION MATRIX
# ----------------------------------------------------------------------
st.subheader("Confusion Matrix")
figures = dd.list_confusion_matrix_figures()
if not figures:
    st.info("Belum ada gambar confusion matrix di folder `results/figures/`.")
else:
    tabs = st.tabs([f.stem.replace("_", " ").title() for f in figures])
    for tab, fig_path in zip(tabs, figures):
        with tab:
            st.image(str(fig_path), use_container_width=True)

st.divider()

# ----------------------------------------------------------------------
# TABEL REKOMENDASI & RANKING AKHIR
# ----------------------------------------------------------------------
if summary_df is not None:
    st.subheader("Ranking Akhir Model")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

if recommendation_df is not None:
    st.subheader("Rekomendasi Akademik")
    st.dataframe(recommendation_df, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# DOWNLOAD
# ----------------------------------------------------------------------
st.divider()
st.subheader("Download")
dl_cols = st.columns(3)
with dl_cols[0]:
    if summary_df is not None:
        st.download_button(
            "⬇️ Download CSV Ranking Akhir",
            summary_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="comparative_final_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
with dl_cols[1]:
    if test_df is not None:
        st.download_button(
            "⬇️ Download CSV Performa Test Set",
            test_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="all_models_test_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )
with dl_cols[2]:
    report_lines = ["# Ringkasan Hasil Penelitian", ""]
    report_lines.append(f"**{cfg.APP_TITLE}**")
    report_lines.append(f"{cfg.APP_SUBTITLE}")
    report_lines.append("")
    if summary_df is not None and "model" in summary_df.columns:
        best_row = summary_df.sort_values("final_rank").iloc[0] if "final_rank" in summary_df.columns else summary_df.iloc[0]
        report_lines.append(f"- Model terbaik secara keseluruhan: **{best_row['model']}**")
    if test_df is not None:
        best_f1 = _best_row(test_df, "f1_weighted")
        if best_f1 is not None:
            report_lines.append(f"- F1-score tertinggi pada test set: **{best_f1['model']}** ({best_f1['f1_weighted']*100:.1f}%)")
    if robustness_df is not None and "f1_drop" in robustness_df.columns:
        best_rob = _best_row(robustness_df, "f1_drop", ascending=True)
        if best_rob is not None:
            report_lines.append(f"- Model paling robust terhadap noisy text: **{best_rob['model']}**")
    report_text = "\n".join(report_lines)
    st.download_button(
        "⬇️ Download Laporan Singkat (.md)",
        report_text.encode("utf-8"),
        file_name="laporan_singkat_hasil_penelitian.md",
        mime="text/markdown",
        use_container_width=True,
    )
