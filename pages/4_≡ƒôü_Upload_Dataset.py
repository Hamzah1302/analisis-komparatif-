import pandas as pd
import streamlit as st

from utils import config as cfg
from utils import style
from utils.inference import run_all_models

st.set_page_config(page_title="Upload Dataset", page_icon="📁", layout="wide")
style.inject_global_css()

st.title("📁 Upload Dataset & Prediksi Batch")
st.caption(
    "Unggah file CSV berisi kolom teks, lalu jalankan prediksi sentimen untuk "
    "seluruh baris menggunakan ketiga model sekaligus."
)

uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

if uploaded_file is not None:
    sep_choice = st.radio("Pemisah kolom (delimiter)", [",", ";", "\\t"], horizontal=True, index=0)
    sep = "\t" if sep_choice == "\\t" else sep_choice

    try:
        df = pd.read_csv(uploaded_file, sep=sep, on_bad_lines="skip")
    except Exception as e:
        st.error(f"Gagal membaca file CSV: {e}")
        st.stop()

    st.success(f"Dataset berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom.")
    st.dataframe(df.head(10), use_container_width=True)

    columns_list = df.columns.tolist()
    default_idx = 0
    for candidate in ["Tweet", "tweet", "text", "Text", "text_raw"]:
        if candidate in columns_list:
            default_idx = columns_list.index(candidate)
            break

    text_column = st.selectbox(
        "Pilih kolom teks yang akan dianalisis",
        options=columns_list,
        index=default_idx,
    )

    default_model_choice = list(cfg.MODEL_ORDER)
    model_choice = st.multiselect(
        "Model yang digunakan untuk prediksi",
        options=cfg.MODEL_ORDER,
        default=default_model_choice,
    )

    max_rows = st.number_input(
        "Jumlah baris maksimum yang diproses (untuk menjaga waktu demo tetap singkat)",
        min_value=1, max_value=int(df.shape[0]), value=min(50, int(df.shape[0])), step=1,
    )

    run_batch = st.button("Analisis Sentimen Batch", type="primary")

    if run_batch:
        subset_df = df.head(int(max_rows)).copy()
        progress = st.progress(0, text="Memulai prediksi...")

        pred_columns = {m: [] for m in model_choice}
        conf_columns = {m: [] for m in model_choice}

        total = len(subset_df)
        for i, text_value in enumerate(subset_df[text_column].astype(str).tolist()):
            _, results, _ = run_all_models(text_value, use_full_preprocessing=True)
            for m in model_choice:
                if m in results:
                    pred_columns[m].append(results[m]["prediction"])
                    conf_columns[m].append(round(results[m]["confidence"], 4))
                else:
                    pred_columns[m].append(None)
                    conf_columns[m].append(None)
            progress.progress((i + 1) / total, text=f"Memproses baris {i + 1}/{total}...")

        progress.empty()

        for m in model_choice:
            subset_df[f"prediksi_{m.lower()}"] = pred_columns[m]
            subset_df[f"confidence_{m.lower()}"] = conf_columns[m]

        st.subheader("Hasil Prediksi")
        st.dataframe(subset_df, use_container_width=True)

        if model_choice:
            st.subheader("Distribusi Prediksi per Model")
            dist_cols = st.columns(len(model_choice))
            for col, m in zip(dist_cols, model_choice):
                with col:
                    counts = subset_df[f"prediksi_{m.lower()}"].value_counts()
                    st.markdown(f"**{m}**")
                    st.bar_chart(counts)

        st.subheader("Download Hasil")
        st.download_button(
            "⬇️ Download CSV Hasil Prediksi",
            subset_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_prediksi_sentimen.csv",
            mime="text/csv",
        )
else:
    st.info("Silakan unggah file CSV terlebih dahulu. Pastikan file memiliki kolom berisi teks tweet/kalimat.")
    st.markdown(
        """
        **Contoh format CSV yang didukung:**

        | Tweet | sentiment |
        |---|---|
        | PPKM sangat membantu masyarakat. | 0 |
        | Kebijakan ini bikin susah cari makan. | 2 |
        """
    )
