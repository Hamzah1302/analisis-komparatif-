import streamlit as st

from utils import config as cfg
from utils import style
from utils import model_loader as ml

st.set_page_config(
    page_title=cfg.APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

style.inject_global_css()

# ------------------------------------------------------------------
# HERO
# ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="ppkm-hero">
        <h1>{cfg.APP_TITLE}</h1>
        <p>{cfg.APP_SUBTITLE}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_info, col_status = st.columns([2, 1])

with col_info:
    st.subheader("Tentang Penelitian")
    st.write(
        f"""
        Prototype ini merupakan media demonstrasi hasil penelitian skripsi
        yang membandingkan tiga arsitektur model deep learning — **LSTM**,
        **GRU**, dan **IndoBERT** — untuk tugas klasifikasi sentimen teks
        Bahasa Indonesia terkait kebijakan **PPKM (Pemberlakuan Pembatasan
        Kegiatan Masyarakat)** menggunakan data Twitter/X.
        """
    )

    st.markdown("**Peneliti:** " + cfg.RESEARCHER_NAME)
    st.markdown("**NIM:** " + cfg.STUDENT_ID)
    st.markdown("**Program Studi / Institusi:** " + cfg.INSTITUTION_NAME)
    st.markdown("**Dataset:** " + cfg.DATASET_NAME)

with col_status:
    st.subheader("Status Model")
    status = ml.get_models_status()
    for name, ready in status.items():
        if ready:
            st.success(f"{name}: siap ✅")
        else:
            st.warning(f"{name}: belum ditemukan ⚠️")
    if not all(status.values()):
        st.caption(
            "Salin folder `models/` hasil export dari notebook penelitian "
            "ke root project ini agar seluruh model dapat dimuat. Lihat README.md."
        )

st.divider()

# ------------------------------------------------------------------
# TUJUAN PENELITIAN
# ------------------------------------------------------------------
st.subheader("Tujuan Penelitian")
tujuan_cols = st.columns(3)
tujuan_items = [
    ("🎯", "Perbandingan Performa", "Mengukur dan membandingkan Accuracy, Precision, Recall, dan F1-score dari LSTM, GRU, dan IndoBERT pada tugas yang identik."),
    ("⚡", "Efisiensi Komputasi", "Mengukur waktu training, waktu inferensi per sampel, dan jumlah parameter tiap model."),
    ("🛡️", "Robustness terhadap Noise", "Menguji ketahanan tiap model terhadap teks noisy: typo, slang, singkatan, campuran bahasa, dan huruf berulang."),
]
for col, (icon, title, desc) in zip(tujuan_cols, tujuan_items):
    with col:
        st.markdown(
            f"""
            <div class="ppkm-card">
                <h4>{icon} {title}</h4>
                <p style="margin:0; color:#3A4452;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ------------------------------------------------------------------
# ARSITEKTUR SISTEM RINGKAS
# ------------------------------------------------------------------
st.subheader("Arsitektur Sistem Secara Ringkas")

st.markdown(
    """
    <div class="ppkm-card">
    <b>Input Teks</b> &nbsp;→&nbsp;
    <b>Preprocessing</b> (case folding, cleaning, normalisasi, stopword removal, stemming Sastrawi) &nbsp;→&nbsp;
    <b>Tokenisasi per model</b> (Keras Tokenizer untuk LSTM/GRU, Tokenizer IndoBERT untuk IndoBERT) &nbsp;→&nbsp;
    <b>Prediksi Paralel</b> (LSTM, GRU, IndoBERT) &nbsp;→&nbsp;
    <b>Perbandingan Hasil</b> (prediksi, confidence, waktu inferensi)
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
model_cols = st.columns(3)
for col, model_name in zip(model_cols, cfg.MODEL_ORDER):
    with col:
        st.markdown(
            f"""
            <div class="ppkm-card">
                <h4>{model_name}</h4>
                <p style="margin:0; color:#3A4452; font-size:0.92rem;">{cfg.MODEL_DESCRIPTIONS[model_name]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ------------------------------------------------------------------
# CTA
# ------------------------------------------------------------------
st.subheader("Mulai Demonstrasi")
cta_col1, cta_col2, cta_col3 = st.columns(3)
with cta_col1:
    st.page_link("pages/1_🔍_Analisis_Sentimen.py", label="🔍  Mulai Analisis Sentimen", use_container_width=True)
with cta_col2:
    st.page_link("pages/2_🧪_Simulasi_Robustness.py", label="🧪  Simulasi Robustness", use_container_width=True)
with cta_col3:
    st.page_link("pages/3_📊_Dashboard_Hasil.py", label="📊  Dashboard Hasil Penelitian", use_container_width=True)

st.markdown(
    '<p class="ppkm-footer-note">Prototype ini dibuat sebagai media demonstrasi sidang skripsi. '
    'Seluruh prediksi dijalankan langsung dari model hasil training pada notebook penelitian.</p>',
    unsafe_allow_html=True,
)
