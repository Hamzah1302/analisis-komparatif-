import pandas as pd
import streamlit as st

from utils import config as cfg
from utils import style
from utils.inference import run_all_models
from utils.noise import apply_noise

st.set_page_config(page_title="Simulasi Robustness", page_icon="🧪", layout="wide")
style.inject_global_css()

st.title("🧪 Simulasi Robustness terhadap Noisy Text")
st.caption(
    "Fitur ini menunjukkan bagaimana ketiga model bereaksi terhadap teks yang "
    "'dikotori' dengan noise umum di media sosial: typo, slang, singkatan, "
    "campuran bahasa, dan huruf berulang."
)

EXAMPLE_TEXT = "Kebijakan PPKM ini sangat membantu masyarakat menahan penyebaran covid."

col_input, col_noise = st.columns([3, 2])
with col_input:
    raw_text = st.text_area(
        "Kalimat input (teks bersih)",
        value=st.session_state.get("robustness_text_input", ""),
        placeholder=EXAMPLE_TEXT,
        height=100,
    )
with col_noise:
    noise_label = st.selectbox("Jenis noise", list(cfg.NOISE_TYPE_OPTIONS.keys()))
    seed = st.number_input("Random seed noise", min_value=0, max_value=9999, value=42, step=1)
    run_btn = st.button("Jalankan Simulasi Robustness", type="primary", use_container_width=True)
    example_btn = st.button("Gunakan contoh kalimat", use_container_width=True)

if example_btn:
    raw_text = EXAMPLE_TEXT
    run_btn = True

if run_btn:
    if not raw_text or not raw_text.strip():
        st.warning("Silakan masukkan kalimat terlebih dahulu.")
    else:
        st.session_state["robustness_text_input"] = raw_text
        noise_key = cfg.NOISE_TYPE_OPTIONS[noise_label]

        noisy_text = apply_noise(raw_text, noise_key, seed=int(seed))

        st.subheader("Perbandingan Teks")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Input Asli**")
            st.info(raw_text)
        with c2:
            st.markdown(f"**Input Setelah Diberi Noise** ({noise_label})")
            st.warning(noisy_text)

        st.divider()

        with st.spinner("Menjalankan prediksi pada teks bersih..."):
            _, clean_results, clean_missing = run_all_models(raw_text, use_full_preprocessing=True)

        with st.spinner("Menjalankan prediksi pada teks noisy..."):
            _, noisy_results, noisy_missing = run_all_models(noisy_text, use_full_preprocessing=False)

        missing = sorted(set(clean_missing) | set(noisy_missing))
        if missing:
            st.warning(
                f"Model berikut belum tersedia dan dilewati: {', '.join(missing)}. "
                "Pastikan folder `models/` sudah lengkap (lihat README.md)."
            )

        st.subheader("Prediksi: Clean vs Noisy")
        rows = []
        for model_name in cfg.MODEL_ORDER:
            if model_name not in clean_results or model_name not in noisy_results:
                continue
            c = clean_results[model_name]
            n = noisy_results[model_name]
            changed = c["prediction"] != n["prediction"]
            rows.append({
                "Model": model_name,
                "Prediksi (Clean)": c["prediction"],
                "Confidence (Clean)": f'{c["confidence"] * 100:.1f}%',
                "Prediksi (Noisy)": n["prediction"],
                "Confidence (Noisy)": f'{n["confidence"] * 100:.1f}%',
                "Δ Confidence": f'{(n["confidence"] - c["confidence"]) * 100:+.1f}%',
                "Prediksi Berubah?": "⚠️ Ya" if changed else "✅ Tidak",
            })

        if rows:
            result_df = pd.DataFrame(rows)

            def highlight_changed(row):
                if "⚠️" in row["Prediksi Berubah?"]:
                    return ["background-color: #FBE6E4"] * len(row)
                return ["background-color: #E4F5E9"] * len(row)

            st.dataframe(
                result_df.style.apply(highlight_changed, axis=1),
                use_container_width=True,
                hide_index=True,
            )

            n_changed = sum(1 for r in rows if "⚠️" in r["Prediksi Berubah?"])
            st.caption(
                f"Dari {len(rows)} model yang diuji, **{n_changed} model** mengubah prediksinya "
                f"setelah teks diberi noise '{noise_label}'."
            )
        else:
            st.error("Tidak ada model yang berhasil dimuat untuk perbandingan ini.")
else:
    st.info("Masukkan kalimat, pilih jenis noise, lalu klik **Jalankan Simulasi Robustness**.")
