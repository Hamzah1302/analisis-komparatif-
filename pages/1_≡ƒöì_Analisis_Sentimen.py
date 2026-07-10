import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import config as cfg
from utils import style
from utils.inference import run_all_models, best_model_by_confidence
from utils.preprocessing import preprocess_pipeline

st.set_page_config(page_title="Analisis Sentimen", page_icon="🔍", layout="wide")
style.inject_global_css()

st.title("🔍 Analisis Sentimen")
st.caption("Masukkan sebuah kalimat untuk melihat prediksi sentimen dari ketiga model secara berdampingan.")

EXAMPLE_TEXT = "PPKM sangat membantu masyarakat."

with st.form("analisis_sentimen_form"):
    text_input = st.text_area(
        "Kalimat input",
        value=st.session_state.get("last_text_input", ""),
        placeholder=EXAMPLE_TEXT,
        height=100,
    )
    col_a, col_b = st.columns([1, 5])
    with col_a:
        submitted = st.form_submit_button("Analisis Sentimen", use_container_width=True, type="primary")
    with col_b:
        use_example = st.form_submit_button("Gunakan contoh kalimat")

if use_example:
    text_input = EXAMPLE_TEXT
    submitted = True

if submitted:
    if not text_input or not text_input.strip():
        st.warning("Silakan masukkan kalimat terlebih dahulu.")
    else:
        st.session_state["last_text_input"] = text_input

        with st.spinner("Menjalankan prediksi LSTM, GRU, dan IndoBERT..."):
            text_preprocessed, results, missing = run_all_models(text_input, use_full_preprocessing=True)

        if missing:
            st.warning(
                f"Model berikut belum tersedia dan dilewati: {', '.join(missing)}. "
                "Pastikan folder `models/` sudah lengkap (lihat README.md)."
            )

        if not results:
            st.error("Tidak ada model yang berhasil dimuat. Silakan cek folder `models/`.")
        else:
            # --------------------------------------------------------------
            # 1. TABEL HASIL PREDIKSI
            # --------------------------------------------------------------
            st.subheader("Hasil Prediksi")
            pred_rows = []
            for model_name in cfg.MODEL_ORDER:
                if model_name in results:
                    r = results[model_name]
                    pred_rows.append({
                        "Model": model_name,
                        "Prediksi": r["prediction"],
                        "Confidence": f'{r["confidence"] * 100:.1f}%',
                        "Waktu Inferensi": f'{r["inference_time_ms"]:.1f} ms',
                    })
            st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)

            badge_cols = st.columns(len(results))
            for col, model_name in zip(badge_cols, [m for m in cfg.MODEL_ORDER if m in results]):
                r = results[model_name]
                with col:
                    st.markdown(
                        f"**{model_name}** {style.label_badge_html(r['prediction'])}",
                        unsafe_allow_html=True,
                    )

            st.divider()

            # --------------------------------------------------------------
            # 2. CONFIDENCE SCORE
            # --------------------------------------------------------------
            st.subheader("Confidence Score")
            conf_fig = go.Figure()
            model_names_available = [m for m in cfg.MODEL_ORDER if m in results]
            conf_values = [results[m]["confidence"] * 100 for m in model_names_available]
            conf_fig.add_trace(go.Bar(
                x=conf_values,
                y=model_names_available,
                orientation="h",
                marker_color="#1E5FBF",
                text=[f"{v:.1f}%" for v in conf_values],
                textposition="outside",
            ))
            conf_fig.update_layout(
                xaxis=dict(range=[0, 100], title="Confidence (%)"),
                yaxis=dict(title=""),
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                plot_bgcolor="white",
            )
            st.plotly_chart(conf_fig, use_container_width=True)

            st.divider()

            # --------------------------------------------------------------
            # 3. PROBABILITAS SETIAP KELAS
            # --------------------------------------------------------------
            st.subheader("Probabilitas Setiap Kelas")
            prob_cols = st.columns(len(model_names_available))
            for col, model_name in zip(prob_cols, model_names_available):
                probs = results[model_name]["probabilities"]
                classes = list(probs.keys())
                values = [probs[c] * 100 for c in classes]
                colors = [cfg.LABEL_COLORS.get(c, "#1E5FBF") for c in classes]

                fig = go.Figure(go.Bar(
                    x=classes, y=values, marker_color=colors,
                    text=[f"{v:.1f}%" for v in values], textposition="outside",
                ))
                fig.update_layout(
                    title=model_name,
                    yaxis=dict(range=[0, 100], title="Probabilitas (%)"),
                    height=280,
                    margin=dict(l=10, r=10, t=40, b=10),
                    plot_bgcolor="white",
                )
                with col:
                    st.plotly_chart(fig, use_container_width=True)

            st.divider()

            # --------------------------------------------------------------
            # 4. PERBANDINGAN KETIGA MODEL
            # --------------------------------------------------------------
            st.subheader("Perbandingan Ketiga Model")
            best_model = best_model_by_confidence(results)
            comp_rows = []
            for model_name in model_names_available:
                r = results[model_name]
                comp_rows.append({
                    "Model": model_name,
                    "Prediksi": r["prediction"],
                    "Confidence": f'{r["confidence"] * 100:.1f}%',
                    "Waktu Inferensi": f'{r["inference_time_ms"]:.1f} ms',
                    "Terbaik": "⭐" if model_name == best_model else "",
                })
            comp_df = pd.DataFrame(comp_rows)

            def highlight_best(row):
                if row["Model"] == best_model:
                    return ["background-color: #E7F0FF"] * len(row)
                return [""] * len(row)

            st.dataframe(
                comp_df.style.apply(highlight_best, axis=1),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(f"⭐ Model dengan confidence tertinggi pada input ini: **{best_model}**")

            st.divider()

            # --------------------------------------------------------------
            # 5. PIPELINE PREPROCESSING
            # --------------------------------------------------------------
            st.subheader("Visualisasi Pipeline Preprocessing")
            steps_result = preprocess_pipeline(text_input)

            step_value_map = {
                "Input Text": steps_result["text_raw"],
                "Case Folding": steps_result["text_casefolded"],
                "Cleaning & Filtering": steps_result["text_cleaned"],
                "Tokenization": " | ".join(steps_result["tokens"]),
                "Normalization": " | ".join(steps_result["tokens_normalized"]),
                "Stopword Removal": " | ".join(steps_result["tokens_no_stopword"]),
                "Stemming": " | ".join(steps_result["tokens_stemmed"]),
                "Final Text": steps_result["text_preprocessed"],
            }

            with st.expander("Lihat tahapan preprocessing secara detail", expanded=True):
                for step_title, step_desc in cfg.PREPROCESSING_STEPS_INFO:
                    value = step_value_map.get(step_title, "")
                    st.markdown(
                        f"""
                        <div class="ppkm-pipeline-step">
                            <div class="step-title">{step_title}</div>
                            <div style="color:#5B6572; font-size:0.85rem; margin-bottom:4px;">{step_desc}</div>
                            <div class="step-value">{value if value else '<i>(kosong)</i>'}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
else:
    st.info("Masukkan kalimat lalu klik **Analisis Sentimen**, atau gunakan tombol contoh kalimat di atas.")
