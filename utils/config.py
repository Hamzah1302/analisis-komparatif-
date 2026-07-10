"""
Konfigurasi path & konstanta untuk prototype Streamlit.

Struktur folder yang diharapkan (hasil export dari notebook penelitian —
lihat cell "TAHAP EKSTRA - EXPORT ARTEFAK UNTUK PROTOTYPE STREAMLIT"):

prototype_ppkm_sentiment/
|-- models/
|   |-- sequence_models/
|   |   |-- best_lstm_model.keras
|   |   |-- best_gru_model.keras
|   |   |-- tokenizer_lstm_gru.pkl
|   |   `-- sequence_input_config.json
|   |-- indobert_model/            (isi hasil save_pretrained IndoBERT)
|   |-- indobert_inference_config.json
|   `-- label_mapping.json
`-- results/
    |-- all_models_test_comparison.csv
    |-- all_models_efficiency_comparison.csv
    |-- comparative_final_summary.csv
    |-- comparative_recommendation_table.csv
    `-- figures/
        `-- *confusion_matrix*.png

Cukup salin isi folder `models/` dan `results/` hasil export ke lokasi yang
sama pada project ini, lalu jalankan `streamlit run app.py`.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = BASE_DIR / "models"
SEQUENCE_MODEL_DIR = MODELS_DIR / "sequence_models"
INDOBERT_MODEL_DIR = MODELS_DIR / "indobert_model"

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

LSTM_MODEL_PATH = SEQUENCE_MODEL_DIR / "best_lstm_model.keras"
GRU_MODEL_PATH = SEQUENCE_MODEL_DIR / "best_gru_model.keras"
TOKENIZER_PATH = SEQUENCE_MODEL_DIR / "tokenizer_lstm_gru.pkl"
SEQUENCE_CONFIG_PATH = SEQUENCE_MODEL_DIR / "sequence_input_config.json"

INDOBERT_INFERENCE_CONFIG_PATH = MODELS_DIR / "indobert_inference_config.json"
LABEL_MAPPING_PATH = MODELS_DIR / "label_mapping.json"

TEST_COMPARISON_PATH = RESULTS_DIR / "all_models_test_comparison.csv"
EFFICIENCY_COMPARISON_PATH = RESULTS_DIR / "all_models_efficiency_comparison.csv"
FINAL_SUMMARY_PATH = RESULTS_DIR / "comparative_final_summary.csv"
RECOMMENDATION_TABLE_PATH = RESULTS_DIR / "comparative_recommendation_table.csv"
ROBUSTNESS_COMPARISON_PATH = RESULTS_DIR / "all_models_robustness_clean_vs_noisy.csv"
ROBUSTNESS_BREAKDOWN_PATH = RESULTS_DIR / "all_models_robustness_breakdown_per_noise_type.csv"

# ------------------------------------------------------------------
# Identitas penelitian — silakan sesuaikan
# ------------------------------------------------------------------
APP_TITLE = "Analisis Komparatif LSTM, GRU, dan IndoBERT"
APP_SUBTITLE = "untuk Klasifikasi Sentimen Bahasa Indonesia Terkait Kebijakan PPKM"
RESEARCHER_NAME = "Nama Peneliti"            # TODO: ganti dengan nama Anda
STUDENT_ID = "NIM Anda"                      # TODO: ganti dengan NIM Anda
INSTITUTION_NAME = "Nama Program Studi / Universitas"  # TODO: sesuaikan
DATASET_NAME = "Indonesian Twitter Sentiment Analysis Dataset - PPKM"

DEFAULT_LABEL_MAPPING = {"0": "Positif", "1": "Netral", "2": "Negatif"}

LABEL_COLORS = {
    "Positif": "#1E8E3E",
    "Netral": "#78828C",
    "Negatif": "#D93025",
}

MODEL_ORDER = ["LSTM", "GRU", "IndoBERT"]

MODEL_DESCRIPTIONS = {
    "LSTM": "Long Short-Term Memory — arsitektur RNN dengan gating untuk menangkap dependensi jangka panjang pada teks.",
    "GRU": "Gated Recurrent Unit — varian RNN yang lebih ringkas dari LSTM dengan performa komputasi yang lebih efisien.",
    "IndoBERT": "Model Transformer berbasis BERT yang dilatih khusus pada korpus Bahasa Indonesia (indobenchmark/indobert-base-p1).",
}

NOISE_TYPE_OPTIONS = {
    "Tidak ada Noise": "none",
    "Typo": "typo",
    "Slang": "slang",
    "Mixed Language": "mixed_language",
    "Repeated Characters": "repeated_letters",
    "Abbreviation": "abbreviation",
    "Combined Noise": "combined",
}

PREPROCESSING_STEPS_INFO = [
    ("Input Text", "Kalimat mentah yang dimasukkan pengguna."),
    ("Case Folding", "Mengubah seluruh huruf menjadi huruf kecil."),
    ("Cleaning & Filtering", "URL -> 'url', mention -> 'user', hashtag dipertahankan katanya, emoji/emoticon dipetakan ke token deskriptif netral, tanda seru/tanya dipetakan ke token 'seru'/'tanya'."),
    ("Tokenization", "Teks dipecah menjadi token/kata."),
    ("Normalization", "Kata tidak baku & slang dinormalisasi memakai kamus normalisasi (mis. 'ga' -> 'tidak'), huruf berulang berlebihan diringkas."),
    ("Stopword Removal", "Stopword Sastrawi dihapus, KECUALI kata negasi (tidak, bukan, dst.) dan token semantik khusus (url, user, emoji_*, seru, tanya)."),
    ("Stemming", "Setiap token di-stem memakai Sastrawi, kecuali kata negasi & token semantik khusus."),
    ("Final Text", "Teks hasil preprocessing, siap ditokenisasi khusus oleh masing-masing model (Keras Tokenizer untuk LSTM/GRU, tokenizer IndoBERT untuk IndoBERT)."),
]
