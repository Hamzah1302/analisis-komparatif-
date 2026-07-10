"""
Loader model LSTM, GRU, IndoBERT + tokenizer + konfigurasi, dengan
@st.cache_resource supaya artefak berat (bobot model) hanya dimuat sekali
selama server Streamlit berjalan.
"""

import json
import pickle

import streamlit as st

from utils import config as cfg


@st.cache_resource(show_spinner="Memuat model LSTM...")
def load_lstm_model():
    if not cfg.LSTM_MODEL_PATH.exists():
        return None
    from tensorflow.keras.models import load_model
    return load_model(cfg.LSTM_MODEL_PATH)


@st.cache_resource(show_spinner="Memuat model GRU...")
def load_gru_model():
    if not cfg.GRU_MODEL_PATH.exists():
        return None
    from tensorflow.keras.models import load_model
    return load_model(cfg.GRU_MODEL_PATH)


@st.cache_resource(show_spinner="Memuat tokenizer LSTM/GRU...")
def load_sequence_tokenizer():
    if not cfg.TOKENIZER_PATH.exists():
        return None
    with open(cfg.TOKENIZER_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_sequence_config():
    if not cfg.SEQUENCE_CONFIG_PATH.exists():
        return {"max_sequence_length": 128}
    with open(cfg.SEQUENCE_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Memuat model IndoBERT...")
def load_indobert_model_and_tokenizer():
    if not (cfg.INDOBERT_MODEL_DIR / "config.json").exists():
        return None, None
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(str(cfg.INDOBERT_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(cfg.INDOBERT_MODEL_DIR))
    model.eval()
    return model, tokenizer


@st.cache_resource(show_spinner=False)
def load_indobert_inference_config():
    if not cfg.INDOBERT_INFERENCE_CONFIG_PATH.exists():
        return {"max_length_indobert": 128}
    with open(cfg.INDOBERT_INFERENCE_CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_label_mapping():
    if not cfg.LABEL_MAPPING_PATH.exists():
        return cfg.DEFAULT_LABEL_MAPPING
    with open(cfg.LABEL_MAPPING_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k): v for k, v in raw.items()}


def get_models_status():
    """Cek ketersediaan tiap artefak model — dipakai untuk banner status di UI."""
    return {
        "Model LSTM": cfg.LSTM_MODEL_PATH.exists(),
        "Model GRU": cfg.GRU_MODEL_PATH.exists(),
        "Tokenizer LSTM/GRU": cfg.TOKENIZER_PATH.exists(),
        "Model IndoBERT": (cfg.INDOBERT_MODEL_DIR / "config.json").exists(),
    }


def all_models_ready():
    return all(get_models_status().values())
