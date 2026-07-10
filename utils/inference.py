"""
Fungsi inferensi terpadu untuk LSTM, GRU, dan IndoBERT.
Mengukur waktu inferensi per model dan mengembalikan prediksi + confidence
+ probabilitas seluruh kelas dalam format yang seragam.
"""

import time

import numpy as np

from utils import config as cfg
from utils import model_loader as ml
from utils.preprocessing import preprocess_pipeline, prepare_noisy_text_for_model


def _softmax(x):
    x = np.array(x, dtype=np.float64)
    e = np.exp(x - np.max(x))
    return e / e.sum()


def _get_class_order():
    label_mapping = ml.load_label_mapping()
    return [label_mapping[k] for k in sorted(label_mapping.keys(), key=int)]


def _format_result(probs, class_order, elapsed_ms):
    probs = np.array(probs, dtype=float)
    pred_idx = int(np.argmax(probs))
    return {
        "prediction": class_order[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(class_order, probs)},
        "inference_time_ms": elapsed_ms,
    }


def predict_lstm_gru(text_preprocessed, model, tokenizer, max_sequence_length):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    start = time.time()
    seq = tokenizer.texts_to_sequences([text_preprocessed])
    pad = pad_sequences(seq, maxlen=max_sequence_length, padding="post", truncating="post")
    probs = model.predict(pad, verbose=0)[0]
    elapsed_ms = (time.time() - start) * 1000
    return probs, elapsed_ms


def predict_indobert(text_preprocessed, model, tokenizer, max_length):
    import torch

    start = time.time()
    inputs = tokenizer(
        text_preprocessed,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**inputs).logits[0].numpy()
    probs = _softmax(logits)
    elapsed_ms = (time.time() - start) * 1000
    return probs, elapsed_ms


def run_all_models(raw_text, use_full_preprocessing=True):
    """
    Menjalankan prediksi LSTM, GRU, IndoBERT untuk satu kalimat input.

    use_full_preprocessing=True  -> pipeline lengkap (case folding, cleaning,
        normalisasi, stopword removal, stemming) — dipakai halaman Analisis
        Sentimen biasa.
    use_full_preprocessing=False -> pipeline ringan (case folding + cleaning
        saja) — dipakai Simulasi Robustness supaya noise yang diuji tidak
        ikut ternetralkan oleh normalisasi/stopword-removal/stemming.

    Mengembalikan (text_preprocessed, results_dict, missing_models_list).
    """
    class_order = _get_class_order()

    if use_full_preprocessing:
        text_preprocessed = preprocess_pipeline(raw_text)["text_preprocessed"]
    else:
        text_preprocessed = prepare_noisy_text_for_model(raw_text)

    results = {}
    missing = []

    tokenizer = ml.load_sequence_tokenizer()
    seq_cfg = ml.load_sequence_config()
    max_seq_len = seq_cfg.get("max_sequence_length", 128)

    lstm_model = ml.load_lstm_model()
    if lstm_model is not None and tokenizer is not None:
        probs, ms = predict_lstm_gru(text_preprocessed, lstm_model, tokenizer, max_seq_len)
        results["LSTM"] = _format_result(probs, class_order, ms)
    else:
        missing.append("LSTM")

    gru_model = ml.load_gru_model()
    if gru_model is not None and tokenizer is not None:
        probs, ms = predict_lstm_gru(text_preprocessed, gru_model, tokenizer, max_seq_len)
        results["GRU"] = _format_result(probs, class_order, ms)
    else:
        missing.append("GRU")

    indobert_model, indobert_tokenizer = ml.load_indobert_model_and_tokenizer()
    indobert_cfg = ml.load_indobert_inference_config()
    max_len_indobert = indobert_cfg.get("max_length_indobert", 128)

    if indobert_model is not None and indobert_tokenizer is not None:
        probs, ms = predict_indobert(text_preprocessed, indobert_model, indobert_tokenizer, max_len_indobert)
        results["IndoBERT"] = _format_result(probs, class_order, ms)
    else:
        missing.append("IndoBERT")

    return text_preprocessed, results, missing


def best_model_by_confidence(results):
    if not results:
        return None
    return max(results.items(), key=lambda kv: kv[1]["confidence"])[0]
