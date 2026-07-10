Taruh isi folder `models/` hasil export dari notebook penelitian di sini
(lihat README.md di root project, bagian "Menyiapkan Model & Hasil Evaluasi").

Struktur yang diharapkan:
sequence_models/best_lstm_model.keras
sequence_models/best_gru_model.keras
sequence_models/tokenizer_lstm_gru.pkl
sequence_models/sequence_input_config.json
indobert_model/ (config.json, model.safetensors atau pytorch_model.bin, tokenizer files, dst.)
indobert_inference_config.json
label_mapping.json
