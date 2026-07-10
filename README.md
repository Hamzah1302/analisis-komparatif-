# Prototype Sidang Skripsi — Analisis Komparatif LSTM, GRU, dan IndoBERT

Prototype aplikasi web (Streamlit) untuk demonstrasi hasil penelitian:
**"Analisis Komparatif LSTM, GRU, dan IndoBERT untuk Klasifikasi Sentimen
Bahasa Indonesia Terkait Kebijakan PPKM."**

## 1. Struktur Folder

```
prototype_ppkm_sentiment/
├── app.py                          # Halaman Beranda (entry point)
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml                 # Tema warna (putih/biru/abu-abu)
├── utils/
│   ├── config.py                   # Path & konstanta
│   ├── preprocessing.py            # Pipeline preprocessing (identik notebook)
│   ├── noise.py                    # Fungsi injeksi noise (robustness)
│   ├── model_loader.py             # Loader model dengan caching
│   ├── inference.py                # Fungsi prediksi terpadu 3 model
│   ├── dashboard_data.py           # Loader hasil evaluasi (CSV)
│   └── style.py                    # CSS kustom
├── pages/
│   ├── 1_🔍_Analisis_Sentimen.py
│   ├── 2_🧪_Simulasi_Robustness.py
│   ├── 3_📊_Dashboard_Hasil.py
│   └── 4_📁_Upload_Dataset.py
├── models/                         # ⚠️ ISI SENDIRI — lihat bagian 2
│   ├── sequence_models/
│   │   ├── best_lstm_model.keras
│   │   ├── best_gru_model.keras
│   │   ├── tokenizer_lstm_gru.pkl
│   │   └── sequence_input_config.json
│   ├── indobert_model/
│   ├── indobert_inference_config.json
│   └── label_mapping.json
└── results/                        # ⚠️ ISI SENDIRI — lihat bagian 2
    ├── all_models_test_comparison.csv
    ├── all_models_efficiency_comparison.csv
    ├── all_models_robustness_clean_vs_noisy.csv
    ├── all_models_robustness_breakdown_per_noise_type.csv
    ├── comparative_final_summary.csv
    ├── comparative_recommendation_table.csv
    └── figures/
        └── *confusion_matrix*.png
```

## 2. Menyiapkan Model & Hasil Evaluasi

Folder `models/` dan `results/` sengaja dikosongkan karena bobot model tidak
mungkin dikirim lewat chat. Untuk mengisinya:

1. Buka kembali notebook penelitian Anda (`skripsi_final_fixedd.ipynb`).
2. Jalankan seluruh tahap training (Tahap 8 LSTM, Tahap 9 GRU, Tahap 10/13
   IndoBERT) sampai selesai.
3. Tambahkan cell baru di akhir notebook berisi kode
   **"TAHAP EKSTRA — EXPORT ARTEFAK UNTUK PROTOTYPE STREAMLIT"**
   (kode ini sudah diberikan terpisah di chat).
4. Jalankan cell tersebut. Cell ini akan membuat folder
   `05_prototype_assets/` beserta file zip `prototype_assets.zip` di
   `BASE_DIR` Google Drive Anda, dengan struktur `models/` dan `results/`
   yang **sama persis** dengan yang dibutuhkan project ini.
5. Download `prototype_assets.zip`, extract, lalu salin/timpa folder
   `models/` dan `results/` hasil extract ke root project prototype ini.

Jika model belum tersedia, aplikasi tetap bisa dibuka — halaman Beranda akan
menampilkan status "belum ditemukan" untuk tiap model, dan halaman yang
membutuhkan model akan menampilkan peringatan alih-alih error.

## 3. Menjalankan Prototype

```bash
cd prototype_ppkm_sentiment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser, biasanya di `http://localhost:8501`.

## 4. Fitur Aplikasi

| Halaman | Fitur |
|---|---|
| Beranda | Judul, deskripsi, tujuan penelitian, arsitektur sistem, status model |
| Analisis Sentimen | Input kalimat → prediksi 3 model, confidence score, probabilitas per kelas, tabel perbandingan, visualisasi pipeline preprocessing |
| Simulasi Robustness | Pilih jenis noise (typo, slang, mixed language, repeated characters, abbreviation, combined) → bandingkan prediksi clean vs noisy |
| Dashboard Hasil | Metric card model terbaik per aspek, grafik interaktif (accuracy/precision/recall/F1/efisiensi/robustness), confusion matrix per model, tabel ranking & rekomendasi, download hasil |
| Upload Dataset | Upload CSV → prediksi batch 3 model → distribusi prediksi → download hasil |

## 5. Kustomisasi

- Ganti `RESEARCHER_NAME`, `STUDENT_ID`, `INSTITUTION_NAME` di
  `utils/config.py` dengan identitas Anda.
- Warna tema bisa diubah di `.streamlit/config.toml` dan `utils/style.py`.
- Jika struktur folder model/hasil Anda berbeda, sesuaikan path di
  `utils/config.py`.

## 6. Catatan Penting

- Preprocessing (`utils/preprocessing.py`) dan fungsi noise
  (`utils/noise.py`) direplikasi **persis** dari notebook penelitian agar
  hasil prediksi prototype konsisten dengan hasil evaluasi di notebook.
  Jangan mengubah logikanya tanpa menyesuaikan notebook.
- Model dimuat dengan `st.cache_resource` sehingga hanya di-load sekali
  selama server berjalan (bukan setiap kali tombol ditekan).
- Untuk demo sidang di laptop tanpa GPU, IndoBERT tetap bisa berjalan di
  CPU (lebih lambat, tapi tetap berfungsi).
