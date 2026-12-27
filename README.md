# Risiko Pertanian: MLP vs TabNet (Streamlit)

## Jalankan lokal (Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py
# 🌾 AgriRisk AI: Klasifikasi Risiko Pertanian (MLP vs TabNet)

Dashboard Streamlit untuk mengklasifikasikan risiko pertanian ke dalam empat kategori (**Low, Moderate, High, Critical**) berdasarkan karakteristik lahan, teknologi, lingkungan, dan penggunaan sumber daya. Dua model dibandingkan: **Multi-Layer Perceptron (MLP)** dan **TabNet**.

> **Catatan:** Aplikasi ini adalah prototipe penelitian dan belum layak dijadikan dasar keputusan pertanian nyata.

## 📌 Fitur Aplikasi

| Halaman | Fungsi |
|---|---|
| Overview | Ringkasan dataset, model, dan distribusi kelas |
| Risk prediction | Prediksi satu data, probabilitas per kelas, dan atensi fitur TabNet |
| Batch prediction | Prediksi banyak data dari CSV dan unduh hasilnya |
| Model evaluation | Classification report, confusion matrix, F1 per kelas, waktu training |
| About project | Penjelasan alur dan batasan proyek |

## 📊 Dataset

- **Jumlah data:** 75.000 baris, 36 kolom
- **Target:** `risk_category`
- **Fitur dipakai:** 21 (13 numerik, 8 kategorikal)

| Kelas | Proporsi |
|---|---|
| Moderate | 78,74% |
| High | 17,01% |
| Low | 4,09% |
| Critical | 0,16% |

### Fitur numerik
`year`, `farm_size_hectares`, `ai_adoption_score`, `mechanization_index`, `iot_sensor_density_per_ha`, `drone_usage_hours_per_month`, `satellite_monitoring_score`, `avg_temperature_c`, `annual_rainfall_mm`, `soil_moisture_percent`, `fertilizer_kg_per_ha`, `pesticide_litre_per_ha`, `water_use_m3_per_ha`

### Fitur kategorikal
`region`, `country`, `crop`, `farm_type`, `soil_type`, `irrigation_type`, `ai_system_used`, `technology_stack`

### Kolom yang dibuang
`record_id`, `recommended_action`, `climate_stress_index`, `disease_risk_score`, `pest_risk_score`, `yield_ton_per_ha`, `production_tons`, `yield_forecast_next_year_ton_per_ha`, `operational_cost_usd_per_ha`, `market_price_usd_per_ton`, `revenue_usd`, `profit_usd`, `carbon_emission_kgco2e_per_ha`, `sustainability_score`

`record_id` hanya penanda baris. Kolom lainnya dikeluarkan untuk mengurangi risiko *target leakage*.

## ⚙️ Alur Pemodelan

1. Data dibagi menjadi train, validation, dan test secara *stratified* (`random_state=42`).
2. *Random oversampling* diterapkan **hanya pada data train**, sebelum preprocessing.
3. Preprocessing:

| Tahap | MLP | TabNet |
|---|---|---|
| Numerik | Imputasi median + StandardScaler | Imputasi median + StandardScaler |
| Kategorikal | Imputasi "Unknown" + One-Hot Encoding | Imputasi "Unknown" + Ordinal Encoding |

4. Kedua model dilatih, lalu dievaluasi pada data test.

## 🧠 Arsitektur Model

**MLP** (input 100 dimensi setelah encoding):

    Input (100)
    → Linear 256 → BatchNorm → ReLU → Dropout 0.3
    → Linear 128 → BatchNorm → ReLU → Dropout 0.3
    → Linear 64  → BatchNorm → ReLU → Dropout 0.2
    → Linear 4   → Softmax

**TabNet** memakai mekanisme *attention* untuk memilih fitur secara bertahap. Bobot atensinya ditampilkan di halaman prediksi.

## 📈 Hasil Evaluasi (Data Test)

| Metrik | MLP | TabNet |
|---|---|---|
| Accuracy | 50,3% | 51,3% |
| F1 macro | 0,353 | 0,320 |
| Recall macro | 0,545 | 0,452 |
| F1 weighted | 0,555 | 0,572 |
| Waktu training | 83 detik | 519 detik |

MLP lebih baik pada F1 dan recall macro serta lebih cepat dilatih. TabNet sedikit lebih tinggi pada accuracy dan F1 weighted.

## 📁 Struktur Folder

    agri-streamlit/
    ├── app.py               # Aplikasi Streamlit (semua halaman)
    ├── model_service.py     # Memuat model dan menjalankan prediksi
    ├── requirements.txt     # Daftar pustaka
    ├── README.md
    ├── .streamlit/
    │   └── config.toml      # Tema dan batas upload (20 MB)
    ├── assets/
    │   ├── style.css        # Gaya tampilan
    │   └── logo.svg
    └── models/              # Model, preprocessor, metadata, dan hasil evaluasi

## 🚀 Menjalankan di Lokal

Gunakan **Python 3.12**.

    python -m venv .venv

    # Windows
    .venv\Scripts\activate
    # Linux / macOS
    source .venv/bin/activate

    pip install -r requirements.txt
    streamlit run app.py

Aplikasi terbuka di `http://localhost:8501`.

## 🧪 Cara Menggunakan

**Prediksi satu data**
1. Buka **Risk prediction**.
2. Isi tiga bagian form (nilai awal numerik memakai median data latih).
3. Klik **Analyze risk**.

**Prediksi batch**
1. Buka **Batch prediction** dan unduh contoh CSV.
2. Isi data dengan 21 kolom fitur yang sama.
3. Unggah file, lihat hasilnya, lalu unduh.
4. Jika CSV memiliki kolom `risk_category`, akurasi dan confusion matrix ikut dihitung.

## ☁️ Hosting di Streamlit Community Cloud

1. Upload seluruh isi folder ke repo GitHub, termasuk `models/`, `assets/`, dan `.streamlit/`.
2. Buka share.streamlit.io, lalu pilih **Create app**.
3. Pilih repo dan file utama `app.py`.
4. Di **Advanced settings**, pilih Python 3.12.
5. Klik **Deploy**.

## 🛠️ Troubleshooting

| Masalah | Solusi |
|---|---|
| "Model gagal dimuat" | Pastikan semua file di `models/` ikut ter-upload |
| Error saat memuat `.joblib` | Gunakan `scikit-learn==1.6.1` |
| Instalasi `torch` gagal | Pastikan memakai Python 3.12 |
| Kolom CSV dianggap kurang | Samakan nama kolom dengan contoh CSV |

## ⚠️ Keterbatasan

- Accuracy masih di bawah *baseline* menebak "Moderate" untuk semua data (sekitar 79%).
- Data kelas Critical sangat sedikit (18 data test), sehingga skornya kurang stabil.
- *Confidence* adalah probabilitas dari model, bukan jaminan kebenaran.
- Bobot atensi TabNet tidak menunjukkan hubungan sebab akibat.
## Hosting di Streamlit Community Cloud
1. Upload seluruh isi folder ini (termasuk `models/` dan `.streamlit/`) ke repo GitHub.
2. Buka share.streamlit.io, pilih Create app, lalu pilih repo dan `app.py`.
3. Di Advanced settings, pilih Python 3.12, lalu Deploy.
