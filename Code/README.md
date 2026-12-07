# Dashboard Streamlit — Clustering Biodiversitas GBIF Indonesia

Dashboard hasil proyek clustering catatan kemunculan biodiversitas Indonesia dari data GBIF periode 2015–2025.

## Isi dashboard

1. **Ringkasan** — jumlah sampel, pembagian data, dan model terbaik.
2. **Eksplorasi Data** — tren catatan, distribusi spesies, dan pratinjau subset.
3. **Hasil Clustering** — ukuran cluster, profil fitur, peta, dan visualisasi PCA.
4. **Evaluasi Model** — Silhouette, Davies-Bouldin, Calinski-Harabasz, waktu training/inference.
5. **Analisis Cluster** — sampel Silhouette rendah, ketidakpastian GMM, dan reconstruction error MLP.
6. **Peta & Wilayah** — peta interaktif data test dan peta label hasil clustering.
7. **Kesimpulan** — temuan utama dan batasan interpretasi.

## Menjalankan di Windows (VS Code)

1. Ekstrak ZIP ini.
2. Buka folder `dashboard_streamlit_gbif` di VS Code.
3. Pilih **Terminal → New Terminal**.
4. Jalankan perintah berikut satu per satu:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Dashboard akan terbuka di browser. Bila tidak terbuka otomatis, ketik alamat yang muncul di terminal, biasanya `http://localhost:8501`.

## Menjalankan di macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Catatan

- Satu sampel adalah satu kombinasi grid geografis 0,5° × 0,5° dan tahun.
- Model: K-Means, Gaussian Mixture Model (GMM), dan MLP Autoencoder + K-Means di ruang laten.
- Evaluasi clustering menggunakan Silhouette, Davies-Bouldin, dan Calinski-Harabasz; tidak menggunakan accuracy/precision/recall/F1 karena tidak tersedia label ground truth.
- Jumlah catatan GBIF menunjukkan observasi terdokumentasi, bukan populasi organisme yang sebenarnya.
- Dashboard membaca hasil evaluasi yang sudah disimpan. Dashboard tidak melatih ulang model.

## Struktur folder

```text
dashboard_streamlit_gbif/
├── app.py
├── requirements.txt
├── README.md
├── data/       # CSV hasil preparation dan evaluasi
└── assets/     # peta, PCA, dan grafik hasil proyek
```
