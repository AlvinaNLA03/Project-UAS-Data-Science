## INFORMASI PROYEK

**Judul Proyek:**  
Analisis Pola Persebaran Catatan Keanekaragaman Hayati di Indonesia Menggunakan Metode Clustering.

**Nama Mahasiswa:** <br> 1.Alvina Nur L.A <br> 2.Julyo Firnanda <br> 3.Nadia Tifara S   
**NIM:** <br> (244311003) <br> (244311016) <br> (244311022)  
**Program Studi:** Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin S.Kom,M.Kom  
**Tahun Akademik:** 2026/5  
**Link GitHub Repository:** [https://github.com/AlvinaNLA03/Project-UAS-Data-Science.git]  
**Link Video Pembahasan:** URL Video (YouTube/Drive)  
**SDG yang Dipilih:** SDG 15 - Life on Land (Ekosistem Daratan)  
**Target SDG yang Relevan:** Target 15.5 – Perlindungan habitat alami, penghentian kehilangan keanekaragaman hayati, dan perlindungan spesies terancam punah.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Indonesia memiliki keanekaragaman hayati yang tinggi, baik dari kelompok tumbuhan maupun hewan. Keanekaragaman tersebut tersebar di berbagai wilayah dengan karakteristik lingkungan yang berbeda-beda. Informasi mengenai keberadaan spesies menjadi salah satu hal penting dalam mendukung kegiatan pemantauan dan pelestarian keanekaragaman hayati.

Namun, data mengenai kemunculan spesies yang tersedia belum tentu menggambarkan kondisi keanekaragaman hayati secara merata di seluruh Indonesia. Hal ini dapat disebabkan oleh perbedaan intensitas pengamatan, lokasi penelitian, serta kelengkapan dokumentasi spesies di setiap wilayah. Akibatnya, diperlukan analisis untuk mengetahui bagaimana pola persebaran catatan spesies berdasarkan wilayah dan waktu.

Penelitian Setiawan (2022) membahas kondisi keanekaragaman hayati Indonesia serta berbagai permasalahan yang dihadapi dalam upaya konservasinya. Sementara itu, Sanjaya et al. (2017) menunjukkan bahwa layanan web GBIF dapat dimanfaatkan untuk memperoleh informasi keanekaragaman tumbuhan di Indonesia. Hal ini menjadi salah satu dasar pemilihan GBIF sebagai sumber data dalam project ini.

Project ini menggunakan data kemunculan spesies dari Global Biodiversity Information Facility (GBIF) dengan cakupan wilayah Indonesia dan periode pengamatan 2015–2025. Data yang diperoleh akan diolah berdasarkan lokasi dan tahun pengamatan untuk menghasilkan karakteristik berupa jumlah catatan kemunculan, jumlah spesies, jumlah famili, serta komposisi kelompok organisme.

Selanjutnya, pendekatan Unsupervised Learning dengan metode clustering digunakan untuk mengelompokkan wilayah berdasarkan kesamaan karakteristik catatan keanekaragaman hayati. Tiga model yang direncanakan adalah K-Means sebagai baseline, Gaussian Mixture Model (GMM) sebagai model lanjutan, dan Deep Embedded Clustering (DEC) sebagai model deep learning.

Hasil analisis akan disajikan melalui dashboard interaktif yang menampilkan persebaran catatan spesies, perubahan jumlah catatan dari tahun ke tahun, serta hasil pengelompokan wilayah. Dashboard ini diharapkan dapat membantu pengguna memahami pola dokumentasi keanekaragaman hayati di Indonesia sebagai informasi pendukung kegiatan pemantauan dan konservasi.

**Contoh referensi (berformat APA/IEEE):**
> <br> 1. Setiawan (2022), Keanekaragaman Hayati Indonesia: Masalah dan Upaya Konservasinya. <br> 2. Sanjaya et al. (2017), Pemanfaatan Layanan Web Keanekaragaman untuk Pengelolaan Informasi Tumbuhan Obat Indonesia. <br> 3. Turnip dan Fitriana (2023), Clustering Kabupaten Berdasarkan Luas Hutan Menggunakan Metode K-Means di Provinsi Jawa Tengah.
**[Jelaskan konteks dan latar belakang proyek]**

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 15 – Life on Land (Ekosistem Daratan). |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | Target 15.5, yaitu mengambil tindakan untuk mengurangi degradasi habitat alami, menghentikan kehilangan keanekaragaman hayati, serta melindungi spesies yang terancam punah. |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Indonesia memiliki keanekaragaman hayati yang tinggi, tetapi dokumentasi kemunculan spesies belum merata berdasarkan lokasi dan waktu pengamatan. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Machine Learning digunakan untuk menemukan pola dan mengelompokkan wilayah berdasarkan karakteristik catatan kemunculan spesies menggunakan metode clustering. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | Menghasilkan informasi mengenai pola persebaran catatan spesies, jumlah spesies yang tercatat, dan karakteristik kelompok wilayah. Hasilnya dapat menjadi informasi pendukung pemantauan keanekaragaman hayati. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | Memperhatikan ketimpangan data pengamatan, kelengkapan informasi spesies, dan perlindungan lokasi spesies yang sensitif. Jumlah catatan tidak dianggap sebagai jumlah populasi sebenarnya. |

**Sumber ide:** [Ide project ini berasal dari ketertarikan pada permasalahan keanekaragaman hayati di Indonesia dan untuk memahami pola persebaran flora dan fauna dengan memanfaatkan data terbuka.Data dari GBIF dipilih karena menyediakan informasi kemunculan spesies yang memiliki atribut lokasi dan waktu pengamatan sehingga dapat dimanfaatkan untuk analisis menggunakan Machine Learning.]

### 2.3 Ringkasan Alur Lifecycle Proyek
Project ini akan dikerjakan menggunakan tahapan Machine Learning Lifecycle L-M-O-P. Pada tahap Learning Problem (L), dilakukan identifikasi permasalahan, pemilihan SDG, pengumpulan dataset GBIF, dan pengolahan data kemunculan spesies. Selanjutnya, tahap Model Design (M) dilakukan dengan merancang tiga model clustering, yaitu K-Means, Gaussian Mixture Model, dan Deep Embedded Clustering. Pada tahap Optimization (O), dilakukan pengaturan parameter dan proses pelatihan model untuk memperoleh hasil pengelompokan yang baik. Terakhir, tahap Predict & Evaluate (P) dilakukan dengan membandingkan hasil ketiga model menggunakan metrik evaluasi clustering. Hasil terbaik kemudian digunakan sebagai dasar pembuatan dashboard interaktif. Apabila hasil evaluasi belum sesuai, proses akan diperbaiki melalui tahapan sebelumnya.

**[Tulis ringkasan alur lifecycle proyek Anda]**

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements
<br> 1.Catatan kemunculan spesies flora dan fauna di Indonesia memiliki persebaran yang berbeda-beda berdasarkan wilayah dan tahun pengamatan. <br> 2.Diperlukan analisis untuk mengetahui karakteristik keanekaragaman spesies yang tercatat pada setiap wilayah berdasarkan jumlah catatan, jumlah spesies, dan kelompok organisme. <br> 3.Belum dilakukan pengelompokan wilayah berdasarkan kesamaan karakteristik catatan kemunculan spesies menggunakan pendekatan clustering pada rancangan project ini.

**Contoh (universal):**
1. Model perlu mampu memprediksi nilai target dengan akurasi tinggi
2. Sistem harus dapat mengidentifikasi pola pada citra secara otomatis
3. Dataset memiliki noise sehingga perlu preprocessing yang tepat
4. Dibutuhkan model deep learning yang mampu belajar representasi fitur kompleks

**[Tulis problem statements Anda di sini]**

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | Menghasilkan label cluster yang menunjukkan kelompok unit wilayah berdasarkan kesamaan karakteristik catatan kemunculan spesies. Setiap unit data mewakili satu grid geografis pada satu tahun pengamatan. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | Memperoleh kelompok data dengan karakteristik yang mirip di dalam cluster dan perbedaan yang baik antarcluster. Model dievaluasi menggunakan Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Score. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | Data kemunculan spesies dari GBIF Indonesia dengan atribut nama spesies, kelompok taksonomi, tahun pengamatan, latitude, dan longitude. Data mentah akan diolah menjadi data tabular berdasarkan grid wilayah dan tahun pengamatan. |

### 3.3 Goals

Tujuan harus spesifik, terukur, dan selaras dengan problem statement.
**Contoh tujuan:**
1. Membangun model ML untuk memprediksi variabel target dengan akurasi > 80%
2. Mengukur performa tiga pendekatan model (baseline, advanced, deep learning)
3. Menentukan model terbaik berdasarkan metrik evaluasi yang relevan
4. Menghasilkan sistem yang dapat bekerja secara reproducible

> Sertakan minimal satu goal yang menunjukkan kontribusi terhadap target SDG yang dipilih (Bab 2.2).

**[Tulis goals Anda di sini]**

### 3.4 Solution Approach  **[M]**

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:
#### **Model 1 – Baseline Model**
Model sederhana sebagai pembanding dasar.
**Pilihan model:**
- Linear Regression (untuk regresi)
- Logistic Regression (untuk klasifikasi)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes

**[Jelaskan model baseline yang Anda pilih dan alasannya]**

#### **Model 2 – Advanced / ML Model**
Model machine learning yang lebih kompleks.
**Pilihan model:**
- Random Forest
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Support Vector Machine (SVM)
- Ensemble methods
- Clustering (K-Means, DBSCAN) - untuk unsupervised
- PCA / dimensionality reduction (untuk preprocessing)

**[Jelaskan model advanced yang Anda pilih dan alasannya]**

#### **Model 3 – Deep Learning Model (WAJIB)**
Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**
**A. Tabular Data:**
- Multilayer Perceptron (MLP) / Neural Network
- Minimum: 2 hidden layers
- Contoh: prediksi harga, klasifikasi binary/multiclass

**B. Image Data:**
- CNN sederhana (minimum 2 convolutional layers) **ATAU**
- Transfer Learning (ResNet, VGG, MobileNet, EfficientNet) - **recommended**
- Contoh: klasifikasi gambar, object detection

**C. Text Data:**
- LSTM/GRU (minimum 1 layer) **ATAU**
- Embedding + Dense layers **ATAU**
- Pre-trained model (BERT, DistilBERT, Word2Vec)
- Contoh: sentiment analysis, text classification

**D. Time Series:**
- LSTM/GRU untuk sequential prediction
- Contoh: forecasting, anomaly detection

**E. Recommender Systems:**
- Neural Collaborative Filtering (NCF)
- Autoencoder-based Collaborative Filtering
- Deep Matrix Factorization

**Minimum Requirements untuk Deep Learning:**
- ✅ Model harus training minimal 10 epochs
- ✅ Harus ada plot loss dan accuracy/metric per epoch
- ✅ Harus ada hasil prediksi pada test set
- ✅ Training time dicatat (untuk dokumentasi)

**Tidak Diperbolehkan:**
- ❌ Copy-paste kode tanpa pemahaman
- ❌ Model tidak di-train (hanya define arsitektur)
- ❌ Tidak ada evaluasi pada test set

**[Jelaskan model deep learning yang Anda pilih dan alasannya]**

---

## 4. DATA UNDERSTANDING  **[L]**
### 4.1 Informasi Dataset
**Sumber Dataset:**  
[https://www.gbif.org/occurrence/search?country=ID&has_coordinate=true]

**Deskripsi Dataset:**
- Jumlah baris (rows): 2.022.875
- Jumlah kolom (columns/features): 50
- Tipe data: Tabular
- Ukuran dataset: 240 MB
- Format file: CSV 

### 4.2 Deskripsi Fitur
Jelaskan setiap fitur/kolom yang ada dalam dataset.
**Contoh tabel:**
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| gbifID | Integer | Identitas unik catatan kemunculan spesies. |1,2,3 |
| kingdom | Categorical | Kelompok taksonomi tingkat kingdom, digunakan untuk komposisi organisme. | Animalia, Plantae |
| phylum | Categorical | Filum organisme, informasi taksonomi pendukung. | Chordata, Tracheophyta |
| class | Categorical | Kelas taksonomi, digunakan untuk deskripsi dan penghitungan jumlah kelas unik. | Aves, Magnoliopsida |
| order | Categorical | Ordo organisme,informasi taksonomi pendukung. | Magnoliales, Coraciiformes, Charadriiformes, Passeriformes, Galliformes  |
| family | Categorical | Famili organisme,digunakan menghitung kekayaan famili. | Annonaceae, Alcedinidae, Turnicidae, Rhipiduridae, Phasianidae  |
| genus | Categorical | Genus (marga) organisme, tingkat taksonomi di bawah famili dan di atas spesies. Informasi taksonomi pendukung | Disepalum, Todiramphus, Turnix, Rhipidura, Arborophila  |
| species | Categorical | Nama spesies organisme yang tercatat dalam dataset | Disepalum rawagambut, Todiramphus chloris, Turnix suscitator, Rhipidura leucophrys, Arborophila javanica |
| taxonRank | Categorical | ingkat taksonomi dari catatan, digunakan untuk memilih catatan tingkat spesies. | SPECIES |
| countryCode | Categorical | Kode negara tempat catatan organisme berasal. | ID |
| stateProvince | Categorical | Informasi provinsi atau wilayah administratif dari catatan GBIF. | Sumatera Province, Sulawesi, Maluku, Jawa |
| occurrenceStatus | Categorical  | Status kemunculan organisme pada catatan. | DETECTED |
| decimalLatitude | Float | Koordinat lintang lokasi pengamatan. | -1.771, 0.473, -0.414, 0.915, -7.159 |
| decimalLongitude | Float | Koordinat bujur lokasi pengamatan. | 104.202, 121.437, 121.866, 127.548, 107.431 |
| coordinateUncertaintyInMeters | Float | Perkiraan tingkat ketidakpastian koordinat dalam satuan meter. | 100.0 (jika tersedia) |
| depth | Float | Kedalaman lokasi jika dicatat, dapat membantu mengidentifikasi catatan perairan. | tidak tersedia |
| day | Float | Hari saat pengamatan atau pencatatan dilakukan. | 30.000, 28.000, 18.000, 24.000, 18.000 |
| month | Float | Bulan saat pengamatan atau pencatatan dilakukan. | 11.000, 10.000, 6.000, 5.000 |
| year | Integer | Tahun pengamatan, digunakan untuk analisis temporal. | 2020, 2023 |
| basisOfRecord | Categorical | Dasar atau jenis bukti pencatatan organisme. | MATERIAL_CITATION, HUMAN_OBSERVATION |
| individualCount | Float | Jumlah individu jika dicatat oleh sumber data. | 1.000, 2.000, 3.000 |
| issue | Categorical | Penanda isu kualitas data dari GBIF jika tersedia. | OCCURRENCE_STATUS_INFERRED_FROM_INDIVIDUAL_COUNT;GEODETIC_DATUM_ASSUMED_WGS84;CONTINENT_DERIVED_... ,COORDINATE_ROUNDED;GEODETIC_DATUM_ASSUMED_WGS84;CONTINENT_DERIVED_FROM_COORDINATES;TAXON_CONCEPT... |
**[Buat tabel deskripsi fitur Anda di sini]**

### 4.3 Kondisi Data

Jelaskan kondisi dan permasalahan data:

- **Missing Values:** Ada, Terdapat missing values pada beberapa kolom. Nilai kosong tertinggi terdapat pada kolom depth sebesar 99,56%, coordinateUncertaintyInMeters sebesar 79,37%, dan individualCount sebesar 42,51%.
- **Duplicate Data:** Tidak, Jumlah duplikat pada kedua pemeriksaan adalah 0.
- **Outliers:** Ada, ditemukan nilai ekstrem (outliers) pada kolom individualCount sebanyak 108.101 data, dengan batas atas IQR sebesar 8,50. Nilai tersebut menunjukkan adanya catatan dengan jumlah individu yang jauh lebih tinggi dibandingkan sebagian besar data lainnya. Namun, nilai ekstrem tidak otomatis dihapus karena masih berpotensi memberikan informasi yang relevan. Kolom individualCount juga tidak digunakan sebagai fitur utama dalam proses clustering.
- **Imbalanced Data:** Ada, Kingdom Animalia mendominasi dengan 1.809.359 catatan (89,44%), sedangkan kingdom lainnya sebesar 10,56%. Rasio kelas target tidak diterapkan karena penelitian menggunakan metode clustering.
- **Noise:** Terdapat potensi noise berupa informasi yang tidak lengkap, terutama pada kolom depth (99,56%), coordinateUncertaintyInMeters (79,37%), dan individualCount (42,51%).
- **Data Quality Issues:** Terdapat beberapa kolom dengan data kosong, terutama depth, coordinateUncertaintyInMeters, dan individualCount. Selain itu, jumlah catatan antar-kelompok taksonomi tidak merata. Namun, tidak ditemukan data duplikat maupun kesalahan pada koordinat dan rentang tahun yang diperiksa.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Data dibagi menggunakan GroupShuffleSplit berdasarkan blok spasial untuk menghindari kemiripan lokasi. Imputasi dan standardisasi hanya menggunakan data training guna mencegah data leakage.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**
- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot


#### Visualisasi 1: Tren jumlah catatan kemunculan spesies
<img src="/IMG/Tren jumlah catatan kemunculan spesies.png" width="300" alt="grafik">

**Insight:**  
Grafik menunjukkan bahwa jumlah catatan kemunculan spesies mengalami perubahan selama periode 2015–2025. Kenaikan jumlah catatan pada tahun tertentu menunjukkan meningkatnya dokumentasi keanekaragaman hayati, sedangkan penurunan menunjukkan berkurangnya catatan yang tercatat pada tahun tersebut. Hal ini menggambarkan bahwa intensitas pendataan keanekaragaman hayati di Indonesia berbeda-beda setiap tahunnya, bukan menunjukkan perubahan jumlah populasi spesies secara langsung.

#### Visualisasi 2: Grafik kelas taksonomi

<img src="/IMG/Grafik_10 kelas taksonomi.png" width="300" alt="grafik">

**Insight:**  
Grafik menunjukkan bahwa catatan keanekaragaman hayati paling banyak berasal dari kelas Aves, diikuti oleh Insecta dan Teleostei. Hal ini menunjukkan bahwa dokumentasi keanekaragaman hayati dalam dataset GBIF Indonesia lebih banyak ditemukan pada kelompok burung, serangga, dan ikan. Sementara itu, kelas lainnya memiliki jumlah catatan yang lebih sedikit sehingga persebaran dokumentasi antar kelas taksonomi belum merata.

#### Visualisasi 3: Grafik nilai stateProvince

<img src="/IMG/Grafik_15 nilai stateProvince.png" width="300" alt="grafik">


**Insight:**  
Grafik memperlihatkan bahwa jumlah data keanekaragaman hayati di setiap wilayah berbeda-beda. Ada wilayah yang memiliki catatan lebih banyak, sementara wilayah lainnya memiliki catatan yang lebih sedikit. Artinya, pendataan keanekaragaman hayati belum merata di seluruh wilayah Indonesia. Namun, nama wilayah pada dataset tetap perlu diperiksa karena belum tentu semuanya menggunakan nama provinsi resmi.

---

## 5. DATA PREPARATION  **[L]**

Data cleaning dilakukan pada catatan kemunculan GBIF sebelum catatan dikelompokkan menjadi unit grid-tahun. Notebook memilih kolom yang diperlukan untuk identitas catatan, taksonomi, negara, status kemunculan, koordinat, tahun, ketidakpastian koordinat, dan kedalaman. Setelah data dibaca, proses pembersihan dilakukan sebagai berikut.

1. **Handling missing values (penanganan nilai kosong).** Kolom `species`, `decimalLatitude`, `decimalLongitude`, dan `year` merupakan kolom inti. Baris yang tidak memiliki salah satu nilai tersebut dihapus dengan `dropna()`, dan nama spesies yang kosong setelah `strip()` juga dihapus. Sementara itu, nilai kosong pada `kingdom`, `class`, dan `family` tidak langsung menghapus baris, tetapi diisi dengan label `Unknown` agar informasi catatan tetap dapat digunakan saat agregasi. Kolom `depth` memiliki **5.824 nilai terisi** dan **1.683.733 nilai kosong** (sekitar **99,66%** kosong dari 1.689.557 catatan setelah cleaning). Kolom `depth` tidak dipakai sebagai fitur clustering sehingga nilai kosongnya tidak diimputasi. Jika terdapat nilai kosong atau tak hingga pada sembilan fitur numerik model, penanganannya dilakukan pada tahap transformasi dengan median imputer yang di-fit hanya pada data training (Subbab 5.3).
2. **Removing duplicates (penghapusan duplikasi).** Duplikasi dihapus berdasarkan identitas unik `gbifID` menggunakan `drop_duplicates(subset='gbifID', keep='first')`. Dengan demikian, satu ID catatan hanya dipertahankan satu kali dan kemunculan pertama dipilih. Notebook juga menyusun `cleaning_log.csv` untuk mencatat jumlah baris yang dikeluarkan pada setiap tahap. Namun, angka penghapusan per tahap tidak terlihat pada ekspor HTML Colab yang tersedia sehingga tidak dicantumkan sebagai angka dalam laporan.
3. **Handling outliers (pemeriksaan pencilan).** Notebook tidak menerapkan metode deteksi pencilan statistik seperti IQR atau Z-score. Penanganan yang dilakukan berupa pemeriksaan batas koordinat global: latitude harus berada pada rentang −90 sampai 90 dan longitude pada rentang −180 sampai 180. Tahun juga dibatasi pada periode penelitian **2015–2025**. Output notebook menunjukkan rentang latitude setelah cleaning sebesar **−49,345 sampai 19,43845** dan longitude **−155,88567 sampai 144,9**. Walaupun rentang tersebut berada dalam batas koordinat global, rentangnya belum membuktikan bahwa seluruh titik benar-benar berada di daratan Indonesia. Notebook mencatat bahwa `countryCode = ID` bukan pengganti pemeriksaan poligon daratan; verifikasi lanjutan dengan batas pulau/daratan Indonesia masih diperlukan. Jadi, laporan ini tidak menyatakan bahwa pencilan geografis sudah sepenuhnya dihapus.
4. **Data type conversion (konversi tipe data).** Kolom teks seperti `kingdom`, `class`, `family`, `species`, `taxonRank`, `countryCode`, `occurrenceStatus`, dan `basisOfRecord` diubah menjadi tipe string dan dirapikan menggunakan `strip()` untuk menghilangkan spasi di awal maupun akhir. Kolom `decimalLatitude`, `decimalLongitude`, `year`, `coordinateUncertaintyInMeters`, dan `depth` dikonversi ke tipe numerik menggunakan `pd.to_numeric(errors='coerce')`. Nilai yang tidak dapat dikonversi akan menjadi `NaN` dan kemudian ditangani sesuai aturan kelengkapan data. Setelah penyaringan rentang tahun, kolom `year` diubah menjadi integer.
5. **Penyaringan catatan.** Jika kolom tersedia, catatan dibatasi pada `countryCode = ID`. Jika nilai `PRESENT` terdapat pada kolom `occurrenceStatus`, hanya catatan dengan status `PRESENT` yang dipertahankan. Jika `taxonRank` tersedia, hanya catatan dengan tingkat taksonomi `SPECIES` yang digunakan. Selain itu, baris dengan nama spesies kosong, koordinat di luar batas global, atau tahun di luar periode kajian dihapus.

Dengan aturan tersebut, notebook menjaga agar catatan yang digunakan memiliki informasi spesies, koordinat, dan tahun yang diperlukan untuk pembentukan grid. Nilai taksonomi yang kosong tetap dipertahankan sebagai `Unknown`, sedangkan kolom `depth` yang sangat banyak kosong dibiarkan karena tidak termasuk fitur model.

### 5.2 Feature Engineering
Data cleaning dilakukan pada catatan kemunculan GBIF sebelum catatan dikelompokkan menjadi unit grid-tahun. Notebook memilih kolom yang diperlukan untuk identitas catatan, taksonomi, negara, status kemunculan, koordinat, tahun, ketidakpastian koordinat, dan kedalaman. Setelah data dibaca, proses pembersihan dilakukan sebagai berikut.

1. **Handling missing values (penanganan nilai kosong).** Kolom `species`, `decimalLatitude`, `decimalLongitude`, dan `year` merupakan kolom inti. Baris yang tidak memiliki salah satu nilai tersebut dihapus dengan `dropna()`, dan nama spesies yang kosong setelah `strip()` juga dihapus. Sementara itu, nilai kosong pada `kingdom`, `class`, dan `family` tidak langsung menghapus baris, tetapi diisi dengan label `Unknown` agar informasi catatan tetap dapat digunakan saat agregasi. Kolom `depth` memiliki **5.824 nilai terisi** dan **1.683.733 nilai kosong** (sekitar **99,66%** kosong dari 1.689.557 catatan setelah cleaning). Kolom `depth` tidak dipakai sebagai fitur clustering sehingga nilai kosongnya tidak diimputasi. Jika terdapat nilai kosong atau tak hingga pada sembilan fitur numerik model, penanganannya dilakukan pada tahap transformasi dengan median imputer yang di-fit hanya pada data training (Subbab 5.3).
2. **Removing duplicates (penghapusan duplikasi).** Duplikasi dihapus berdasarkan identitas unik `gbifID` menggunakan `drop_duplicates(subset='gbifID', keep='first')`. Dengan demikian, satu ID catatan hanya dipertahankan satu kali dan kemunculan pertama dipilih. Notebook juga menyusun `cleaning_log.csv` untuk mencatat jumlah baris yang dikeluarkan pada setiap tahap. Namun, angka penghapusan per tahap tidak terlihat pada ekspor Colab yang tersedia sehingga tidak dicantumkan sebagai angka dalam laporan.
3. **Handling outliers (pemeriksaan pencilan).** Notebook tidak menerapkan metode deteksi pencilan statistik seperti IQR atau Z-score. Penanganan yang dilakukan berupa pemeriksaan batas koordinat global: latitude harus berada pada rentang −90 sampai 90 dan longitude pada rentang −180 sampai 180. Tahun juga dibatasi pada periode penelitian **2015–2025**. Output notebook menunjukkan rentang latitude setelah cleaning sebesar **−49,345 sampai 19,43845** dan longitude **−155,88567 sampai 144,9**. Walaupun rentang tersebut berada dalam batas koordinat global, rentangnya belum membuktikan bahwa seluruh titik benar-benar berada di daratan Indonesia. Notebook mencatat bahwa `countryCode = ID` bukan pengganti pemeriksaan poligon daratan; verifikasi lanjutan dengan batas pulau/daratan Indonesia masih diperlukan. Jadi, laporan ini tidak menyatakan bahwa pencilan geografis sudah sepenuhnya dihapus.
4. **Data type conversion (konversi tipe data).** Kolom teks seperti `kingdom`, `class`, `family`, `species`, `taxonRank`, `countryCode`, `occurrenceStatus`, dan `basisOfRecord` diubah menjadi tipe string dan dirapikan menggunakan `strip()` untuk menghilangkan spasi di awal maupun akhir. Kolom `decimalLatitude`, `decimalLongitude`, `year`, `coordinateUncertaintyInMeters`, dan `depth` dikonversi ke tipe numerik menggunakan `pd.to_numeric(errors='coerce')`. Nilai yang tidak dapat dikonversi akan menjadi `NaN` dan kemudian ditangani sesuai aturan kelengkapan data. Setelah penyaringan rentang tahun, kolom `year` diubah menjadi integer.
5. **Penyaringan catatan.** Jika kolom tersedia, catatan dibatasi pada `countryCode = ID`. Jika nilai `PRESENT` terdapat pada kolom `occurrenceStatus`, hanya catatan dengan status `PRESENT` yang dipertahankan. Jika `taxonRank` tersedia, hanya catatan dengan tingkat taksonomi `SPECIES` yang digunakan. Selain itu, baris dengan nama spesies kosong, koordinat di luar batas global, atau tahun di luar periode kajian dihapus.

Dengan aturan tersebut, notebook menjaga agar catatan yang digunakan memiliki informasi spesies, koordinat, dan tahun yang diperlukan untuk pembentukan grid. Nilai taksonomi yang kosong tetap dipertahankan sebagai `Unknown`, sedangkan kolom `depth` yang sangat banyak kosong dibiarkan karena tidak termasuk fitur model.

### 5.3 Data Transformation

Transformasi dilakukan agar fitur memiliki bentuk dan skala yang sesuai untuk K-Means, Gaussian Mixture Model (GMM), dan Deep Embedded Clustering (DEC).

1. **Encoding kategori.** Notebook tidak menerapkan Label Encoding atau One-Hot Encoding sebagai langkah terpisah pada input model. Informasi kategori kingdom terlebih dahulu diringkas menjadi lima proporsi numerik melalui tabulasi silang (`pd.crosstab`), sehingga dapat digunakan sebagai fitur clustering.
2. **Log transformation.** Empat fitur hitungan, yaitu `total_records`, `species_richness`, `family_richness`, dan `class_richness`, ditransformasi menggunakan `np.log1p()`. Transformasi ini mengurangi kemencengan distribusi pada fitur hitungan.
3. **Pemeriksaan nilai tak hingga.** Nilai `inf` dan `-inf` pada matriks fitur diganti menjadi `NaN` agar dapat ditangani pada tahap imputasi.
4. **Imputasi missing value.** `SimpleImputer(strategy='median')` digunakan untuk mengganti nilai kosong pada fitur numerik dengan median fitur dari data training.
5. **Standardisasi.** `StandardScaler` digunakan untuk menstandardisasi sembilan fitur agar perbedaan skala tidak membuat fitur dengan rentang besar mendominasi perhitungan jarak atau pembentukan cluster.
6. **Pencegahan data leakage.** Imputer dan scaler hanya di-fit pada data training. Data validation dan test hanya menjalani `transform()` menggunakan parameter yang diperoleh dari training. Tidak ada MinMaxScaler atau normalisasi min-max pada notebook ini.

Setelah transformasi, ukuran matriks yang dihasilkan adalah training **(4.744, 9)**, validation **(1.505, 9)**, dan test **(1.216, 9)**.

### 5.4 Data Splitting

Pembagian data menggunakan **GroupShuffleSplit** berdasarkan blok spasial, bukan random split per baris atau stratified split. Strategi ini dipilih karena proyek merupakan unsupervised learning tanpa label kelas target dan karena grid yang berdekatan sebaiknya tidak tersebar ke subset yang berbeda.

Blok geografis dibentuk dari titik tengah grid menggunakan ukuran blok **2°**. Notebook menjalankan pembagian pertama dengan `test_size=0.30` dan `random_state=42`, sehingga sekitar 70% sampel masuk training dan 30% menjadi data sementara. Data sementara kemudian dibagi dua dengan `test_size=0.50` menjadi validation dan test. Karena pemisahan dilakukan berdasarkan kelompok blok spasial, persentase aktual mengikuti jumlah anggota blok dan tidak harus tepat sama dengan rasio nominal.

| Subset | Jumlah sampel | Persentase aktual |
|---|---:|---:|
| Training | 4.744 | 63,55% |
| Validation | 1.505 | 20,16% |
| Test | 1.216 | 16,29% |
| **Total** | **7.465** | **100,00%** |

Notebook memvalidasi bahwa blok spasial pada training, validation, dan test tidak saling tumpang tindih. `random_state=42` digunakan agar pembagian dapat direproduksi. Test set disimpan untuk evaluasi akhir pada tahap evaluasi model; validation digunakan untuk pengembangan atau pemilihan model pada tahap berikutnya.

> **Penting:** Test set hanya digunakan **sekali** pada tahap P (evaluasi akhir). Tuning pada tahap O hanya boleh memakai validation set / cross-validation. Fit scaler/encoder hanya pada data training untuk menghindari data leakage.

### 5.5 Data Balancing (jika diperlukan)


### 5.6 Ringkasan Data Preparation

| Komponen | Apa yang dilakukan | Mengapa penting | Bagaimana implementasinya |
|---|---|---|---|
| Data cleaning | Menangani nilai kosong, menghapus duplikasi `gbifID`, memeriksa pencilan koordinat/tahun, mengonversi tipe data, dan menyaring catatan Indonesia berstatus sesuai kriteria | Menjaga catatan yang masuk ke agregasi tetap lengkap dan konsisten; mencegah data kosong atau tidak valid merusak pembentukan grid | Pandas: `fillna("Unknown")`, `dropna()`, `drop_duplicates(subset="gbifID")`, `pd.to_numeric(errors="coerce")`, `strip()`, serta filter negara, status, taxon rank, koordinat, dan tahun |
| Feature engineering | Membentuk grid 0,5° dan agregasi grid-tahun; membuat fitur jumlah, kekayaan taksonomi, serta proporsi kingdom | Mengubah catatan individual menjadi unit analisis numerik yang sesuai untuk clustering | NumPy dan Pandas: `floor()`, `groupby().agg()`, `pd.crosstab()`, serta seleksi 9 fitur |
| Data transformation | Mengubah skala hitungan, mengimputasi missing value, dan menstandardisasi fitur | Mengurangi kemencengan distribusi, menangani nilai kosong, dan menyetarakan skala fitur | `np.log1p()`, `SimpleImputer(strategy='median')`, dan `StandardScaler()`; fit hanya pada training |
| Data splitting | Membagi unit grid-tahun menjadi training, validation, dan test berdasarkan blok spasial 2° | Mengurangi kebocoran informasi spasial antar subset dan menyediakan data untuk pengembangan serta evaluasi | `GroupShuffleSplit`, `random_state=42`, serta pemeriksaan irisan blok antar subset |
| Data balancing | Tidak melakukan balancing | Tidak ada label kelas target pada clustering; distribusi asli catatan dipertahankan | Tidak menggunakan SMOTE, oversampling, atau undersampling |

**Kesimpulan.** Data preparation menghasilkan 7.465 unit grid-tahun dengan sembilan fitur numerik untuk proses clustering. Data telah dibersihkan, diagregasi, ditransformasi dengan `log1p()`, diimputasi menggunakan median, distandardisasi, dan dibagi berdasarkan blok spasial. Hasil preprocessing disimpan dalam bentuk file CSV, matriks fitur `.npy`, objek imputer dan scaler, daftar fitur, ringkasan split, serta log cleaning agar dapat digunakan kembali pada tahap Model Design.

**Catatan interpretasi.** `total_records` menunjukkan jumlah catatan kemunculan yang terdokumentasi pada GBIF, bukan jumlah populasi individu spesies di alam. Selain itu, koordinat perlu diverifikasi menggunakan poligon daratan Indonesia sebelum kesimpulan berbasis peta dibuat.


---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** K-Means Clustering (baseline) 
**Teori Singkat:**  
K-Means membagi data menjadi K cluster dengan meminimalkan jumlah kuadrat jarak Euclidean ke centroid cluster-nya.Lalu menetapkan setiap sampel ke centroid terdekat, dan menghitung ulang centroid sebagai rata-rata anggotanya, hingga konvergen. Karena hasil bergantung pada centroid awal, digunakan inisialisasi k-means++, yang memilih centroid awal agar saling berjauhan. Algoritma dijalankan 20 kali dengan inisialisasi berbeda, dan hasil dengan inersia terkecil dipilih 

**Alasan Pemilihan:**  
karena sederhana, cepat, mudah dijelaskan, dan cocok sebagai pembanding awal untuk fitur numerik yang sudah distandarisasi.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Clustering partisi (partitional), berbasis centroid, hard assignment, tanpa label (unsupervised).
- **Hypothesis space:** Model membagi ruang fitur yang terdiri dari 9 fitur numerik menjadi K = 4 cluster. Setiap cluster membentuk wilayah Voronoi yang bersifat konveks. Batas antarcluster ditentukan berdasarkan jarak terhadap centroid masing-masing cluster.
- **Inductive bias / asumsi:** K-Means mengasumsikan bahwa cluster cenderung berbentuk sferis, kompak, serta memiliki ukuran dan kepadatan yang relatif mirip. Selain itu, jarak Euclidean pada fitur yang telah distandarisasi dianggap dapat mengukur kemiripan antar data. Setiap sampel hanya dapat menjadi anggota satu cluster.
- **Implikasi terhadap dataset Anda:** Hasil clustering pada validation set menunjukkan distribusi anggota yang tidak seimbang, yaitu cluster 0 sebanyak 148 sampel, cluster 1 sebanyak 615 sampel, cluster 2 sebanyak 2 sampel, dan cluster 3 sebanyak 740 sampel. Ketimpangan ini menunjukkan bahwa hasil pengelompokan belum merata. Cluster 2 yang hanya memiliki 2 sampel perlu diperiksa lebih lanjut karena mungkin mewakili karakteristik data yang sangat berbeda atau sampel yang terpisah dari kelompok lainnya. Kondisi ini juga menunjukkan bahwa asumsi K-Means mengenai cluster yang memiliki ukuran dan kepadatan relatif mirip belum sepenuhnya tercermin pada hasil pengelompokan dataset.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.cluster import KMeans

# Membuat model K-Means awal dengan K = 4
model_awal = KMeans(
    n_clusters=4,
    n_init=20,
    max_iter=300,
    random_state=42
)

# Melatih model menggunakan data training
model_awal.fit(X_train)

# Melakukan prediksi pada data validation
label_awal = model_awal.predict(X_val) 
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** meminimalkan within-cluster sum of squares (inersia):

J = Σₖ Σ_{x∈Cₖ} ‖x − μₖ‖² 
**Parameter yang digunakan:**
| Parameter | Nilai | Keterangan |
|---|---|---|
| `n_clusters` | 2, 3, 4, 5, 6 | Jumlah cluster yang diuji saat tunning |
| `init` | `k-means++` | Metode inisialisasi centroid (default Scikit-learn) |
| `n_init` | 10 dan 20 | 10 pada cross-validation, 20 pada model awal dan model hasil tuning |
| `max_iter` | 300 | Batas maksismum iterasi |
| `random_state` | 42 | Menjaga hasil agar dapat direproduksi |

Proses tuning dilakukan untuk mencari jumlah cluster (K) terbaik dengan menggunakan metode pencarian sederhana (Grid Search).
#### 6.1.5 Hasil Awal  **[O → P]**

Evaluasi model awal K-Means dilakukan dengan menggunakan data validation sebanyak 1.505 grid-tahun. Model dilatih menggunakan data training sebanyak 4.744 grid-tahun dengan jumlah cluster awal sebanyak 4 (K = 4).

| Metrik | Nilai | Arah yang lebih baik |
|---|---|---|
| Silhouette | 0.5078 | Makin tinggi makin baik |
| Davies-Bouldin | 0.5290 | Makin rendah makin baik |
| Calinski-Harabasz | 1762.821 | Makin tinggi makin baik |

Inersia pada data training: 17.123,239.

### Distribusi Cluster pada Validation Set

| Cluster | Jumlah grid-tahun | Persentase |
|---|---|---|
| 0 | 148 | 9.8% |
| 1 | 615 | 40.9% |
| 2 | 2 | 0.1% |
| 3 | 740 | 49.2% |
| **Total** | **1505** | **100%** |

Berdasarkan hasil evaluasi, model K-Means awal memperoleh Silhouette Score sebesar 0,5078. Nilai tersebut menunjukkan adanya pemisahan cluster yang cukup, tetapi belum terlalu kuat. Davies-Bouldin Index sebesar 0,5290 dan Calinski-Harabasz Score sebesar 1762,821 digunakan sebagai metrik tambahan untuk menilai kualitas pengelompokan.

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Gaussian Mixture Model (GMM)  
**Teori Singkat:**  
Gaussian Mixture Model (GMM) merupakan algoritma unsupervised learning yang digunakan untuk mengelompokkan data berdasarkan kemiripan karakteristik. GMM menganggap data berasal dari gabungan beberapa distribusi Gaussian, sehingga setiap data memiliki probabilitas untuk masuk ke masing-masing cluster dan akan ditempatkan pada cluster dengan probabilitas tertinggi.

**Alasan Pemilihan:**  
GMM dipilih sebagai model advanced karena mampu mengelompokkan data dengan pola sebaran yang lebih fleksibel dibandingkan K-Means. Model ini juga dapat memberikan probabilitas keanggotaan setiap data terhadap cluster, sehingga hasil pengelompokan dapat dianalisis lebih lanjut.

**Keunggulan:**
- Dapat membentuk cluster dengan pola sebaran bentuk yang lebih fleksibel
- Menghasilkan probabilitas keanggotaan data pada setiap cluster
- Dapat digunakan untuk menemukan kelompok data berdasarkan karakteristik yang berbeda  

**Kelemahan:**
- Jumlah cluster harus ditentukan sebelum proses pelatihan
- Memiliki asumsi bahwa data dapat direpresentasikan mengunakan distribusi Gaussian
- Hasil clustering dapat dipengaruhi oleh pemilihan parameter dan proses inisialisasi

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** Model probabilistik berbasis campuran distribusi Gaussian (Gaussian Mixture Model).
- **Hypothesis space:** Kumpulan kemungkinan model yang dibentuk berdasarkan jumlah komponen Gaussian, bobot campuran, nilai rata-rata, dan matriks kovarians dari setiap komponen.
- **Inductive bias / asumsi:** GMM mengasumsikan bahwa data dapat dikelompokkan berdasarkan gabungan beberapa distribusi Gaussian. Setiap cluster memiliki karakteristik distribusi tertentu yang digunakan untuk menentukan keanggotaan data.
- **Perbandingan dengan baseline:** Dibandingkan K-Means yang mengelompokkan data berdasarkan jarak ke titik pusat (centroid), GMM menggunakan probabilitas dan matriks kovarians. Dengan demikian, GMM dapat menangkap pola cluster yang memiliki bentuk dan persebaran lebih beragam.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
```python
from sklearn.mixture import GaussianMixture

# Membuat model GMM awal
model_awal = GaussianMixture(
    n_components=4,
    covariance_type="full",
    reg_covar=1e-4,
    max_iter=200,
    n_init=1,
    random_state=42
)

# Melatih model menggunakan data training
model_awal.fit(X_train)

# Melakukan prediksi pada data validation
label_awal = model_awal.predict(X_val)
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter yang digunakan:**

| **Parameter** | **Nilai Model Awal** | **Variasi yang Diuji** | **Hasil Terbaik** |
|---|---|---|---|
| n_components | 4 | 3, 4, 5 | 5 |
| covariance_type | full | full, diag, tied, spherical | tied |
| max_iter | 200 | 100, 200, 300 | 300 |
| n_init | 1 | 1, 5 | 5 |
| reg_covar | 0.0001 | 0.0001, 0.001 | 0.001 |
| init_params | kmeans | kmeans (tetap) | kmeans |
| random_state | 42 | 42 (tetap) | 42 |



**Hyperparameter Tuning (WAJIB minimal 1 metode sederhana):**
- Metode: Grid Search sederhana
- Search space: n_components: 3, 4, 5, covariance_type: full, diag, tied, spherical,max_iter: 100, 200, 300, n_init: 1, 5, reg_covar: 0.0001, 0.001, init_params: kmeans, random_state: 42.
- Skema validasi: Menggunakan GroupKFold sebanyak 5 fold berdasarkan pengelompokan geografis dengan blok wilayah 2° pada data training.
- Best parameters: n_components: 5, covariance_type: tied, max_iter: 300, n_init: 5, reg_covar: 0.001, init_params: kmeans, random_state: 42.
- Skor validasi sebelum vs sesudah tuning: Model GMM awal menggunakan 4 komponen dan covariance type full, sedangkan model setelah tuning menggunakan 5 komponen dan covariance type tied beserta parameter terbaik lainnya.
  
#### 6.2.5 Kontrol Overfitting  **[O]**
Pengendalian kompleksitas model dilakukan dengan membatasi jumlah komponen Gaussian sebanyak empat dan menetapkan maksimum iterasi sebanyak 200. Selain itu, model hanya dilatih menggunakan data training, sedangkan data validation digunakan untuk mengevaluasi hasil clustering. Pembagian data berdasarkan blok geografis juga membantu mengurangi risiko kebocoran informasi antarwilayah.

#### 6.2.6 Hasil Model  **[O → P]**

Model Advanced GMM dilatih menggunakan data training dan kemudian diterapkan pada validation set untuk menghasilkan pengelompokan grid-tahun. Hasil prediksi menunjukkan kelompok wilayah berdasarkan kemiripan jumlah catatan, kekayaan taksonomi, serta komposisi kelompok kingdom.

#### 6.2.7 Perbandingan Awal Model Baseline vs. Advanced

| **Metrik Evaluasi** | **GMM Sebelum Tuning** | **GMM Setelah Tuning** |
|---|---:|---:|
| Silhouette Score | 0.1321 | 0.4664 |
| Davies-Bouldin Index | 1.7663 | 0.4440 |
| Calinski-Harabasz Index | 424.5667 | 1392.4817 |

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** MLP Autoencoder + K-Means latent

** (Centang) Jenis Deep Learning: **
- [x] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [x] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Pendekatan ini dipilih karena data proyek berbentuk tabular dan tidak memiliki label kelas. Autoencoder dapat mempelajari hubungan antarfitur melalui proses rekonstruksi, sedangkan K-Means pada ruang laten menghasilkan label cluster.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** MLP menggunakan beberapa layer neuron yang saling terhubung untuk mempelajari hubungan antarfitur. Model tidak memiliki asumsi khusus mengenai struktur gambar atau urutan waktu sehingga sesuai untuk data tabular. Autoencoder dilatih agar hasil keluaran mendekati data masukan.

**Hypothesis space:** Model menggunakan empat layer Dense dengan jumlah neuron 16, 8, 16, dan 9. Model memiliki total 593 parameter yang dapat dipelajari (trainable parameters).

**Deskripsi Layer:**

| No. | Layer        | Jumlah Neuron | Output Shape | Parameter |
| --- | ------------ | ------------: | ------------ | --------: |
| 1   | Input        | 9             | (None, 9)    | 0         |
| 2   | Dense 1      | 16            | (None, 16)   | 160       |
| 3   | Dense 2      | 8             | (None, 8)    | 136       |
| 4   | Dense 3      | 16            | (None, 16)   | 144       |
| 5   | Output Dense | 9             | (None, 9)    | 153       |
|     | **Total**    |               |              | **593**   |


Total parameters: 593
Trainable parameters: 593
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** 9  
**Preprocessing khusus untuk DL:**
- Menggunakan data hasil standardisasi dari Notebook 02 sehingga tidak perlu melakukan normalisasi ulang.
- Data diubah ke tipe numerik float32 sebelum digunakan dalam model.
- Augmentasi tidak diterapkan karena dataset berbentuk tabular. Penambahan atau perubahan data secara buatan berisiko mengubah karakteristik catatan keanekaragaman hayati.

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration:**

- Optimizer: Adam
- Learning rate: 0.001 (Exp-1) dan 0.0005 (Exp-2)
- Loss function: Mean Squared Error (MSE)
- Metrics: Mean Absolute Error (MAE)
- Batch size: 256
- Epochs: Maksimal 50 epoch
- Validation split: Menggunakan validation set terpisah dari Notebook 02
- Callbacks: EarlyStopping dan ModelCheckpoint
- Early Stopping: monitor val_loss, patience 5, min_delta 0.0001
- Regularisasi: Tidak menggunakan regularisasi eksplisit
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| **Eksperimen** | **Learning Rate** | **Batch Size** | **Regularisasi** | **Val Loss** | **Val Metric (MAE)** |
|----------------|------------------:|---------------:|------------------|-------------:|---------------------:|
| Exp-1          | 0.0010            | 256            | Tidak ada        | 0.010553     | 0.062694             |
| Exp-2          | 0.0005            | 256            | Tidak ada        | 0.151279     | 0.112683             |

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow/Keras 
```python
# Contoh kode TensorFlow/Keras
model = Sequential([
    Input(shape=(jumlah_fitur,)),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(16, activation="relu"),
    Dense(jumlah_fitur, activation="linear")
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

history = model.fit(
    X_train,
    X_train,
    validation_data=(X_val, X_val),
    epochs=20,
    batch_size=256,
    verbose=1
)
```

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
Waktu training model final adalah 17.65 detik dengan jumlah epoch sebanyak 50. Sementara itu, waktu training pada eksperimen pertama adalah 22.41 detik dan eksperimen kedua 13.65 detik.

**Computational Resource:**  
GPU

**Training History Visualization:**

**Contoh visualisasi yang WAJIB:**
1. **Training & Validation Loss** per epoch
   
<img src="/IMG/Training dan validation loss.png" width="300" alt="grafik">

3. **Training & Validation Accuracy/Metric** per epoch
<img src="/IMG/Training dan validation MAE.png" width="300" alt="grafik">


**Analisis Training:**
- Apakah model mengalami overfitting? Belum terlihat indikasi overfitting yang kuat karena Training Loss dan Validation Loss sama-sama menurun serta memiliki selisih yang sangat kecil pada epoch terbaik.
- Apakah model sudah converge? Belum sepenuhnya, karena Validation Loss terbaik masih diperoleh pada epoch terakhir, yaitu epoch ke-50, dan kurva masih menunjukkan penurunan.
- Apakah perlu lebih banyak epoch? Ya, dapat dicoba menambah epoch untuk melihat apakah performa model masih bisa meningkat.
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)? Learning rate 0.001 memberikan hasil lebih baik dibandingkan 0.0005 karena menghasilkan Validation Loss sebesar 0.010553 dan MAE sebesar 0.062694 pada eksperimen pertama.

#### 6.3.7 Model Summary
```
Model: "sequential_2"

Layer (type)       Output Shape       Param #
================================================
dense_8 (Dense)    (None, 16)         160
dense_9 (Dense)    (None, 8)          136
dense_10 (Dense)   (None, 16)         144
dense_11 (Dense)   (None, 9)          153
================================================
Total params:          593 (2.32 KB)
Trainable params:      593 (2.32 KB)
Non-trainable params:    0 (0.00 B)
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

**Pada penelitian ini, kami menggunakan metode unsupervised learning dengan teknik clustering. Oleh karena itu, metrik evaluasi yang digunakan berfokus pada kualitas hasil pengelompokan data, bukan pada ketepatan prediksi seperti pada klasifikasi.**

#### **Untuk Clustering:**
- **Silhouette Score: Digunakan untuk mengukur seberapa baik suatu data berada di dalam kelompoknya dibandingkan dengan kelompok lain. Nilai yang semakin tinggi menunjukkan bahwa cluster semakin baik dan terpisah dengan jelas.**
- **Davies-Bouldin Index: Digunakan untuk mengukur tingkat kemiripan antarcluster berdasarkan jarak dan penyebaran data. Nilai yang semakin rendah menunjukkan bahwa cluster semakin baik karena data dalam kelompok lebih rapat dan antarkelompok lebih terpisah.**
- **Calinski-Harabasz Index: Digunakan untuk membandingkan penyebaran data antarkelompok dengan penyebaran data di dalam kelompok. Nilai yang semakin tinggi menunjukkan kualitas cluster yang semakin baik.**

**Selain ketiga metrik tersebut, kami juga menggunakan Mean Squared Error (MSE) dan Mean Absolute Error (MAE) untuk mengevaluasi hasil rekonstruksi pada model MLP Autoencoder. Kedua metrik ini digunakan untuk melihat seberapa besar perbedaan antara data asli dengan data hasil rekonstruksi. Hasilnya dilaporkan secara terpisah dan tidak digunakan sebagai penilaian utama kualitas clustering.**

**Justifikasi pemilihan metrik: Metrik tersebut dipilih karena sesuai dengan tujuan penelitian Bab 3.2, yaitu mengelompokkan data biodiversitas berdasarkan wilayah dan tahun pengamatan. Silhouette Score, Davies-Bouldin Index, dan Calinski-Harabasz Index digunakan untuk menilai kualitas cluster dari segi pemisahan dan kerapatan data.

Accuracy tidak digunakan karena dataset tidak memiliki label kelas sebenarnya (ground truth) dan penelitian ini termasuk unsupervised learning. Evaluasi dilakukan dengan membandingkan tiga model, yaitu K-Means, GMM, dan MLP Autoencoder + K-Means menggunakan sembilan fitur yang sama pada data test.** 

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
- Silhouette Score: 0.54014
- Davies-Bouldin Index: 0.43932
- Calinski-Harabasz Index: 1032.65234
```

**Confusion Matrix / Visualization:**  
1. **Distribusi Cluster Test – K-Means Tuned
   
   <img width="1050" height="600" alt="image" src="https://github.com/user-attachments/assets/06e21ad0-5098-483a-803b-a78979d53500" />
   
2. **PCA Test – K-Means
   
   <img width="1050" height="750" alt="image" src="https://github.com/user-attachments/assets/0c49a41b-ad68-41a8-aafd-9ec6b12d175b" />
   
3. **Persebaran Cluster Test – K-Means
   
   <img width="1050" height="750" alt="image" src="https://github.com/user-attachments/assets/d61f231a-dd9f-4776-983e-e47ecc13e74a" />


#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**
```
- Silhouette Score: 0.46911
- Davies-Bouldin Index: 0.57727
- Calinski-Harabasz Index: 562.82550
```

**Confusion Matrix / Visualization:**  
1. **Distribusi Cluster Test – GMM Tuned
   
   <img width="1050" height="600" alt="image" src="https://github.com/user-attachments/assets/5b8d0221-1d07-453a-85cb-3f93ad49ae07" />

2. **PCA Test – GMM
   
   <img width="1050" height="750" alt="image" src="https://github.com/user-attachments/assets/b56894a0-518b-4a14-b158-d174e967d99b" />

3. **Persebaran Cluster Test – GMM
   
   <img width="1050" height="750" alt="image" src="https://github.com/user-attachments/assets/b036a6fc-f422-4253-8e04-c3bce114b7a2" />


**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
- Silhouette Score: 0.51693
- Davies-Bouldin Index: 0.55574
- Calinski-Harabasz Index: 1103.44641
```

**Confusion Matrix / Visualization:**  
1. **Distribusi Cluster Test – MLP Autoencoder + K-Means
   
   <img width="1050" height="600" alt="image" src="https://github.com/user-attachments/assets/4c7cd08a-ea8d-408b-a135-fc29dadc522b" />
   
2. **PCA Test – MLP Autoencoder + K-Means
   
   <img width="1050" height="750" alt="image" src="https://github.com/user-attachments/assets/c15b0f81-d9dc-4ca1-9162-0c5272a572b7" />
   
3. **Persebaran Cluster Test – MLP Autoencoder + K-Means
   <img width="1200" height="750" alt="image" src="https://github.com/user-attachments/assets/5cba8d48-b633-4ef6-a6b8-d3ed4cd77238" />


**Training History:**  
1. **Training & Validation Loss** per epoch
   
<img src="/IMG/Training dan validation loss.png" width="300" alt="grafik">

2. **Training & Validation Accuracy/Metric** per epoch
<img src="/IMG/Training dan validation MAE.png" width="300" alt="grafik">

**Test Set Predictions:**  
[Tampilkan minimal 5 contoh prediksi benar dan salah]

| **Model** | **Silhouette Score** | **Davies-Bouldin Index** | **Calinski-Harabasz Index** | **Training Time** | **Inference Time** |
|---|---:|---:|---:|---:|---:|
| Baseline (K-Means) | 0.54014 | 0.43932 | 1032.65234 | 0.20025 s | 0.00061 s |
| Advanced (GMM) | 0.46911 | 0.57727 | 562.82550 | 1.06310 s | 0.00115 s |
| Deep Learning (MLP Autoencoder + K-Means) | 0.51693 | 0.55574 | 1103.44641 | 13.70411 s | 0.14997 s |

**Visualisasi Perbandingan:**  
[Insert bar chart atau plot perbandingan metrik]

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
K-Means tetap menjadi model terbaik karena memperoleh Silhouette tertinggi dan Davies-Bouldin terendah. Namun, MLP  Autoencoder + K-Means memperoleh Calinski-Harabasz tertinggi.

2. **Perbandingan dengan Baseline:**  
GMM mengalami peningkatan cukup besar setelah tuning diperbarui. Hasilnya sekarang lebih baik daripada hasil GMM pada evaluasi sebelumnya, meskipun masih belum mengungguli K-Means.

4. **Trade-off:**  
K-Means tetap paling efisien dari sisi waktu training dan inference. Deep Learning membutuhkan waktu lebih lama, tetapi menghasilkan nilai Calinski-Harabasz tertinggi.
5. **Error Analysis:**  
Masih terdapat beberapa data yang sulit dikelompokkan karena memiliki karakteristik mirip dengan cluster lain. K-Means memiliki pemisahan cluster yang lebih baik dibandingkan model lainnya.

6. **Overfitting/Underfitting & Generalization Gap:**  
Hasil validation dan test menunjukkan perbedaan nilai yang relatif kecil. Namun, overfitting atau underfitting belum dapat dipastikan karena evaluasi clustering pada data training belum dilakukan.
7. **Kesesuaian Inductive Bias:**  
K-Means paling sesuai dengan pola data karena memiliki nilai Silhouette tertinggi (0,5401) dan Davies-Bouldin terendah (0,4393). MLP unggul pada Calinski-Harabasz, sedangkan GMM memiliki hasil evaluasi lebih rendah dibandingkan kedua model lainnya.

| Model | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |
|---|---:|---:|---:|
| K-Means Tuned | **0.54014** | **0.43932** | 1032.65234 |
| GMM Tuned | 0.46911 | 0.57727 | 562.82550 |
| MLP Autoencoder + K-Means | 0.51693 | 0.55574 | **1103.44641** |

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)
Hasil evaluasi menunjukkan bahwa K-Means Tuned menjadi model terbaik berdasarkan nilai Silhouette dan Davies-Bouldin. GMM juga mengalami peningkatan setelah proses tuning, sedangkan MLP Autoencoder unggul pada nilai Calinski-Harabasz. Hasil tersebut digunakan sebagai bahan evaluasi untuk menentukan model yang digunakan pada tahap berikutnya, yaitu K-Means Tuned sebagai model utama dashboard.

### 7.4 Analisis Hasil

**1. Model Terbaik**

Berdasarkan hasil evaluasi, K-Means menjadi model terbaik karena memperoleh Silhouette Score sebesar 0.54014, Davies-Bouldin Index sebesar 0.43932, dan Calinski-Harabasz Index sebesar 1032.65234. Hasil tersebut menunjukkan bahwa K-Means mampu membentuk cluster yang lebih baik dibandingkan GMM dan MLP Autoencoder + K-Means.

**2. Perbandingan dengan Baseline**

Dibandingkan K-Means sebagai baseline, MLP Autoencoder + K-Means memperoleh hasil yang cukup mendekati, tetapi belum mampu meningkatkan kualitas clustering. Sementara itu, GMM memperoleh nilai evaluasi yang lebih rendah. Dengan demikian, penggunaan model yang lebih kompleks belum tentu menghasilkan clustering yang lebih baik pada dataset ini.

**3. Trade-off**

Setiap model memiliki kelebihan dan kekurangan. GMM memiliki waktu training paling singkat, yaitu 0.29268 detik, tetapi kualitas clustering-nya paling rendah. K-Means membutuhkan waktu 0.62841 detik dan menghasilkan kualitas clustering terbaik. Sementara itu, MLP Autoencoder + K-Means membutuhkan waktu paling lama, yaitu 13.51952 detik, karena harus melakukan proses pembelajaran dan ekstraksi fitur sebelum clustering. Dari hasil tersebut, K-Means memberikan keseimbangan terbaik antara kualitas clustering dan waktu komputasi.

**4. Error Analysis**

Pada clustering, kesalahan tidak dapat dinilai menggunakan prediksi benar atau salah karena tidak tersedia label kelas sebenarnya. Oleh karena itu, analisis dilakukan terhadap data dengan nilai Silhouette rendah atau negatif. Data tersebut menunjukkan bahwa posisinya sulit dipisahkan dari cluster lain karena memiliki karakteristik yang berdekatan.

Pada model MLP Autoencoder + K-Means, beberapa sampel dengan nilai Silhouette terendah adalah:

| Grid ID | Tahun | Cluster | Silhouette |
|---|---:|---:|---:|
| -12_212 | 2022 | 3 | -0.34654 |
| -2_245 | 2020 | 0 | -0.30555 |
| 4_199 | 2024 | 0 | -0.30110 |
| -14_222 | 2024 | 0 | -0.28664 |
| 4_197 | 2022 | 0 | -0.28613 |

**5. Overfitting/Underfitting & Generalization Gap**

Berdasarkan perbandingan validation dan test, nilai Silhouette ketiga model mengalami peningkatan pada test set. MLP Autoencoder + K-Means memiliki selisih Silhouette paling kecil, yaitu 0.00826, sehingga hasilnya relatif konsisten antara validation dan test.

Namun, notebook belum menghitung metrik clustering pada training set. Oleh karena itu, kesimpulan overfitting atau underfitting belum dapat ditentukan secara menyeluruh. Hasil validation dan test hanya menunjukkan bahwa performa clustering relatif terjaga pada data yang belum digunakan saat pelatihan.

**6. Kesesuaian Inductive Bias**

Setiap model memiliki asumsi atau karakteristik yang berbeda. K-Means mengelompokkan data berdasarkan jarak ke pusat cluster dan cenderung cocok untuk kelompok yang relatif kompak. Hasil evaluasi menunjukkan bahwa asumsi ini cukup sesuai dengan pola data yang digunakan.

GMM mengasumsikan data berasal dari beberapa distribusi Gaussian. Namun, hasil evaluasinya lebih rendah dibandingkan model lain. Hal ini menunjukkan bahwa asumsi distribusi Gaussian yang digunakan belum mampu menggambarkan pola data dengan baik.

Sementara itu, MLP Autoencoder + K-Means menggunakan Autoencoder untuk meringkas sembilan fitur menjadi delapan dimensi sebelum dikelompokkan. Hasilnya cukup baik dan mendekati K-Means, tetapi prosesnya membutuhkan waktu lebih lama.

Secara keseluruhan, hasil penelitian menunjukkan bahwa K-Means menjadi pendekatan yang paling sesuai untuk melakukan clustering data biodiversitas pada penelitian ini.

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
K-Means Tuned.

**Alasan:**  
K-Means memperoleh nilai Silhouette tertinggi sebesar 0,54014 dan Davies-Bouldin terendah sebesar 0,43932. Hasil tersebut menunjukkan bahwa K-Means memiliki pemisahan cluster yang lebih baik dibandingkan model lainnya.

**Pencapaian Goals:**  
Tujuan proyek untuk mengelompokkan pola persebaran catatan keanekaragaman hayati di Indonesia berhasil dicapai. Hasil clustering dapat digunakan untuk melihat perbedaan pola pencatatan keanekaragaman hayati berdasarkan wilayah dan tahun.
### 8.2 Key Insights

**Insight dari Data:**
- Catatan keanekaragaman hayati memiliki persebaran yang tidak merata antarwilayah.
- Jumlah catatan dapat berbeda pada setiap wilayah dan tahun.
- Data yang digunakan menggambarkan pola pencatatan, bukan jumlah populasi keanekaragaman hayati sebenarnya.

**Insight dari Modeling:**
- K-Means menghasilkan pemisahan cluster terbaik berdasarkan Silhouette dan Davies-Bouldin.
- MLP Autoencoder + K-Means memperoleh nilai Calinski-Harabasz tertinggi.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | Menggunakan data GBIF Indonesia tahun 2015–2025. | Data perlu dipahami dan dibersihkan sebelum digunakan. |
| **M** – Model Design | Membandingkan K-Means, GMM, dan MLP Autoencoder + K-Means. | Setiap model memiliki hasil yang berbeda. |
| **O** – Optimization | Melakukan tuning parameter pada model. | Pengaturan parameter dapat memengaruhi hasil clustering. |
| **P** – Predict & Evaluate | Memilih K-Means sebagai model utama. | Evaluasi beberapa metrik membantu menentukan model yang sesuai. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Proyek ini dapat membantu melihat pola persebaran catatan keanekaragaman hayati di Indonesia sehingga wilayah dengan pencatatan yang berbeda dapat lebih mudah dikenali.

**Kontribusi terhadap SDGs:**  
Proyek ini mendukung SDG 15 (Life on Land), khususnya dalam penyediaan informasi terkait keanekaragaman hayati di Indonesia. Namun, hasilnya masih terbatas pada analisis catatan yang tersedia dan belum dapat menggambarkan kondisi populasi spesies secara langsung.

**Pembelajaran yang didapat:**  
Melalui proyek ini, kami belajar mengolah data, melakukan clustering, membandingkan beberapa model, melakukan tuning, serta mengevaluasi hasil untuk menentukan model yang paling sesuai.
---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [x] Mengumpulkan lebih banyak data
- [x] Menambah variasi data
- [x] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [X] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [X] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [x] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 04_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── src/                  # script modular
├── models/               # model tersimpan
├── reports/figures/
├── requirements.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (misal 42) di semua library
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning
- [X] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
