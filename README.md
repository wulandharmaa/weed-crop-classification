# Klasifikasi Gulma vs Tanaman

Aplikasi web berbasis deep learning yang mengklasifikasikan citra bibit tanaman ke dalam 12 spesies (3 tanaman budidaya dan 9 gulma) serta memberikan rekomendasi apakah suatu area perlu disemprot herbisida.

## Deskripsi Proyek

### Latar Belakang
Gulma bersaing dengan tanaman budidaya dalam memperebutkan air, cahaya, dan unsur hara sehingga menurunkan hasil panen. Cara konvensional yang umum dilakukan adalah menyemprotkan herbisida atau pupuk secara merata ke seluruh lahan. Cara ini membuang bahan kimia, meningkatkan biaya, dan berisiko merusak tanaman budidaya maupun lingkungan. Penyemprotan presisi (*precision spraying*) hanya menangani area yang terdapat gulma, sehingga membutuhkan sistem yang mampu membedakan gulma dan tanaman budidaya secara otomatis dan akurat. Proyek ini membangun komponen pengenalan pada sistem tersebut menggunakan klasifikasi citra.

### Tujuan
1. Membangun model klasifikasi citra berbasis deep learning yang mampu membedakan **12 spesies bibit** (3 tanaman budidaya dan 9 gulma) secara otomatis.
2. Membandingkan performa **tiga arsitektur** — CNN (dilatih dari nol), ResNet50, dan MobileNetV2 (*transfer learning*) — menggunakan metrik evaluasi akurasi, precision, recall, F1-score, efisiensi parameter, dan tingkat kesalahan tanaman vs gulma.
3. Menyediakan interpretabilitas model melalui visualisasi **Grad-CAM** agar area visual yang memengaruhi prediksi dapat diperiksa.
4. Mengimplementasikan model ke dalam aplikasi web interaktif berbasis **Streamlit** yang memberikan rekomendasi penyemprotan (*Gulma / Tanaman budidaya / Belum yakin*).

## Dataset
- **Nama:** V2 Plant Seedlings Dataset
- **Sumber:** [Kaggle](https://www.kaggle.com/datasets/vbookshelf/v2-plant-seedlings-dataset)
- **Isi:** citra bibit tanaman budidaya dan gulma pada berbagai tahap pertumbuhan
- **Jumlah citra yang digunakan:** 5.539 (5.538 setelah duplikat persis dihapus)
- **Jumlah kelas:** 12

| Kelas | Jumlah Citra | Jenis |
| --- | ---: | --- |
| Loose Silky-bent | 762 | Gulma |
| Common Chickweed | 713 | Gulma |
| Scentless Mayweed | 607 | Gulma |
| Small-flowered Cranesbill | 576 | Gulma |
| Fat Hen | 538 | Gulma |
| Sugar beet | 463 | Tanaman budidaya |
| Charlock | 452 | Gulma |
| Cleavers | 335 | Gulma |
| Black-grass | 309 | Gulma |
| Shepherds Purse | 274 | Gulma |
| Maize | 257 | Tanaman budidaya |
| Common wheat | 253 | Tanaman budidaya |

## Langkah Instalasi

### Prasyarat
- **Python 3.11** (sesuai `requires-python = "==3.11.*"` pada `pyproject.toml`)
- **PDM** (package manager yang digunakan pada proyek ini):
  ```bash
  pip install pdm
  ```
- **Git**

### 1. Clone repository
```bash
git clone https://github.com/wulandharmaa/weed-crop-classification.git
cd weed-crop-classification
```

### 2. Install dependensi
Menggunakan PDM (otomatis membuat virtual environment `.venv` dari `pdm.lock`):
```bash
pdm install
```
> Secara default, `pdm install` menyertakan grup `dev` (`jupyter` dan `ipykernel`). Jika hanya ingin menjalankan aplikasi web, gunakan `pdm install --prod`.

Atau menggunakan `pip` dengan `requirements.txt` (untuk menjalankan aplikasi web):
```bash
pip install -r requirements.txt
```

### 3. Pastikan file model & metrik evaluasi tersedia
Keempat model `.keras` sudah disertakan di dalam repository (`ResNet50_oversampling.keras` disimpan melalui **Git LFS**). Setelah melakukan clone, jalankan perintah berikut agar file LFS ikut terunduh:
```bash
git lfs install
git lfs pull
```

Struktur artefak yang digunakan oleh dashboard:

```text
models/
├── best_model.keras
├── best_model_info.json
├── class_names.json
├── CNN_oversampling.keras
├── MobileNetV2_oversampling.keras
└── ResNet50_oversampling.keras     # melalui Git LFS

reports/
└── runs/                           # untuk menampilkan metrik Test Accuracy & F1
    ├── CNN_oversampling.json
    ├── MobileNetV2_oversampling.json
    └── ResNet50_oversampling.json
```

> Pastikan seluruh file model dan `class_names.json` berasal dari eksperimen notebook yang sama.

### 4. Jalankan aplikasi web (Streamlit)
```bash
pdm run streamlit run app/app.py
```
Atau jalankan langsung menggunakan interpreter `.venv`:
```powershell
# Windows (PowerShell)
.\.venv\Scripts\streamlit.exe run app/app.py
```
```bash
# Linux / macOS
.venv/bin/streamlit run app/app.py
```

Setelah server berjalan, buka `http://localhost:8501` di browser. Menu di sidebar meliputi **Beranda**, **Uji gambar**, **Performa model**, dan **Interpretasi**.

### 5. (Opsional) Menjalankan notebook preprocessing & training
Untuk melatih ulang model dari awal, letakkan dataset di `data/raw/` lalu jalankan:
```bash
pdm run jupyter notebook
```
Buka dan jalankan berurutan:
1. `notebooks/Preprocessing.ipynb`
2. `notebooks/Model.ipynb`

## Deskripsi Model

Klasifikasi bibit 12 kelas (3 tanaman budidaya, 9 gulma) pada dataset V2 Plant Seedlings.

Tiga model dibandingkan pada pembagian data yang sama: **3.876** citra latih, **831** validasi, dan **831** uji (total **5.538** setelah duplikat persis dihapus). Data latih ditambah **2.157** citra augmentasi (total **6.033**) untuk mengurangi ketidakseimbangan kelas. Semua model menerima citra RGB 224×224, dengan preprocessing dan augmentasi ringan saat training (flip, rotasi, zoom, kontras) di dalam model.

### CNN dari nol (baseline)
Empat blok konvolusi (32, 64, 128, 256 filter), masing-masing berisi dua lapisan `Conv2D` 3×3 dengan Batch Normalization dan ReLU. Tiga blok pertama memakai max pooling dan dropout `0,10–0,20`. Bagian klasifikasi terdiri atas Global Average Pooling, Dense 256, dropout `0,40`, dan softmax. Sekitar **1,24 juta** parameter.

### ResNet50 (transfer learning)
Memakai residual connection dengan backbone berbobot ImageNet, diikuti Global Average Pooling, dropout `0,40`, dan softmax. Sekitar **23,61 juta** parameter.

### MobileNetV2 (transfer learning)
Memakai depthwise separable convolution dan inverted residual block sehingga hemat parameter. Struktur klasifikasinya sama dengan ResNet50. Sekitar **2,27 juta** parameter.

### Konfigurasi training

| Pengaturan | Nilai |
| --- | --- |
| Optimizer | `AdamW`, weight decay `1e-5`, `clipnorm` `1,0` |
| Loss | Sparse categorical cross-entropy |
| Batch size | `32` |
| CNN | Maksimal 45 epoch, learning rate `3e-4` |
| Transfer learning tahap 1 | Backbone dibekukan, maksimal 12 epoch, learning rate `3e-4` |
| Transfer learning tahap 2 | 15 lapisan terakhir dibuka (Batch Normalization tetap beku), maksimal 12 epoch, learning rate `5e-6` |
| Callback | Early stopping, `ReduceLROnPlateau`, dan checkpoint berdasarkan validation loss |

### Performa saat training
- **CNN:** 39 epoch, bobot terbaik pada epoch 35 (akurasi latih 95,6%, validasi 93,5%). Validasi fluktuatif pada sekitar 25 epoch pertama, lalu stabil.
- **ResNet50:** 24 epoch dengan kurva mulus. Pada bobot terbaik, akurasi latih 91,2% dan validasi 90,4%.
- **MobileNetV2:** 24 epoch, akurasi latih dan validasi sama-sama sekitar 85,7%, sehingga masih bisa ditingkatkan (cenderung underfitting).
- Tidak terlihat overfitting yang berarti pada ketiga model.

<img width="880" height="402" alt="image" src="https://github.com/user-attachments/assets/b3bf3efb-0486-4800-9a33-5fe0119de45f" />


## Hasil dan Analisis

### Perbandingan model pada data uji

| Metrik | CNN | ResNet50 | MobileNetV2 |
| --- | ---: | ---: | ---: |
| Accuracy | 94,34% | 91,70% | 84,36% |
| Precision (macro) | 94,13% | 91,41% | 84,61% |
| Recall (macro) | 93,41% | 90,80% | 84,24% |
| F1 (macro) | 93,69% | 91,01% | 84,27% |
| F1 (weighted) | 94,32% | 91,79% | 84,48% |
| F1 macro validasi | 92,53% | 89,47% | 84,78% |
| Parameter (juta) | 1,24 | 23,61 | 2,27 |
| Waktu training (menit) | 44,1 | 14,2 | 7,8 |
| Inferensi (ms/citra) | 1,98 | 6,18 | 3,07 |

<img width="882" height="431" alt="image" src="https://github.com/user-attachments/assets/2e77e899-7efe-42d6-8941-787111d45c8c" />


CNN dipilih sebagai model terbaik berdasarkan F1 macro validasi, dan hasil data uji konsisten dengan pilihan tersebut. CNN unggul 2,7 poin F1 macro dari ResNet50 dan 9,4 poin dari MobileNetV2. CNN juga paling kecil dan paling cepat saat inferensi, tetapi paling lama dilatih.

Salah satu kemungkinan penyebabnya adalah fine-tuning yang terbatas, sehingga fitur ImageNet belum cukup menyesuaikan diri dengan detail bibit tanaman. Dugaan ini belum diuji.

### F1-score per kelas
Tanda `*` menunjukkan tanaman budidaya.

| Kelas | CNN | ResNet50 | MobileNetV2 |
| --- | ---: | ---: | ---: |
| Black-grass | 0,851 | 0,653 | 0,580 |
| Shepherds Purse | 0,840 | 0,842 | 0,779 |
| Loose Silky-bent | 0,936 | 0,863 | 0,807 |
| Fat Hen | 0,969 | 0,933 | 0,777 |
| Scentless Mayweed | 0,938 | 0,921 | 0,833 |
| Common wheat `*` | 0,947 | 0,895 | 0,872 |
| Sugar beet `*` | 0,964 | 0,936 | 0,871 |
| Common Chickweed | 0,951 | 0,967 | 0,863 |
| Cleavers | 0,948 | 0,970 | 0,909 |
| Charlock | 0,948 | 0,977 | 0,932 |
| Small-flowered Cranesbill | 0,989 | 0,977 | 0,927 |
| Maize `*` | 0,962 | 0,987 | 0,961 |

<img width="881" height="616" alt="image" src="https://github.com/user-attachments/assets/a2f31ddb-7228-47eb-aab0-4db4da3e1128" />


Black-grass adalah kelas tersulit bagi ResNet50 dan MobileNetV2, sedangkan bagi CNN yang terendah adalah Shepherds Purse. CNN tidak unggul di semua kelas: ResNet50 lebih baik pada Maize, Charlock, Cleavers, Common Chickweed, dan sedikit pada Shepherds Purse.

### Analisis kesalahan

| Model | Salah dari 831 citra | Akurasi | Tanaman dikira gulma | Gulma dikira tanaman |
| --- | ---: | ---: | ---: | ---: |
| CNN | 47 | 94,34% | 6 (4,11%) | 6 (0,88%) |
| ResNet50 | 69 | 91,70% | 6 (4,11%) | 8 (1,17%) |
| MobileNetV2 | 130 | 84,36% | 13 (8,90%) | 16 (2,34%) |

Pola kesalahan utama, dihitung terhadap jumlah citra kelas sebenarnya:

| Sebenarnya → Prediksi | CNN | ResNet50 | MobileNetV2 |
| --- | ---: | ---: | ---: |
| Black-grass → Loose Silky-bent | 20% | 28% | 33% |
| Loose Silky-bent → Black-grass | 3% | 15% | 17% |
| Shepherds Purse → Scentless Mayweed | 17% | 20% | 20% |

### **CNN**

<img width="882" height="752" alt="image" src="https://github.com/user-attachments/assets/aea955e5-d953-42b8-a972-3d482f97f618" />

Kesalahan terpusat pada Black-grass → Loose Silky-bent dan Shepherds Purse → Scentless Mayweed. Kesalahan lain kecil, misalnya Cleavers → Charlock (6%), Common Chickweed → Scentless Mayweed atau Shepherds Purse (masing-masing 4%), dan Sugar beet → Fat Hen (4%).

### **ResNet50**

<img width="881" height="748" alt="image" src="https://github.com/user-attachments/assets/46bd717d-b94b-49f9-83d6-4804de6ec2d3" />

Black-grass dan Loose Silky-bent tertukar dua arah (30 dari 69 kesalahan). Recall Common wheat juga lebih rendah daripada CNN (89% vs 95%), antara lain karena diprediksi sebagai Sugar beet (5%).

### **MobileNetV2**

<img width="877" height="745" alt="image" src="https://github.com/user-attachments/assets/a59f57dd-596c-454e-942b-3f6c7e0eb621" />

Kesalahannya lebih menyebar. Recall Fat Hen (76%) dan Common Chickweed (79%) turun tajam, dan Fat Hen dengan Sugar beet tertukar dua arah (masing-masing 7%).

### **Dampak pada keputusan penyemprotan**
Tertukar antar sesama gulma tidak mengubah rekomendasi semprot. Yang berisiko adalah tanaman dikira gulma (tanaman ikut tersemprot) dan gulma dikira tanaman (gulma lolos). CNN tetap terbaik, tetapi selisihnya dengan ResNet50 hanya 2 citra, terlalu kecil untuk dianggap bermakna.

Black-grass dan Loose Silky-bent diduga tertukar karena sama-sama rumput berdaun sempit pada fase bibit.

### Kesimpulan
CNN dari nol memberikan hasil terbaik pada eksperimen ini, disusul ResNet50 dan MobileNetV2. Hasil berasal dari satu kali training dengan satu pembagian data dan mode oversampling, sehingga variasi antar-run belum diukur.

## Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://weed-crop-classification.streamlit.app/)

Coba aplikasi langsung di: **[https://weed-crop-classification.streamlit.app/](https://weed-crop-classification.streamlit.app/)**

### Fitur yang dapat dicoba
- **Beranda:** ringkasan proyek, cakupan 12 kelas (tanaman budidaya vs gulma), dan arsitektur model.
- **Uji gambar:** unggah foto atau ambil dari kamera untuk mendapatkan rekomendasi penyemprotan (*Gulma / Tanaman budidaya / Belum yakin*), peringkat 5 kelas teratas, serta overlay **Grad-CAM**.
- **Performa model:** metrik evaluasi data uji, F1-score per kelas, tingkat kesalahan tanaman ↔ gulma, dan tabel perbandingan model.
- **Interpretasi:** perbandingan heatmap Grad-CAM antar model secara berdampingan.

> **Catatan:** Model mengklasifikasikan *satu bibit per gambar* (JPG, PNG, atau WEBP). Jika aplikasi sedang *sleep* di Streamlit Community Cloud, klik tombol untuk membangunkannya dan tunggu beberapa saat hingga aktif kembali.
