# Sistem Absensi Pengenalan Wajah Real-Time

Aplikasi presensi otomatis berbasis pengenalan wajah dengan prapemrosesan **CLAHE** pada kanal luminans (**L**) ruang warna **CIE LAB**, deteksi wajah **HOG**, ekstraksi fitur *embedding* **128 dimensi** (`dlib` ResNet), serta pencocokan **jarak Euclidean**.

Proyek ini menyediakan **antarmuka desktop real-time (`gui_app.py`)** sebagai aplikasi utama untuk operasional absensi otomatis tanpa klik tombol foto, dilengkapi antarmuka CLI/OpenCV (`app.py`), antarmuka web (`streamlit_app.py`), serta skrip evaluasi kuantitatif (`evaluasi.py` dan `evaluasi_replika.py`).

---

## 1. Fitur Utama

- **Absensi Otomatis Real-Time (`gui_app.py`):** Kamera langsung aktif mendeteksi wajah dan mencatat kehadiran secara otomatis ke `absensi.csv` setelah identitas terkonfirmasi konsisten selama beberapa frame berturut-turut (`CONFIRM_FRAMES = 3`), tanpa perlu menekan tombol ambil foto.
- **Prapemrosesan Adaptif CLAHE LAB (`preprocessing.py`):** Meningkatkan kontras lokal hanya pada kanal kecerahan (`L`) ruang warna `CIE LAB` (`clipLimit=2.0`, `tileGridSize=(8, 8)`) sehingga ketajaman fitur wajah terjaga pada pencahayaan redup atau tidak merata tanpa merusak informasi warna (`a`, `b`).
- **Gerbang Kualitas & Verifikasi Multi-Lapis (`decision.py` & `profiles.py`):** Memeriksa ukuran minimum wajah, ketajaman citra (varians Laplacian), rentang kecerahan, sudut hadap (*yaw* dari *facial landmarks*), serta jarak margin antar-kandidat sebelum menerima identitas.
- **Pendaftaran Wajah 3 Pose (`gui_app.py` & `daftar_wajah.py`):** Pendaftaran wajah baru langsung dari aplikasi melalui pengambilan 3 pose (hadap lurus, sedikit menoleh kiri, sedikit menoleh kanan) untuk meningkatkan kestabilan pengenalan.
- **Pencatatan Anti-Duplikat & Log Evaluasi (`attendance.py`):**
  - `absensi.csv`: Menjamin satu NIM hanya tercatat hadir satu kali per tanggal (`YYYY-MM-DD`) dengan penguncian berkas (*file lock*) agar aman dari penulisan ganda.
  - `evaluasi_log.csv`: Merekam jarak Euclidean, status keputusan, dan waktu pemrosesan dengan jeda *cooldown* agar ukuran log tetap ringkas.
- **Evaluasi Kuantitatif Lengkap (`evaluasi.py` & `evaluasi_replika.py`):** Menghasilkan metrik akurasi, *Precision*, *Recall*, *F1-Score*, *FAR*, *FRR*, *EER*, *AUC*, *confusion matrix*, serta kurva ROC.

---

## 2. Struktur Direktori Proyek

```text
absensi_wajah/
├── gui_app.py              # Aplikasi Desktop Utama (Tkinter + OpenCV real-time)
├── app.py                  # Aplikasi OpenCV ringan (HUD metrik & kontrol keyboard)
├── streamlit_app.py        # Antarmuka Web alternatif (Streamlit)
├── live_attend.py          # Mesin state-machine auto-capture untuk mode video
├── worker.py               # Subproses pemrosesan request web (isolasi crash native)
├── worker_client.py        # Klien pemanggil subproses worker.py
├── face_engine.py          # Pipeline deteksi (HOG/CNN/Haar), encoding 128-D, & cache database
├── decision.py             # Gerbang kualitas wajah & logika keputusan multi-profil
├── preprocessing.py        # Implementasi prapemrosesan (none, clahe LAB, clahe_gray)
├── profiles.py             # Definisi profil ketat-longgar (standar, ketat, sangat_ketat)
├── attendance.py           # Pencatatan absensi.csv (anti-duplikat) & evaluasi_log.csv
├── daftar_wajah.py         # Utilitas pendaftaran wajah via webcam (CLI)
├── config.py               # Konfigurasi terpusat parameter & path berkas
├── data_utils.py           # Utilitas pemindaian folder identitas & pembacaan citra aman
├── evaluasi.py             # Skrip evaluasi kuantitatif lengkap + grafik & laporan Markdown
├── evaluasi_replika.py     # Skrip evaluasi replika alur dasar untuk perbandingan skenario
├── evaluasi_app.py         # Skrip evaluasi khusus profil aplikasi (gerbang kualitas & margin)
├── metrics.py              # Perhitungan metrik biometrik (FAR, FRR, EER, AUC, Confusion Matrix)
├── plotting.py             # Generator grafik evaluasi (ROC, histogram jarak, confusion matrix)
├── siapkan_data.py         # Pembagi dataset mentah menjadi eval_data/enroll & eval_data/test
├── test_metrics.py         # Unit test untuk modul perhitungan metrik
├── dataset/                # Basis data foto referensi (format: Nama_NIM/Nama_NIM_1.jpg)
├── absensi.csv             # Keluaran data kehadiran harian
├── evaluasi_log.csv        # Keluaran log metrik pengenalan real-time
└── requirements.txt        # Daftar pustaka Python yang dibutuhkan
```
pip install -r requirements.txt
$env:ABSENSI_ADMIN_PIN="123456"
>> streamlit run streamlit_app.py
```

---

## 5. Konfigurasi Parameter (`config.py` & `profiles.py`)

| Parameter | Nilai Default | Keterangan |
| :--- | :--- | :--- |
| `DETECTOR` | `"hog"` | Detektor wajah frontal (`"hog"`, `"cnn"`, atau `"haar"`) |
| `PREPROCESS` | `"clahe"` | Prapemrosesan CLAHE pada kanal L ruang warna CIE LAB |
| `CLAHE_CLIP` / `CLAHE_TILE` | `2.0` / `(8, 8)` | Batas amplifikasi kontras dan ukuran kisi blok CLAHE |
| `DETECT_SCALE` | `0.5` | Reduksi skala citra 0,5 saat deteksi untuk menjaga kecepatan real-time |
| `THRESHOLD` | `0.45` (profil `ketat`) | Ambang batas maksimum jarak Euclidean untuk menerima identitas |
| `CONFIRM_FRAMES` | `3` | Jumlah frame terproses berturut-turut untuk mengonfirmasi kehadiran |
| `LOG_COOLDOWN_S` | `2.0` detik | Jeda minimum penulisan log evaluasi per identitas |

---

## 6. Menjalankan Evaluasi Kuantitatif

1. **Siapkan struktur data uji (`eval_data/`):**
   ```bash
   python siapkan_data.py --src dataset_mentah --dst eval_data --enroll 3 --unknown 0.2
   ```
2. **Jalankan pengujian skenario & perbandingan prapemrosesan:**
   ```bash
   python evaluasi_replika.py --data eval_data --out hasil_evaluasi/replika
   python evaluasi.py --preprocess none clahe clahe_gray --threshold 0.45
   ```
   Hasil evaluasi berupa tabel metrik, *confusion matrix*, kurva ROC, dan ringkasan Markdown otomatis tersimpan di direktori `hasil_evaluasi/`.