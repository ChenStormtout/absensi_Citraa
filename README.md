# Sistem Absensi Pengenalan Wajah (PCD 2026)

Prototipe absensi berbasis wajah untuk Proyek Akhir Pengolahan Citra Digital
(topik: *Pengenalan Wajah Otomatis*). Alur: **prapemrosesan (CLAHE) → deteksi (HOG/CNN/Haar)
→ embedding 128-D (dlib ResNet) → jarak Euclidean → keputusan threshold → absensi**.


## 0. Aplikasi Streamlit (versi berbasis foto kamera browser)
```
pip install -r requirements.txt
set ABSENSI_ADMIN_PIN=123456              # Windows   (Linux/macOS: export ABSENSI_ADMIN_PIN=123456)
set ABSENSI_PROFILE=ketat                 # opsional: standar | ketat (default) | sangat_ketat
streamlit run streamlit_app.py
```
Tiga tab: **Catat kehadiran**, **Daftar wajah (petugas)** (3 foto: lurus, kiri, kanan), dan **Rekap** (petugas, unduh CSV).
Pemrosesan wajah berjalan di `worker.py` (subproses) sehingga crash dlib tidak menjatuhkan server.

**Cara akurasi diperketat** (semuanya ada di `decision.py`, dipakai bersama oleh aplikasi dan evaluasi):
1. Gerbang kualitas foto: ukuran wajah, ketajaman, kecerahan, arah hadap (yaw dari landmark).
2. Tepat satu wajah.
3. Skor identitas = rata-rata 2 jarak terkecil ke foto referensi (+penalti bila hanya 1 foto) dan 3 foto saat mendaftar.
4. Dua pandangan (mentah dan CLAHE) harus sepakat pada identitas yang sama; skor memakai yang terburuk.
5. Threshold lebih rendah (ketat 0,45; sangat ketat 0,40) dan jitter embedding lebih banyak.
6. Margin: identitas terbaik harus cukup lebih dekat dari identitas kedua; jika tidak, status AMBIGU diserahkan ke petugas (PIN + NIM), bukan ditebak.
7. Pendaftaran: tiga foto harus orang yang sama, kualitas memenuhi syarat, dan ditolak bila wajah mirip dengan NIM lain.

**Keamanan**: pendaftaran dan rekap hanya dengan PIN petugas; PIN dikunci 5 menit setelah 5 kali salah (di server, tidak bisa dilewati dengan memuat ulang halaman); penulisan absensi memakai kunci berkas sehingga permintaan bersamaan tidak membuat baris ganda; nama dan NIM divalidasi sebelum dipakai sebagai nama folder.
**Tidak ada deteksi liveness**: foto dari layar ponsel masih dapat menipu. Tulis sebagai keterbatasan.

**Evaluasi aplikasi ini** (keputusan yang sama dengan worker):
```
python evaluasi_app.py                          # baseline (prototipe awal), standar, ketat, sangat_ketat
python evaluasi_app.py --enroll-photos 1 3      # eksperimen 1 foto vs 3 foto referensi
```
Keluaran: `hasil_evaluasi/aplikasi/` (TAR, salah identitas, FAR, persentase foto yang diminta ulang, review petugas, waktu).
Nilai ambang kualitas dan threshold pada `profiles.py` adalah titik awal; **kalibrasi dengan data kelompok Anda**. Bila terlalu banyak foto ditolak karena kualitas, pakai `standar`.

## 1. Instalasi
```
pip install -r requirements.txt
```
`face_recognition` memerlukan `dlib` (lihat catatan di `requirements.txt`; di Windows paling mudah `pip install dlib-bin`).
Diuji dengan Python 3.12, OpenCV 4.13, dlib 20.0.

## 2. Struktur berkas
| Berkas | Fungsi |
|---|---|
| `config.py` | Semua parameter (detektor, CLAHE, threshold, path) |
| `preprocessing.py` | Prapemrosesan: `none`, `clahe` (kanal L/LAB), `clahe_gray` (versi awal, untuk pembanding) |
| `face_engine.py` | Deteksi, ekstraksi fitur, database wajah (+cache), pencocokan |
| `attendance.py` | Pencatatan `absensi.csv` dan `evaluasi_log.csv` |
| `app.py` | Aplikasi live webcam (OpenCV) |
| `streamlit_app.py`, `worker.py` | Aplikasi Streamlit dan pemroses foto (subproses) |
| `decision.py`, `profiles.py` | Keputusan pengenalan ketat dan profilnya (dipakai app dan evaluasi) |
| `evaluasi_app.py` | Evaluasi aplikasi Streamlit antar profil dan jumlah foto referensi |
| `daftar_wajah.py` | Pendaftaran wajah lewat webcam |
| `siapkan_data.py` | Memecah foto mentah menjadi `enroll/` dan `test/` tanpa tumpang tindih |
| `evaluasi.py` | Evaluasi kuantitatif + perbandingan konfigurasi + laporan otomatis |
| `metrics.py`, `test_metrics.py` | Rumus metrik (murni numpy) dan uji unitnya |
| `plotting.py` | Grafik (confusion matrix, ROC, histogram jarak) |

## 3. Menjalankan aplikasi
```
python daftar_wajah.py --nama Budi --nim 2100123 --jumlah 5   # 3-5 foto/orang, variasikan pose & cahaya
python app.py                                                  # R = daftar wajah baru, q / ESC = keluar
python app.py --label bawah                                    # label nama di bawah kotak (default: atas)
python app.py --threshold 0.45 --preprocess none --detector haar
```
**Foto awal juga bisa diambil di dalam `app.py`**: tekan **R**, isi Nama dan NIM di terminal, lalu tekan SPASI untuk memotret (5 foto). Database langsung diperbarui tanpa restart; aplikasi boleh dimulai dari dataset kosong.

Atau letakkan foto manual: `dataset/Nama_NIM/foto1.jpg` (juga didukung `dataset/Nama_NIM.jpg`). NIM harus angka.

Perilaku penting: absen dicatat setelah wajah yang sama diterima **3 frame berturut-turut** (mengurangi salah terima);
satu baris per NIM per hari; wajah yang terlalu kecil (< 40 px) diabaikan; `evaluasi_log.csv` mencatat per kejadian
(bukan per frame) dengan kolom jarak, threshold, keputusan, dan waktu proses.

## 4. Protokol evaluasi (inti nilai proyek)
1. **Kumpulkan data** (disarankan ≥ 10 orang terdaftar + ≥ 3 orang tidak terdaftar; ≥ 10 foto uji per skenario).
   Skenario uji: `normal`, `redup`, `terang`, `cahaya_samping`, `miring`, `jauh`, `kacamata`, `masker`.
2. **Susun data** otomatis dari foto mentah:
   ```
   python siapkan_data.py --src dataset_mentah --enroll 3 --unknown 0.2
   ```
   (`dataset_mentah/Nama_NIM/*.jpg`; subfolder di dalam folder orang, mis. `redup/`, menjadi skenario uji.)
   Hasil: `eval_data/enroll/Nama_NIM/*.jpg` dan `eval_data/test/<skenario>/Nama_NIM/*.jpg`.
   Orang di `test` yang tidak ada di `enroll` (atau folder `unknown/`) otomatis dianggap **tidak terdaftar**.
3. **Jalankan evaluasi**:
   ```
   python evaluasi.py --preprocess none clahe clahe_gray --detectors hog haar --save-errors
   ```
   Skrip menolak berjalan bila ada citra uji identik dengan foto referensi (pencegahan kebocoran data).
4. **Baca** `hasil_evaluasi/ringkasan_evaluasi.md` (tabel siap masuk Bab IV), lalu isi `THRESHOLD` di `config.py`
   dengan threshold rekomendasi. Idealnya threshold ditentukan pada satu set data dan hasil akhir dilaporkan pada set lain.

Metrik yang dihasilkan: akurasi, precision/recall/F1 (macro & per kelas), confusion matrix, FRR, MisID, FAR,
FTA/tingkat deteksi, ROC, EER, AUC, sweep threshold, hasil per skenario, waktu per tahap (ms), dan daftar kesalahan.
Definisi lengkap ada di docstring `metrics.py`.

## 5. Perbaikan dibanding prototipe awal
| Masalah awal | Perbaikan |
|---|---|
| CLAHE pada grayscale membuang warna | CLAHE hanya kanal L (LAB); mode lama tetap tersedia sebagai pembanding |
| Foto referensi (RGB) diproses seolah BGR | Semua citra dibaca BGR dengan jalur yang sama untuk database dan live |
| Kolom `STATUS_AKURASI` kosong | Diganti `NIM, THRESHOLD, KEPUTUSAN, WAKTU_PROSES_MS` |
| Log tiap frame | Log per kejadian dengan cooldown |
| Duplikat dicek dengan substring | Parsing CSV, kunci (NIM, tanggal) |
| 1 foto/orang, encoding dari frame 1/4 | Banyak foto/orang; deteksi di skala kecil, **encoding di resolusi penuh** |
| Threshold 0.45 tanpa dasar | Ditentukan dari EER / FAR target pada data uji |
| Satu frame kebetulan mirip → absen | Konfirmasi 3 frame berturut-turut |
| Tidak ada evaluasi | `evaluasi.py` |
| Database dihitung ulang tiap start | Cache otomatis (invalid bila foto berubah) |

## 6. Panduan laporan & artikel (Bagian 7–9 tugas)
* **Bab III**: diagram alir dari docstring `face_engine.py`; parameter dari `config.py`; skenario & metrik dari bagian 4 di atas.
* **Bab IV**: salin tabel dari `ringkasan_evaluasi.md`, sertakan gambar PNG, dan **bahas kasus gagal** dari `detail_prediksi.csv` / folder `kesalahan/`
  (mis. mengapa `jauh` gagal terdeteksi, atau apakah CLAHE membantu pada `redup` tetapi merugikan pada `terang`).
* **Pustaka**: wajib ≥ 10 referensi (≥ 5 dari lima tahun terakhir). Rujukan inti: Dalal & Triggs (HOG, 2005), Viola & Jones (Haar, 2001),
  Zuiderveld (CLAHE, 1994), King (dlib-ml, 2009), He dkk. (ResNet, 2016), serta survei/penelitian absensi wajah terbaru.
* Penggunaan pustaka tambahan (OpenCV, dlib, face_recognition, numpy, matplotlib) wajib disebut di laporan.

Saran pembagian tugas (4–5 orang): (1) data & etika/izin, (2) prapemrosesan & eksperimen CLAHE, (3) deteksi & pencocokan,
(4) aplikasi & antarmuka, (5) evaluasi, laporan, artikel.

## 7. Keterbatasan & etika
* Tidak ada deteksi *liveness*: foto atau layar ponsel dapat menipu sistem (tulis sebagai keterbatasan).
* Akurasi menurun pada wajah kecil/jauh, miring besar, cahaya ekstrem, masker.
* Data wajah adalah data pribadi: minta **persetujuan tertulis** setiap subjek, simpan dataset secara terbatas,
  jangan unggah foto subjek ke repositori publik, dan jelaskan tujuan penggunaan.
* Hasil pada sedikit subjek memiliki ketidakpastian besar; laporkan jumlah subjek/citra bersama setiap angka.
