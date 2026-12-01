"""Konfigurasi terpusat sistem absensi wajah.

Semua parameter penting ada di sini supaya mudah dilaporkan di Bab III
(Metodologi) dan diubah tanpa menyentuh logika program.
"""
from pathlib import Path

# ---------------------------------------------------------------- Path
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"            # foto referensi (enrollment)
DATA_DIR = BASE_DIR / "data"                  # log keputusan, percobaan PIN, kunci file
DECISION_LOG_FILE = DATA_DIR / "keputusan_log.csv"
CACHE_DIR = BASE_DIR / ".cache"               # cache encoding wajah
ATTENDANCE_FILE = BASE_DIR / "absensi.csv"
LOG_EVAL_FILE = BASE_DIR / "evaluasi_log.csv"
EVAL_DATA_DIR = BASE_DIR / "eval_data"        # berisi enroll/ dan test/
EVAL_OUTPUT_DIR = BASE_DIR / "hasil_evaluasi"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ------------------------------------------------------ Pipeline citra
DETECTOR = "hog"          # "hog" | "cnn" | "haar"
PREPROCESS = "clahe"      # "none" | "clahe" (CLAHE kanal L/LAB) | "clahe_gray"
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

DETECT_SCALE = 0.5        # deteksi di frame diperkecil; encoding tetap resolusi penuh
UPSAMPLE = 1              # number_of_times_to_upsample untuk HOG/CNN
NUM_JITTERS = 1           # live/uji: 1 (cepat)
ENROLL_JITTERS = 3        # foto referensi: lebih stabil, dihitung sekali (di-cache)
MIN_FACE_PX = 40          # wajah lebih kecil dari ini dianggap terlalu jauh

ENROLL_MAX_SIDE = 800     # sisi terpanjang foto referensi (px)
TEST_MAX_SIDE = 640       # simulasi resolusi webcam pada evaluasi

# ------------------------------------------------------------ Pencocokan
# Jarak Euclidean 128-D. Nilai awal 0.50; TENTUKAN ULANG dari hasil evaluasi
# (lihat 'threshold_rekomendasi' pada hasil_evaluasi/ringkasan_evaluasi.md).
THRESHOLD = 0.50

# -------------------------------------------------------- Aplikasi live
CAMERA_INDEX = 0
LABEL_POSITION = "atas"   # posisi label nama: "atas" (melayang di atas kepala) | "bawah"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
PROCESS_EVERY = 2         # proses setiap N frame (frame lain memakai hasil terakhir)
CONFIRM_FRAMES = 3        # wajah harus dikenali N kali berturut-turut sebelum absen dicatat
CONFIRM_MAX_GAP = 2       # toleransi frame terproses yang terlewat
LOG_COOLDOWN_S = 2.0      # jeda minimal pencatatan log evaluasi per identitas

# ------------------------------------------------------------ Streamlit
REG_PHOTOS = 3            # jumlah foto saat mendaftar (lurus, kiri, kanan)
PIN_MAX_FAILS = 5         # percobaan PIN salah sebelum dikunci
PIN_LOCK_SECONDS = 300
