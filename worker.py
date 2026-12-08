"""Memproses satu permintaan kamera di luar proses web server.

Mengapa subproses: crash native dlib/OpenCV tidak boleh menjatuhkan server Streamlit.
Protokol: baris pertama stdin = JSON permintaan (berisi "sizes" = ukuran tiap foto),
sisanya = byte foto berurutan. Keluaran: satu baris JSON di stdout.
"""
import csv
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
from hmac import compare_digest
from io import BytesIO
from pathlib import Path


# ------------------------------------------------------------------ validasi
def valid_nim(nim):
    return nim.isdigit() and 5 <= len(nim) <= 15


def clean_name(name):
    name = " ".join(name.split())
    ok = 2 <= len(name) <= 60 and name[0].isalpha() and all(ch.isalpha() or ch in " .'-" for ch in name)
    return name if ok else None


# ----------------------------------------------------------------------- PIN
def verify_pin(pin):
    """(ok, pesan). Batas percobaan disimpan di server (tidak dapat dilewati dengan memuat ulang halaman)."""
    import config
    from attendance import file_lock

    admin = os.environ.get("ABSENSI_ADMIN_PIN")
    if not admin:
        pin_file = config.BASE_DIR / "admin_pin.txt"
        if pin_file.exists():
            admin = pin_file.read_text(encoding="utf-8").strip()
    if not admin:
        return False, ("PIN petugas belum dikonfigurasi. Set variabel lingkungan ABSENSI_ADMIN_PIN, "
                       "atau tulis PIN pada berkas admin_pin.txt di folder proyek.")
    config.DATA_DIR.mkdir(exist_ok=True)
    path = config.DATA_DIR / "pin_attempts.json"
    with file_lock(path):
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st = {"fails": 0, "locked_until": 0}
        now = time.time()
        if st.get("locked_until", 0) > now:
            return False, f"Terlalu banyak percobaan PIN. Coba lagi dalam {int(st['locked_until'] - now) + 1} detik."
        if pin and compare_digest(pin.encode("utf-8"), admin.encode("utf-8")):
            st = {"fails": 0, "locked_until": 0}
            ok, msg = True, ""
        else:
            st["fails"] = st.get("fails", 0) + 1
            if st["fails"] >= config.PIN_MAX_FAILS:
                st = {"fails": 0, "locked_until": now + config.PIN_LOCK_SECONDS}
            ok, msg = False, "PIN petugas tidak valid."
        path.write_text(json.dumps(st), encoding="utf-8")
    return ok, msg


# --------------------------------------------------------------------- foto
def load_bgr(photo_bytes):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    from data_utils import limit_side

    try:
        with Image.open(BytesIO(photo_bytes)) as im:
            if min(im.size) < 2:
                raise ValueError
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return limit_side(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 1280)


def log_decision(status, nim, score, margin, profile):
    import config
    from attendance import ensure_csv

    try:
        config.DATA_DIR.mkdir(exist_ok=True)
        ensure_csv(config.DECISION_LOG_FILE, ["TIMESTAMP", "STATUS", "NIM", "SKOR", "MARGIN", "PROFIL"])
        fmt = lambda v: "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.4f}"
        with open(config.DECISION_LOG_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), status, nim,
                                    fmt(score), fmt(margin), profile])
    except OSError:
        pass


def result(status, message, **extra):
    return {"status": status, "message": message, **extra}


# --------------------------------------------------------------------- aksi
def do_attend(req, photos, rec):
    """Satu atau beberapa frame. Bila >= 3 frame: identitas harus diterima pada minimal 2 frame
    dan tidak boleh ada frame yang diterima sebagai identitas lain (suara mayoritas)."""
    from collections import Counter

    import config
    from attendance import AttendanceLog

    bgrs = [load_bgr(p) for p in photos]
    bgrs = [b for b in bgrs if b is not None]
    if not bgrs:
        return result("error", "Foto tidak bisa dibaca. Ambil foto baru.")
    ds = [rec.recognize(b) for b in bgrs]
    need = 2 if len(ds) >= 3 else 1
    oks = [d for d in ds if d.status == "ok"]
    amb = [d for d in ds if d.status == "ambigu"]
    finite = lambda v: v is not None and math.isfinite(v)

    chosen, review_cands = None, None
    if oks:
        votes = Counter(d.nim for d in oks)
        top, cnt = votes.most_common(1)[0]
        if len(votes) > 1:                                   # frame berbeda menerima identitas berbeda
            review_cands = sorted(votes)
        elif cnt >= need and not amb:
            chosen = min((d for d in oks), key=lambda d: d.score)
        elif cnt >= need and amb:                            # sebagian frame ambigu: perlakukan sebagai ambigu
            review_cands = sorted({top} | {c for d in amb for c in d.candidates})
        else:
            log_decision("tidak_konsisten", top, min(d.score for d in oks), None, rec.p.name)
            return result("warning", "Wajah belum konsisten pada beberapa frame. Tahan posisi dan ulangi.", kode="tidak_konsisten")
    elif amb:
        review_cands = sorted({c for d in amb for c in d.candidates})

    if chosen is None and review_cands is None:
        pick = Counter(d.status for d in ds).most_common(1)[0][0]
        d0 = next(d for d in ds if d.status == pick)
        log_decision(d0.status, "", d0.score, d0.margin, rec.p.name)
        return result("warning", d0.message, kode=d0.status)

    if chosen is not None:
        d = chosen
        log_decision("ok", d.nim, d.score, d.margin, rec.p.name)
        nim, name = d.nim, d.name
    else:
        log_decision("ambigu", "", None, None, rec.p.name)
        pin = req.get("pin", "")
        msg = "Ada lebih dari satu identitas yang mirip. Petugas perlu memeriksa identitas."
        if not pin:
            return result("review", msg, candidates=len(review_cands))
        ok, vmsg = verify_pin(pin)
        if not ok:
            return result("review", vmsg, candidates=len(review_cands))
        sel = [c for c in review_cands if c.casefold() == req.get("nim", "").strip().casefold()]
        if not sel:
            return result("review", "NIM yang dimasukkan tidak cocok dengan kandidat wajah.", candidates=len(review_cands))
        nim = sel[0]
        name = rec.db_raw.id_names[nim]
        d = None

    log = AttendanceLog(config.ATTENDANCE_FILE)
    created = log.mark(name, nim)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return result("success" if created else "info",
                  "Kehadiran berhasil dicatat." if created else "Kehadiran hari ini sudah tercatat.",
                  name=name, nim=nim, waktu=ts,
                  skor=round(d.score, 3) if d and finite(d.score) else None,
                  margin=round(d.margin, 3) if d and finite(d.margin) else None, frames=len(ds))


def do_register(req, photos, rec, dataset_dir):
    import cv2

    from data_utils import parse_identity

    ok, msg = verify_pin(req.get("pin", ""))
    if not ok:
        return result("error", msg)
    import config
    nim = req.get("nim", "").strip()
    name = clean_name(req.get("name", ""))
    if not valid_nim(nim):
        return result("warning", "NIM harus berupa angka 5-15 digit.")
    if name is None:
        return result("warning", "Nama hanya boleh huruf, spasi, titik, apostrof, atau tanda hubung (2-60 karakter).")
    if len(photos) != config.REG_PHOTOS:
        return result("warning", f"Pendaftaran membutuhkan {config.REG_PHOTOS} foto.")
    dataset_dir.mkdir(exist_ok=True)
    for d in dataset_dir.iterdir():
        ident = parse_identity(d.name) if d.is_dir() else None
        if ident and ident[1] == nim:
            return result("warning", "NIM ini sudah terdaftar. Pilih Catat kehadiran untuk absen.")
    imgs = []
    for k, p in enumerate(photos, 1):
        b = load_bgr(p)
        if b is None:
            return result("error", f"Foto {k} tidak bisa dibaca. Ambil ulang.", foto_ulang=k)
        imgs.append(b)
    ok, msg, code, retake = rec.check_enrollment(imgs, nim)
    if not ok:
        return result("warning", msg, kode=code, foto_ulang=retake)
    folder = dataset_dir / f"{name}_{nim}"
    folder.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(imgs, 1):
        good, buf = cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (folder / f"{name}_{nim}_{k}.jpg").write_bytes(buf.tobytes())
    return result("success", "Wajah berhasil didaftarkan. Sekarang bisa absen.", name=name, nim=nim, jumlah=len(imgs))


def do_rekap(req):
    import config
    ok, msg = verify_pin(req.get("pin", ""))
    if not ok:
        return result("error", msg)
    day = req.get("tanggal") or datetime.now().strftime("%Y-%m-%d")
    rows = []
    if Path(config.ATTENDANCE_FILE).exists():
        with open(config.ATTENDANCE_FILE, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("WAKTU") or "").startswith(day)]
    return result("success", f"{len(rows)} kehadiran pada {day}.", rows=rows, tanggal=day)


def process(req, photos):
    import config
    from decision import DEFAULT_PROFILE, Recognizer

    action = req.get("action")
    if action == "rekap":
        return do_rekap(req)
    if action not in ("attend", "register"):
        return result("error", "Aksi tidak dikenal.")
    if not photos:
        return result("error", "Foto tidak diterima.")
    profile = req.get("profile") or os.environ.get("ABSENSI_PROFILE") or DEFAULT_PROFILE
    dataset = Path(req.get("dataset") or config.DATASET_DIR)
    dataset.mkdir(exist_ok=True)
    rec = Recognizer(dataset, profile)
    if action == "attend":
        if rec.n_identities == 0:
            return result("warning", "Belum ada wajah terdaftar. Pilih Daftar wajah untuk mendaftar.")
        return do_attend(req, photos, rec)
    return do_register(req, photos, rec, dataset)


if __name__ == "__main__":
    if sys.platform == "win32":
        from ctypes import windll
        windll.kernel32.SetErrorMode(0x0001 | 0x0002)  # tanpa dialog Windows saat crash native

    req = json.loads(sys.stdin.buffer.readline())
    blob = sys.stdin.buffer.read()
    photos, pos = [], 0
    for n in req.get("sizes", []):
        photos.append(blob[pos:pos + n])
        pos += n
    try:
        with redirect_stdout(sys.stderr):
            out = process(req, photos)
    except (ImportError, SystemExit):
        out = result("error", "Dependensi pengenalan wajah belum siap. Jalankan Streamlit lewat virtualenv yang benar.")
    except TimeoutError:
        out = result("error", "Berkas absensi sedang dipakai proses lain. Coba lagi.")
    except OSError:
        out = result("error", "Data absensi atau folder dataset tidak bisa diakses.")
    print(json.dumps(out), flush=True)
