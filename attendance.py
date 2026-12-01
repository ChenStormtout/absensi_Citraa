"""Pencatatan absensi dan log evaluasi (CSV)."""
import csv
import os
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ATTENDANCE_HEADER = ["NAMA", "NIM", "WAKTU", "STATUS"]
EVAL_HEADER = ["TIMESTAMP", "NAMA_TERDETEKSI", "NIM", "JARAK_EUCLIDEAN",
               "THRESHOLD", "KEPUTUSAN", "WAKTU_PROSES_MS"]


def ensure_csv(path, header):
    """Pastikan file CSV ada dengan header yang benar.

    Bila file lama punya header berbeda (mis. dari versi sebelumnya), file lama
    dipindahkan ke cadangan agar data tidak hilang dan kolom tidak bercampur.
    """
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as f:
            first = next(csv.reader(f), [])
        if first == header:
            return
        backup = path.with_name(f"{path.stem}_lama_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        path.rename(backup)
        print(f"[INFO] Format {path.name} berbeda; file lama dicadangkan ke {backup.name}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(header)


@contextmanager
def file_lock(path, timeout=5.0, stale=30.0):
    """Kunci antarproses sederhana (berkas .lock) agar dua permintaan bersamaan
    tidak menulis absen ganda. Kunci basi (> stale detik) dibersihkan otomatis."""
    lock_path = Path(str(path) + ".lock")
    start = time.monotonic()
    while True:
        try:
            os.close(os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale:
                    lock_path.unlink()
                    continue
            except OSError:
                pass
            if time.monotonic() - start > timeout:
                raise TimeoutError(f"Tidak dapat memperoleh kunci {lock_path.name}")
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass


class AttendanceLog:
    """Satu baris per (NIM, tanggal). Pengecekan duplikat memakai kolom NIM dan
    tanggal secara tepat (bukan pencarian substring)."""

    def __init__(self, path):
        self.path = Path(path)
        ensure_csv(self.path, ATTENDANCE_HEADER)
        self._done = set()
        self._warn_at = 0.0
        self._reload()

    def _reload(self):
        done = set()
        with open(self.path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                waktu = (row.get("WAKTU") or "")[:10]
                if row.get("NIM") and waktu:
                    done.add((row["NIM"], waktu))
        self._done = done

    def already_marked(self, nim, now=None):
        now = now or datetime.now()
        return (nim, now.strftime("%Y-%m-%d")) in self._done

    def mark(self, name, nim, now=None):
        """Catat kehadiran. True bila baris baru ditulis, False bila sudah absen/gagal."""
        now = now or datetime.now()
        key = (nim, now.strftime("%Y-%m-%d"))
        if key in self._done:          # jalur cepat tanpa kunci
            return False
        try:
            with file_lock(self.path):
                self._reload()         # baca ulang: proses lain mungkin sudah menulis
                if key in self._done:
                    return False
                with open(self.path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([name, nim, now.strftime("%Y-%m-%d %H:%M:%S"), "HADIR"])
                self._done.add(key)
        except (OSError, TimeoutError) as exc:  # mis. file sedang dibuka di Excel
            if time.monotonic() - self._warn_at > 5:
                print(f"[PERINGATAN] Gagal menulis {self.path.name}: {exc}. Tutup file lalu coba lagi.")
                self._warn_at = time.monotonic()
            return False
        print(f"[INFO] Absensi tercatat: {name} ({nim}) pukul {now:%H:%M:%S}")
        return True


class EvalLogger:
    """Log keputusan pengenalan untuk analisis (satu baris per kejadian, bukan per frame):
    dicatat paling cepat sekali per ``cooldown`` detik untuk tiap identitas."""

    def __init__(self, path, cooldown=2.0):
        self.path = Path(path)
        ensure_csv(self.path, EVAL_HEADER)
        self.cooldown = cooldown
        self._last = {}

    def log(self, name, nim, distance, threshold, accepted, ms):
        key = nim if accepted else "-"
        t = time.monotonic()
        if t - self._last.get(key, -1e9) < self.cooldown:
            return
        self._last[key] = t
        row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name if accepted else "Tidak Dikenal",
               nim if accepted else "-", f"{distance:.4f}", f"{threshold:.3f}",
               "DITERIMA" if accepted else "DITOLAK", f"{ms:.1f}"]
        try:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
        except OSError:
            pass
