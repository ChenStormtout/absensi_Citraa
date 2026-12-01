"""Aplikasi absensi pengenalan wajah real-time.

Contoh:
    python app.py                        # pengaturan default (lihat config.py)
    python app.py --threshold 0.45 --preprocess none
    python app.py --detector haar --camera 1

Tombol: 'r' = daftarkan wajah baru (foto awal), 'q' atau ESC = keluar.
"""
import argparse
import re
import time

import cv2

import config
from daftar_wajah import capture_enrollment
from attendance import AttendanceLog, EvalLogger
from face_engine import DETECTORS, FaceDatabase, FacePipeline, MatchResult
from preprocessing import PREPROCESS_MODES

COLOR_OK = (0, 200, 0)
COLOR_WAIT = (0, 190, 255)
COLOR_BAD = (0, 0, 220)
FONT = cv2.FONT_HERSHEY_DUPLEX


class Confirmer:
    """Konfirmasi berturut-turut: absen baru dicatat setelah identitas yang sama
    diterima ``need`` kali pada frame terproses berurutan (toleransi ``max_gap``).
    Mengurangi risiko salah terima akibat satu frame yang kebetulan mirip."""

    def __init__(self, need, max_gap):
        self.need, self.max_gap = need, max_gap
        self.streak, self.last = {}, {}
        self.step = 0

    def update(self, accepted_nims):
        self.step += 1
        for nim in accepted_nims:
            if nim in self.last and self.step - self.last[nim] <= self.max_gap:
                self.streak[nim] += 1
            else:
                self.streak[nim] = 1
            self.last[nim] = self.step
        for nim in list(self.last):
            if self.step - self.last[nim] > self.max_gap:
                self.streak.pop(nim, None)
                self.last.pop(nim, None)

    def count(self, nim):
        return self.streak.get(nim, 0)

    def confirmed(self, nim):
        return self.count(nim) >= self.need


def draw_face(frame, loc, label, sub, color, position=None):
    """Kotak wajah + label nama besar yang 'melayang' tepat di atas kepala
    (jika tidak muat di atas, label dipindah ke bawah kotak)."""
    top, right, bottom, left = loc
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    scale_main = max(0.6, min(1.0, (right - left) / 220.0))
    scale_sub = scale_main * 0.65
    (w1, h1), _ = cv2.getTextSize(label, FONT, scale_main, 2)
    (w2, h2), _ = cv2.getTextSize(sub, FONT, scale_sub, 1)
    pad = 6
    bar_w = max(w1, w2) + 2 * pad
    bar_h = h1 + h2 + 3 * pad
    H, W = frame.shape[:2]
    position = position or config.LABEL_POSITION
    if position == "bawah":
        y0 = bottom + 4
        if y0 + bar_h > H:           # tidak muat di bawah -> taruh di atas kotak
            y0 = max(0, top - bar_h - 4)
    else:
        y0 = top - bar_h - 4
        if y0 < 0:                   # tidak muat di atas -> taruh di bawah kotak
            y0 = min(bottom + 4, H - bar_h)
    x0 = max(0, min(left, W - bar_w))
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bar_w, y0 + bar_h), color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.putText(frame, label, (x0 + pad, y0 + pad + h1), FONT, scale_main, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, sub, (x0 + pad, y0 + 2 * pad + h1 + h2), FONT, scale_sub, (255, 255, 255), 1, cv2.LINE_AA)


def register_new_face(cap, pipe, args, jumlah=5):
    """Pendaftaran foto awal dari dalam aplikasi (tombol 'r'). Nama & NIM diisi di terminal."""
    print("\n=== PENDAFTARAN WAJAH BARU (isi di terminal ini) ===")
    nama = input("Nama : ").strip()
    nim = input("NIM  : ").strip()
    if not nama or not re.fullmatch(r"\d+", nim):
        print("[BATAL] Nama tidak boleh kosong dan NIM harus berupa angka.")
        return
    reg_pipe = FacePipeline(preprocess="none", detect_scale=0.5, min_face_px=config.MIN_FACE_PX * 2)
    n = capture_enrollment(cap, reg_pipe, nama, nim, jumlah, args.dataset)
    cv2.destroyWindow("Pendaftaran Wajah")
    print(f"[INFO] {n} foto tersimpan untuk {nama} ({nim}).")
    if n < 3:
        print("[SARAN] Minimal 3 foto per orang agar pengenalan stabil.")


def parse_args():
    p = argparse.ArgumentParser(description="Absensi pengenalan wajah real-time")
    p.add_argument("--dataset", default=str(config.DATASET_DIR))
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--detector", choices=DETECTORS, default=config.DETECTOR)
    p.add_argument("--preprocess", choices=PREPROCESS_MODES, default=config.PREPROCESS)
    p.add_argument("--threshold", type=float, default=config.THRESHOLD)
    p.add_argument("--detect-scale", type=float, default=config.DETECT_SCALE)
    p.add_argument("--process-every", type=int, default=config.PROCESS_EVERY)
    p.add_argument("--confirm-frames", type=int, default=config.CONFIRM_FRAMES)
    p.add_argument("--label", choices=("atas", "bawah"), default=config.LABEL_POSITION,
                   help="posisi label nama")
    p.add_argument("--no-cache", action="store_true", help="abaikan cache database wajah")
    return p.parse_args()


def main():
    args = parse_args()
    config.LABEL_POSITION = args.label
    pipe = FacePipeline(detector=args.detector, preprocess=args.preprocess,
                        detect_scale=args.detect_scale)
    config.DATASET_DIR.mkdir(exist_ok=True)
    db = FaceDatabase.build(args.dataset, pipe, use_cache=not args.no_cache)
    if len(db) == 0:
        print("[INFO] Database masih kosong. Tekan 'r' pada jendela kamera untuk mendaftarkan wajah pertama.")
    else:
        print(f"[INFO] {db.n_identities} identitas, {len(db)} foto referensi.")
    print(f"[INFO] Detektor={pipe.detector}, prapemrosesan={pipe.preprocess_mode}, threshold={args.threshold:.2f}")

    attendance = AttendanceLog(config.ATTENDANCE_FILE)
    evlog = EvalLogger(config.LOG_EVAL_FILE, config.LOG_COOLDOWN_S)
    confirmer = Confirmer(args.confirm_frames, config.CONFIRM_MAX_GAP)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    if not cap.isOpened():
        print(f"[ERROR] Kamera {args.camera} tidak dapat dibuka. Coba --camera 1.")
        return
    print("[INFO] Kamera aktif. Tekan 'q' atau ESC untuk keluar.")

    results = []                 # hasil frame terproses terakhir
    frame_idx = 0
    fps, last_t = 0.0, time.perf_counter()
    last_ms = (0.0, 0.0, 0.0)
    window = "Sistem Absensi Pengenalan Wajah - PCD 2026"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Gagal membaca frame dari kamera.")
                break
            frame_idx += 1

            if frame_idx == 1 or frame_idx % max(1, args.process_every) == 0:
                fr = pipe.run(frame)
                last_ms = (fr.ms_pre, fr.ms_detect, fr.ms_encode)
                results, accepted = [], set()
                for loc, enc in zip(fr.locations, fr.encodings):
                    m = (db.match(enc, args.threshold) if len(db)
                         else MatchResult("Tidak Dikenal", "-", 1.0, False))
                    results.append((loc, m))
                    if m.accepted:
                        accepted.add(m.nim)
                    evlog.log(m.name, m.nim, m.distance, args.threshold, m.accepted, fr.ms_total)
                confirmer.update(accepted)
                for _, m in results:
                    if m.accepted and confirmer.confirmed(m.nim):
                        attendance.mark(m.name, m.nim)

            for loc, m in results:
                if not m.accepted:
                    draw_face(frame, loc, "Tidak Dikenal", f"d={m.distance:.2f}", COLOR_BAD)
                elif confirmer.confirmed(m.nim):
                    status = "HADIR" if attendance.already_marked(m.nim) else "..."
                    draw_face(frame, loc, f"{m.name} ({m.nim})", f"{status}  d={m.distance:.2f}", COLOR_OK)
                else:
                    draw_face(frame, loc, m.name,
                              f"Verifikasi {confirmer.count(m.nim)}/{confirmer.need}  d={m.distance:.2f}",
                              COLOR_WAIT)

            now = time.perf_counter()
            inst = 1.0 / max(now - last_t, 1e-6)
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            last_t = now
            hud = [f"FPS: {fps:.1f}",
                   f"pre {last_ms[0]:.0f} | deteksi {last_ms[1]:.0f} | encode {last_ms[2]:.0f} ms",
                   f"{pipe.detector} / {pipe.preprocess_mode} / thr {args.threshold:.2f}",
                   "R: daftar wajah baru | Q: keluar"]
            for k, line in enumerate(hud):
                cv2.putText(frame, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                register_new_face(cap, pipe, args)
                db = FaceDatabase.build(args.dataset, pipe, use_cache=not args.no_cache, verbose=False)
                print(f"[INFO] Database diperbarui: {db.n_identities} identitas, {len(db)} foto.")
                results, confirmer = [], Confirmer(args.confirm_frames, config.CONFIRM_MAX_GAP)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
