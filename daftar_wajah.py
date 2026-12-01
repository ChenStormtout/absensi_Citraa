"""Mendaftarkan wajah baru lewat webcam (membuat dataset/Nama_NIM/Nama_NIM_k.jpg).

    python daftar_wajah.py --nama Budi --nim 2100123 --jumlah 5

SPASI = ambil foto (hanya bila tepat 1 wajah cukup besar terdeteksi), ESC/q = selesai.
Variasikan tiap foto: menghadap depan, sedikit miring, cahaya berbeda, dengan/tanpa kacamata.
"""
import argparse
import re
from pathlib import Path

import cv2

import config
from face_engine import FacePipeline

TIPS = ["Depan, ekspresi netral", "Sedikit menoleh kiri", "Sedikit menoleh kanan",
        "Senyum / ekspresi lain", "Cahaya berbeda atau kacamata"]


def sanitize_name(nama):
    return re.sub(r"[_\\/:*?\"<>|]+", "-", nama.strip())


def capture_enrollment(cap, pipe, nama, nim, jumlah, dataset_dir, window="Pendaftaran Wajah"):
    """Ambil ``jumlah`` foto referensi dari kamera yang sudah terbuka.
    SPASI = ambil (hanya bila tepat 1 wajah cukup besar), ESC/q = batal/selesai.
    Mengembalikan jumlah foto yang tersimpan."""
    nama = sanitize_name(nama)
    folder = Path(dataset_dir) / f"{nama}_{nim}"
    folder.mkdir(parents=True, exist_ok=True)
    existing = len(list(folder.glob("*.jpg")))
    taken, msg = 0, ""
    while taken < jumlah:
        ok, frame = cap.read()
        if not ok:
            break
        locs = pipe.detect(frame)
        view = frame.copy()
        for (t, r, b, l) in locs:
            cv2.rectangle(view, (l, t), (r, b), (0, 200, 0) if len(locs) == 1 else (0, 0, 220), 2)
        cv2.putText(view, f"Foto {taken + 1}/{jumlah}: {TIPS[taken % len(TIPS)]}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(view, "SPASI = ambil | ESC = selesai", (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if msg:
            cv2.putText(view, msg, (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 120, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == 32:
            if len(locs) != 1:
                msg = "Harus tepat 1 wajah yang cukup besar di dalam bingkai."
                continue
            path = folder / f"{nama}_{nim}_{existing + taken + 1}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            taken += 1
            msg = f"Tersimpan: {path.name}"
    return taken


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nama", required=True)
    p.add_argument("--nim", required=True)
    p.add_argument("--jumlah", type=int, default=5)
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--dataset", default=str(config.DATASET_DIR))
    a = p.parse_args()
    if not re.fullmatch(r"\d+", a.nim):
        raise SystemExit("[ERROR] NIM harus berupa angka.")
    pipe = FacePipeline(preprocess="none", detect_scale=0.5, min_face_px=config.MIN_FACE_PX * 2)
    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    if not cap.isOpened():
        raise SystemExit("[ERROR] Kamera tidak dapat dibuka.")
    taken = capture_enrollment(cap, pipe, a.nama, a.nim, a.jumlah, a.dataset)
    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] {taken} foto tersimpan di {Path(a.dataset) / (sanitize_name(a.nama) + '_' + a.nim)}")
    if taken < 3:
        print("[SARAN] Gunakan minimal 3 foto per orang agar pengenalan lebih stabil.")


if __name__ == "__main__":
    main()
