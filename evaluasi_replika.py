"""Evaluasi yang MENIRU PERSIS alur aplikasi OpenCV pada laporan (main.py):

  referensi : load_image_file (RGB) -> preprocess_image_lab -> face_encodings (jitter 1)
  frame uji : RGB -> preprocess_image_lab (CLAHE kanal L) -> resize 0,5 -> face_locations(hog)
              -> face_encodings(small_frame) -> face_distance -> argmin -> terima bila jarak < 0,45

Keluaran: angka untuk Tabel 4.1 laporan (jumlah percobaan, terdeteksi, benar, rata-rata jarak,
waktu proses, akurasi per kelompok skenario) + detail per citra.
    python evaluasi_replika.py --data eval_data --out hasil_evaluasi/replika [--tanpa-clahe]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import face_recognition
import numpy as np

from data_utils import limit_side, read_image, scan_identity_images
from evaluasi import load_test_items

GROUPS = [("Pencahayaan Normal", ["normal"]),
          ("Pencahayaan Redup / Cahaya Samping", ["redup", "cahaya_samping"]),
          ("Jarak Jauh / Wajah Miring", ["jauh", "miring"]),
          ("Subjek Tidak Terdaftar (Impostor)", ["impostor"])]


def preprocess_lab(rgb, clahe):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--tanpa-clahe", action="store_true")
    ap.add_argument("--test-max-side", type=int, default=640)
    a = ap.parse_args()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    prep = (lambda x: x) if a.tanpa_clahe else (lambda x: preprocess_lab(x, clahe))

    data = Path(a.data)
    enc, nims = [], []
    for path, name, nim in scan_identity_images(data / "enroll"):
        if nim is None:
            continue
        rgb = face_recognition.load_image_file(str(path))
        e = face_recognition.face_encodings(prep(rgb))
        if e:
            enc.append(e[0]); nims.append(nim)
        else:
            print(f"[PERINGATAN] wajah tidak terdeteksi pada referensi: {path.name}")
    enrolled = set(nims)

    rows = []
    items = load_test_items(data / "test")
    # pemanasan
    img0 = read_image(items[0][1]); f0 = cv2.cvtColor(limit_side(img0, a.test_max_side), cv2.COLOR_BGR2RGB)
    small0 = cv2.resize(prep(f0), (0, 0), fx=0.5, fy=0.5); face_recognition.face_locations(small0, model="hog")
    for scen, path, name, nim in items:
        img = read_image(path)
        frame = limit_side(img, a.test_max_side)
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(prep(rgb), (0, 0), fx=0.5, fy=0.5)
        locs = face_recognition.face_locations(small, model="hog")
        dist, pred = None, None
        if locs:
            big = max(locs, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
            e = face_recognition.face_encodings(small, [big])[0]
            d = face_recognition.face_distance(enc, e)
            j = int(np.argmin(d)); dist = float(d[j]); pred = nims[j] if dist < a.threshold else None
        ms = (time.perf_counter() - t0) * 1e3
        known = nim in enrolled
        if not locs:
            correct = not known                      # tidak terdeteksi: impostor = tertolak benar, terdaftar = salah
        else:
            correct = (pred == nim) if known else (pred is None)
        rows.append(dict(scen=scen, file=str(path), true=nim if known else "-", det=bool(locs), dist=dist,
                         pred=pred or "-", correct=correct, ms=ms, known=known))

    def agg(rs):
        det = [r for r in rs if r["det"]]
        return {"n": len(rs), "terdeteksi": len(det), "benar": sum(r["correct"] for r in rs),
                "rata_jarak": float(np.mean([r["dist"] for r in det])) if det else None,
                "rata_ms": float(np.mean([r["ms"] for r in rs])) if rs else None,
                "akurasi": 100.0 * sum(r["correct"] for r in rs) / len(rs) if rs else None}
    out = {"threshold": a.threshold, "clahe": not a.tanpa_clahe, "n_ref": len(enc), "n_identitas": len(enrolled),
           "grup": {g: agg([r for r in rows if r["scen"] in sc]) for g, sc in GROUPS},
           "total": agg(rows), "terdaftar": agg([r for r in rows if r["known"]]),
           "tak_terdaftar": agg([r for r in rows if not r["known"]]),
           "per_skenario": {s: agg([r for r in rows if r["scen"] == s]) for s in sorted({r["scen"] for r in rows})}}
    kn = [r["dist"] for r in rows if r["known"] and r["det"] and r["pred"] == r["true"]]
    unk = [r["dist"] for r in rows if (not r["known"]) and r["det"]]
    out["jarak_dikenali_benar"] = {"min": min(kn), "max": max(kn), "mean": float(np.mean(kn))} if kn else None
    out["jarak_impostor"] = {"min": min(unk), "max": max(unk), "mean": float(np.mean(unk))} if unk else None
    out["false_reject"] = sum(1 for r in rows if r["known"] and r["det"] and r["pred"] == "-")
    out["salah_identitas"] = sum(1 for r in rows if r["known"] and r["det"] and r["pred"] not in ("-", r["true"]))
    out["tidak_terdeteksi"] = sum(1 for r in rows if not r["det"])
    out["false_accept"] = sum(1 for r in rows if (not r["known"]) and r["pred"] != "-")
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    tag = "tanpa_clahe" if a.tanpa_clahe else "clahe_lab"
    (o / f"hasil_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(o / f"detail_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["skenario", "file", "NIM_sebenarnya", "terdeteksi", "jarak_terdekat", "NIM_prediksi", "benar", "ms"])
        for r in rows:
            w.writerow([r["scen"], Path(r["file"]).name, r["true"], int(r["det"]), "" if r["dist"] is None else f"{r['dist']:.4f}", r["pred"], int(r["correct"]), f"{r['ms']:.1f}"])
    print(f"[{tag}] akurasi total {out['total']['akurasi']:.1f}% | FR={out['false_reject']} salahID={out['salah_identitas']} "
          f"tak_terdeteksi={out['tidak_terdeteksi']} FA={out['false_accept']} | {out['total']['rata_ms']:.0f} ms/frame")


if __name__ == "__main__":
    main()
