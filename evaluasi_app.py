"""Evaluasi aplikasi Streamlit: memakai Recognizer/keputusan yang SAMA dengan worker.py.

    python evaluasi_app.py                                   # baseline, standar, ketat, sangat_ketat
    python evaluasi_app.py --enroll-photos 1 3               # eksperimen 1 foto vs 3 foto referensi
    python evaluasi_app.py --profiles baseline ketat --save-errors

Struktur data sama dengan evaluasi.py (eval_data/enroll dan eval_data/test/<skenario>).
Menjawab: seberapa ketat? Berapa penerimaan benar (TAR), salah identitas, salah terima (FAR),
berapa foto yang harus diulang karena kualitas, dan apa dampak jumlah foto referensi.
"""
import argparse
import shutil
import sys
from pathlib import Path

import config
import plotting
from data_utils import limit_side, read_image, scan_identity_images
from decision import Recognizer
from evaluasi import check_leakage, fmt, load_test_items, write_csv
from profiles import PROFILES

REJECT_QUALITY = {"kualitas", "tidak_ada_wajah", "banyak_wajah"}


def outcome(true_nim, d):
    """Kategori hasil satu foto uji."""
    if true_nim is not None:                      # orang terdaftar
        if d.status == "ok":
            return "BENAR" if d.nim == true_nim else "SALAH_IDENTITAS"
        if d.status == "ambigu":
            return "REVIEW"
        if d.status in REJECT_QUALITY:
            return "TOLAK_KUALITAS"
        return "TOLAK_TIDAK_DIKENAL"
    if d.status == "ok":                          # orang tidak terdaftar
        return "DITERIMA_SALAH"
    return "TOLAK_BENAR_REVIEW" if d.status == "ambigu" else "TOLAK_BENAR"


def summarize(rows):
    c = {}
    for r in rows:
        c[r["hasil"]] = c.get(r["hasil"], 0) + 1
    n_known = sum(1 for r in rows if r["true"] is not None)
    n_unknown = len(rows) - n_known
    g = lambda k: c.get(k, 0)
    accepted = g("BENAR") + g("SALAH_IDENTITAS") + g("DITERIMA_SALAH")
    gated_known = n_known - g("TOLAK_KUALITAS")
    ratio = lambda a, b: a / b if b else float("nan")
    return {
        "n_known": n_known, "n_unknown": n_unknown,
        "TAR": ratio(g("BENAR"), n_known),
        "TAR_lolos_kualitas": ratio(g("BENAR"), gated_known),
        "salah_identitas": ratio(g("SALAH_IDENTITAS"), n_known),
        "FAR": ratio(g("DITERIMA_SALAH"), n_unknown),
        "presisi_diterima": ratio(g("BENAR"), accepted),
        "tolak_kualitas": ratio(g("TOLAK_KUALITAS"), n_known),
        "review": ratio(g("REVIEW"), n_known),
        "tolak_tidak_dikenal": ratio(g("TOLAK_TIDAK_DIKENAL"), n_known),
        "counts": c,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=str(config.EVAL_DATA_DIR))
    ap.add_argument("--out", default=str(config.EVAL_OUTPUT_DIR / "aplikasi"))
    ap.add_argument("--profiles", nargs="+", default=["baseline", "standar", "ketat", "sangat_ketat"],
                    choices=list(PROFILES))
    ap.add_argument("--enroll-photos", nargs="+", type=int, default=[0],
                    help="batas foto referensi per orang (0 = semua)")
    ap.add_argument("--test-max-side", type=int, default=960)
    ap.add_argument("--save-errors", action="store_true")
    ap.add_argument("--allow-overlap", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    enroll_dir, test_dir = data / "enroll", data / "test"
    enroll = [e for e in scan_identity_images(enroll_dir) if e[2] is not None]
    items = load_test_items(test_dir)
    if not enroll or not items:
        sys.exit(f"[ERROR] Butuh {enroll_dir}/Nama_NIM/*.jpg dan {test_dir}/<skenario>/Nama_NIM/*.jpg")
    leaks = check_leakage(enroll, items)
    if leaks and not args.allow_overlap:
        sys.exit(f"[ERROR] Kebocoran data: {len(leaks)} citra uji identik dengan foto referensi "
                 f"(contoh: {leaks[0][0]}). Pisahkan data, atau --allow-overlap hanya untuk uji coba.")

    enrolled = {n for _, _, n in enroll}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comp, all_detail, plot_rows = [], [], []

    for nphoto in args.enroll_photos:
        for pname in args.profiles:
            tag = f"{pname}_ref{nphoto or 'semua'}"
            print(f"\n[KONFIGURASI] profil={pname}  foto referensi/orang={nphoto or 'semua'}")
            rec = Recognizer(enroll_dir, pname, max_per_id=nphoto or None)
            rows, times = [], []
            for k, (scen, path, name, nim) in enumerate(items, 1):
                img = read_image(path)
                if img is None:
                    print(f"[PERINGATAN] tidak terbaca: {path}")
                    continue
                d = rec.recognize(limit_side(img, args.test_max_side))
                true = nim if nim in enrolled else None
                hasil = outcome(true, d)
                rows.append({"tag": tag, "path": str(path), "scenario": scen, "true": true, "hasil": hasil,
                             "status": d.status, "pred": d.nim if d.status in ("ok", "ambigu") else "",
                             "skor": d.score, "margin": d.margin, "ms": d.ms})
                times.append(d.ms)
                if args.save_errors and hasil in ("SALAH_IDENTITAS", "DITERIMA_SALAH", "REVIEW"):
                    ed = out / "kesalahan" / tag
                    ed.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, ed / f"{hasil}__{scen}__{Path(path).parent.name}__{Path(path).name}")
            s = summarize(rows)
            avg_ms = sum(times) / len(times) if times else float("nan")
            comp.append([pname, nphoto or "semua", rec.n_identities, s["n_known"], s["n_unknown"],
                         fmt(s["TAR"]), fmt(s["TAR_lolos_kualitas"]), fmt(s["salah_identitas"]), fmt(s["FAR"]),
                         fmt(s["presisi_diterima"]), fmt(s["tolak_kualitas"]), fmt(s["review"]),
                         fmt(s["tolak_tidak_dikenal"]), f"{avg_ms:.0f}"])
            plot_rows.append((tag, {"TAR": s["TAR"], "TAR (lolos kualitas)": s["TAR_lolos_kualitas"],
                                    "presisi diterima": s["presisi_diterima"]}))
            print(f"    TAR={fmt(s['TAR'], True)}  salah ID={fmt(s['salah_identitas'], True)}  FAR={fmt(s['FAR'], True)}  "
                  f"tolak kualitas={fmt(s['tolak_kualitas'], True)}  {avg_ms:.0f} ms/foto")
            all_detail.extend(rows)

    header = ["profil", "foto_ref_per_orang", "identitas", "n_terdaftar", "n_tak_terdaftar", "TAR",
              "TAR_lolos_kualitas", "salah_identitas", "FAR", "presisi_diterima", "tolak_kualitas",
              "review_petugas", "tolak_tidak_dikenal", "ms_per_foto"]
    write_csv(out / "perbandingan_profil.csv", header, comp)
    write_csv(out / "detail_keputusan.csv", ["konfigurasi", "file", "skenario", "NIM_sebenarnya", "hasil", "status",
                                             "NIM_prediksi", "skor", "margin", "ms"],
              [[r["tag"], r["path"], r["scenario"], r["true"] or "-", r["hasil"], r["status"], r["pred"] or "-",
                fmt(r["skor"], nd=4), fmt(r["margin"], nd=4), f"{r['ms']:.0f}"] for r in all_detail])
    plotting.plot_bars(plot_rows, ["TAR", "TAR (lolos kualitas)", "presisi diterima"], out / "perbandingan_profil.png",
                       "Perbandingan profil pengenalan")

    md = ["# Evaluasi Aplikasi Streamlit (keputusan yang sama dengan worker.py)\n",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in comp]
    md += ["\n**Definisi.** TAR = orang terdaftar yang dikenali benar / seluruh foto orang terdaftar. "
           "TAR_lolos_kualitas = idem, tetapi hanya foto yang lolos gerbang kualitas (menunjukkan mutu pengenalan murni). "
           "salah_identitas = dikenali sebagai orang lain. FAR = orang tidak terdaftar yang diterima. "
           "presisi_diterima = keputusan DITERIMA yang benar. tolak_kualitas = foto yang diminta diulang. "
           "review_petugas = ambigu, menunggu pemeriksaan petugas.",
           "\n**Catatan.** Profil `baseline` meniru prototipe awal (tanpa gerbang kualitas, tanpa margin, satu pandangan). "
           "Jumlah foto uji yang sedikit membuat angka kasar; laporkan n bersama setiap persentase."]
    (out / "ringkasan_evaluasi_aplikasi.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[SELESAI] {out}/ringkasan_evaluasi_aplikasi.md")


if __name__ == "__main__":
    main()
