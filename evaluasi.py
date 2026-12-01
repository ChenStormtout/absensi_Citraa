"""Evaluasi kuantitatif sistem pengenalan wajah (untuk Bab IV laporan & artikel).

Struktur data:
    eval_data/enroll/Nama_NIM/*.jpg                 foto referensi
    eval_data/test/<skenario>/Nama_NIM/*.jpg        foto uji per skenario (normal, redup, miring, jauh, ...)
    Orang yang ada di test tetapi tidak ada di enroll (atau folder 'unknown') = tidak terdaftar.

Contoh:
    python evaluasi.py                                   # none vs clahe, detektor HOG
    python evaluasi.py --preprocess none clahe clahe_gray --detectors hog haar
    python evaluasi.py --threshold 0.45 --save-errors

Keluaran di hasil_evaluasi/: ringkasan_evaluasi.md, perbandingan_konfigurasi.csv, dan
folder per konfigurasi (confusion matrix, ROC, sweep threshold, per skenario, waktu, detail prediksi).
"""
import argparse
import csv
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config
import metrics as M
import plotting
from data_utils import file_sha1, limit_side, read_image, scan_identity_images
from face_engine import DETECTORS, FaceDatabase, FacePipeline, largest_face_index
from preprocessing import PREPROCESS_MODES
import time


def fmt(v, pct=False, nd=3):
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    return f"{v * 100:.1f}%" if pct else f"{v:.{nd}f}"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if o != o else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------------ data uji
def load_test_items(test_dir):
    items = []
    test_dir = Path(test_dir)
    if not test_dir.exists():
        return items
    for scen in sorted(d for d in test_dir.iterdir() if d.is_dir() and not d.name.startswith(".")):
        for path, name, nim in scan_identity_images(scen):
            items.append((scen.name, path, name, nim))
    return items


def check_leakage(enroll_entries, test_items):
    enroll_hash = {file_sha1(p): p for p, _, n in enroll_entries if n is not None}
    leaks = []
    for scen, p, _, _ in test_items:
        h = file_sha1(p)
        if h in enroll_hash:
            leaks.append((p, enroll_hash[h]))
    return leaks


# --------------------------------------------------------------- satu konfigurasi
def run_config(detector, preprocess, db_dir, test_items, args):
    pipe = FacePipeline(detector=detector, preprocess=preprocess, detect_scale=args.detect_scale)
    db = FaceDatabase.build(db_dir, pipe, use_cache=not args.no_cache, verbose=False)
    if len(db) == 0:
        raise SystemExit("[ERROR] Tidak ada foto referensi valid pada eval_data/enroll.")
    ids = db.ids

    # pemanasan (tidak dihitung) agar waktu pertama tidak membiaskan statistik
    first = read_image(test_items[0][1])
    if first is not None:
        pipe.run(limit_side(first, args.test_max_side))

    samples, unreadable = [], 0
    for k, (scen, path, name, nim) in enumerate(test_items, 1):
        img = read_image(path)
        if img is None:
            unreadable += 1
            print(f"[PERINGATAN] Tidak dapat dibaca: {path}")
            continue
        img = limit_side(img, args.test_max_side)
        true_id = nim if nim in ids else None

        t0 = time.perf_counter()
        pre = pipe.preprocess(img)
        t1 = time.perf_counter()
        locs = pipe.detect(pre)
        t2 = time.perf_counter()
        if not locs:
            samples.append(M.Sample(str(path), scen, true_id, False, None,
                                    (t1 - t0) * 1e3, (t2 - t1) * 1e3))
        else:
            loc = locs[largest_face_index(locs)]
            enc = pipe.encode(pre, [loc])[0]
            t3 = time.perf_counter()
            dist = db.identity_distances(enc)
            t4 = time.perf_counter()
            samples.append(M.Sample(str(path), scen, true_id, True, dist,
                                    (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3))
        if k % 25 == 0 or k == len(test_items):
            print(f"    {k}/{len(test_items)} citra")
    return pipe, db, samples, unreadable


def analyse(tag, pipe, db, samples, args, out_dir):
    ids = db.ids
    tau = args.threshold
    out_dir.mkdir(parents=True, exist_ok=True)
    main_res = M.evaluate_at_threshold(samples, ids, tau)
    genuine, impostor = M.collect_scores(samples, ids)
    eer, thr_eer = M.equal_error_rate(genuine, impostor)
    auc = M.auc_score(genuine, impostor)
    grid = np.arange(0.20, 0.80001, 0.005)
    thr_far = M.threshold_at_far(genuine, impostor, args.far_target, grid)

    # sweep threshold
    sweep_rows = []
    for t in np.arange(0.30, 0.70001, 0.025):
        r = M.evaluate_at_threshold(samples, ids, float(t))
        far_v, frr_v = M.far_frr_curves(genuine, impostor, [t])
        sweep_rows.append([f"{t:.3f}", fmt(far_v[0]), fmt(frr_v[0]), fmt(r["accuracy"]),
                           fmt(r["f1_macro"]), fmt(r["frr"]), fmt(r["misid"]), fmt(r["far"])])
    write_csv(out_dir / "sweep_threshold.csv",
              ["threshold", "FAR_verifikasi", "FRR_verifikasi", "akurasi", "F1_macro",
               "FRR_identifikasi", "MisID", "FAR_tak_terdaftar"], sweep_rows)

    # confusion matrix & per kelas
    labels = main_res["labels"]
    text_labels = [f"{db.id_names[i]} ({i})" for i in ids] + ["UNKNOWN"]
    cm = main_res["confusion_matrix"]
    write_csv(out_dir / "confusion_matrix.csv", ["sebenarnya\\prediksi"] + text_labels,
              [[text_labels[i]] + cm[i].tolist() for i in range(len(labels))])
    write_csv(out_dir / "metrik_per_kelas.csv", ["kelas", "precision", "recall", "f1", "support"],
              [[text_labels[i], fmt(main_res["per_class"][l]["precision"]),
                fmt(main_res["per_class"][l]["recall"]), fmt(main_res["per_class"][l]["f1"]),
                main_res["per_class"][l]["support"]] for i, l in enumerate(labels)])
    plotting.plot_confusion(cm, text_labels, out_dir / "confusion_matrix.png",
                            f"Confusion matrix - {tag} (t={tau:.2f})")
    plotting.plot_distance_hist(genuine, impostor, tau, out_dir / "distribusi_jarak.png",
                                f"Distribusi jarak - {tag}")

    # per skenario
    scen_rows, scen_res = [], {}
    for scen in sorted({s.scenario for s in samples}):
        sub = [s for s in samples if s.scenario == scen]
        r = M.evaluate_at_threshold(sub, ids, tau)
        g, _ = M.collect_scores(sub, ids)
        scen_res[scen] = r
        scen_rows.append([scen, r["n"], fmt(r["detection_rate"], True), fmt(r["accuracy"], True),
                          fmt(r["rank1_accuracy"], True), fmt(r["frr"], True), fmt(r["misid"], True),
                          fmt(r["far"], True), fmt(float(g.mean()) if len(g) else float("nan"))])
    write_csv(out_dir / "per_skenario.csv",
              ["skenario", "n_citra", "deteksi", "akurasi", "rank1", "FRR", "MisID", "FAR",
               "rerata_jarak_genuine"], scen_rows)

    # waktu pemrosesan
    stages = {"prapemrosesan": [s.ms_pre for s in samples],
              "deteksi": [s.ms_detect for s in samples],
              "ekstraksi_fitur": [s.ms_encode for s in samples if s.detected],
              "pencocokan": [s.ms_match for s in samples if s.detected],
              "total": [s.ms_total for s in samples]}
    timing = {k: M.timing_stats(v) for k, v in stages.items()}
    write_csv(out_dir / "waktu_pemrosesan.csv", ["tahap", "rerata_ms", "median_ms", "p95_ms", "std_ms", "n"],
              [[k, f"{v['mean']:.2f}", f"{v['median']:.2f}", f"{v['p95']:.2f}", f"{v['std']:.2f}", v["n"]]
               for k, v in timing.items()])

    # detail prediksi + analisis kesalahan
    detail = []
    err_dir = out_dir / "kesalahan"
    for s in samples:
        pred = M.decide(s, ids, tau)
        outcome = M.classify_outcome(s, pred)
        best = float(np.min(s.dist)) if s.dist is not None else float("nan")
        detail.append([s.path, s.scenario, s.true_id or "-", int(s.detected), pred if pred != M.UNKNOWN else "-",
                       fmt(best, nd=4), outcome, f"{s.ms_total:.1f}"])
        if args.save_errors and outcome not in ("BENAR", "TOLAK_BENAR"):
            err_dir.mkdir(exist_ok=True)
            shutil.copy2(s.path, err_dir / f"{outcome}__{s.scenario}__{Path(s.path).parent.name}__{Path(s.path).name}")
    write_csv(out_dir / "detail_prediksi.csv",
              ["file", "skenario", "NIM_sebenarnya", "terdeteksi", "NIM_prediksi", "jarak_terdekat",
               "hasil", "waktu_ms"], detail)

    far_c, tar_c = M.roc_points(genuine, impostor)
    summary = {
        "tag": tag, "pipeline": pipe.describe(), "threshold": tau,
        "n_enroll_images": len(db), "n_enroll_identities": db.n_identities,
        "metrics": {k: v for k, v in main_res.items() if k not in ("confusion_matrix", "labels", "per_class")},
        "eer": eer, "threshold_eer": thr_eer, "auc": auc,
        "far_target": args.far_target, "threshold_at_far_target": thr_far,
        "n_genuine": len(genuine), "n_impostor": len(impostor),
        "timing_ms": timing,
        "per_scenario": {k: {kk: vv for kk, vv in v.items() if kk not in ("confusion_matrix", "labels", "per_class")}
                         for k, v in scen_res.items()},
    }
    with open(out_dir / "metrik_ringkas.json", "w", encoding="utf-8") as f:
        json.dump(jsonable(summary), f, indent=2, ensure_ascii=False)
    return summary, (far_c, tar_c, eer), scen_rows, sweep_rows, genuine, impostor


# ------------------------------------------------------------------ laporan
def build_markdown(args, meta, results, scen_tables, best_tag):
    L = []
    L.append("# Ringkasan Evaluasi Sistem Pengenalan Wajah\n")
    L.append(f"_Dibuat otomatis: {meta['waktu']}_\n")
    L.append("## 1. Data dan skenario pengujian\n")
    L.append(f"- Identitas terdaftar: **{meta['n_identities']}**, foto referensi: **{meta['n_enroll']}**")
    L.append(f"- Citra uji: **{meta['n_test']}** ({meta['n_known']} orang terdaftar, {meta['n_unknown']} tidak terdaftar)")
    L.append("- Citra uji per skenario: " + ", ".join(f"{k} = {v}" for k, v in meta["per_scenario_n"].items()))
    L.append(f"- Pemeriksaan kebocoran data: tidak ada citra uji yang identik dengan foto referensi (hash SHA-1)")
    L.append(f"- Resolusi uji: sisi terpanjang <= {args.test_max_side}px (menyerupai webcam); skala deteksi {args.detect_scale}")
    L.append(f"- Threshold keputusan: **{args.threshold:.2f}**; target FAR untuk rekomendasi threshold: {args.far_target * 100:.1f}%\n")

    L.append("## 2. Perbandingan konfigurasi\n")
    L.append("| Konfigurasi | Deteksi | Akurasi | Precision (macro) | Recall (macro) | F1 (macro) | FRR | MisID | FAR | EER | AUC | Waktu/citra (ms) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in results:
        m = s["metrics"]
        L.append(f"| {s['tag']} | {fmt(m['detection_rate'], True)} | {fmt(m['accuracy'], True)} | "
                 f"{fmt(m['precision_macro'])} | {fmt(m['recall_macro'])} | {fmt(m['f1_macro'])} | "
                 f"{fmt(m['frr'], True)} | {fmt(m['misid'], True)} | {fmt(m['far'], True)} | "
                 f"{fmt(s['eer'], True)} | {fmt(s['auc'])} | {s['timing_ms']['total']['mean']:.1f} |")
    L.append("\nCatatan: FAR hanya dapat dihitung bila ada orang tidak terdaftar pada data uji ('-' bila tidak ada). "
             "Precision/recall/F1 dirata-ratakan (macro) atas kelas yang memiliki sampel, termasuk kelas UNKNOWN.\n")

    L.append("## 3. Rekomendasi threshold (berdasarkan data uji)\n")
    L.append("| Konfigurasi | Threshold EER | Threshold pada FAR <= target | Skor genuine/impostor (n) |")
    L.append("|---|---|---|---|")
    for s in results:
        L.append(f"| {s['tag']} | {fmt(s['threshold_eer'])} | {fmt(s['threshold_at_far_target'])} | "
                 f"{s['n_genuine']} / {s['n_impostor']} |")
    if any(s["n_impostor"] < 100 for s in results):
        L.append("\n> **Peringatan:** jumlah skor impostor < 100 sehingga FAR 1% tidak dapat diestimasi dengan andal; "
                 "threshold pada FAR target di atas bersifat kasar. Tambah jumlah subjek/citra uji.")
    L.append("\nIsi `THRESHOLD` pada `config.py` dengan nilai dari tabel ini untuk konfigurasi yang dipakai, "
             "lalu jalankan ulang evaluasi pada data uji terpisah bila memungkinkan "
             "(menentukan threshold dan melaporkan hasil pada data yang sama cenderung terlalu optimis).\n")

    L.append(f"## 4. Hasil per skenario (konfigurasi `{best_tag}`)\n")
    L.append("| Skenario | n | Deteksi | Akurasi | Rank-1 | FRR | MisID | FAR | Jarak genuine rata-rata |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for row in scen_tables[best_tag]:
        L.append("| " + " | ".join(str(c) for c in row) + " |")

    L.append("\n## 5. Waktu pemrosesan (ms per citra)\n")
    L.append("| Konfigurasi | Prapemrosesan | Deteksi | Ekstraksi fitur | Pencocokan | Total | Setara FPS |")
    L.append("|---|---|---|---|---|---|---|")
    for s in results:
        t = s["timing_ms"]
        fps = 1000.0 / t["total"]["mean"] if t["total"]["mean"] else float("nan")
        L.append(f"| {s['tag']} | {t['prapemrosesan']['mean']:.1f} | {t['deteksi']['mean']:.1f} | "
                 f"{t['ekstraksi_fitur']['mean']:.1f} | {t['pencocokan']['mean']:.2f} | "
                 f"{t['total']['mean']:.1f} | {fps:.1f} |")
    L.append("\nFPS aplikasi live lebih rendah karena ada akuisisi kamera dan penggambaran antarmuka.\n")

    L.append("## 6. Berkas pendukung\n")
    L.append("Per konfigurasi (folder `<detektor>_<prapemrosesan>/`): `confusion_matrix.csv/.png`, "
             "`metrik_per_kelas.csv`, `sweep_threshold.csv`, `per_skenario.csv`, `waktu_pemrosesan.csv`, "
             "`distribusi_jarak.png`, `detail_prediksi.csv` (untuk analisis kesalahan), `metrik_ringkas.json`. "
             "Global: `roc_perbandingan.png`, `perbandingan_metrik.png`, `perbandingan_konfigurasi.csv`, `parameter_eksperimen.json`.\n")
    L.append("## 7. Keterbatasan yang perlu ditulis di laporan\n")
    L.append("- Jumlah subjek dan citra terbatas sehingga estimasi FAR/FRR memiliki selang kepercayaan lebar.")
    L.append("- Tidak ada deteksi liveness: foto/layar dapat menipu sistem.")
    L.append("- Kinerja bergantung pada pencahayaan, sudut wajah, ukuran wajah, dan masker/kacamata (lihat hasil per skenario).")
    L.append("- Pengujian memakai citra statis; kondisi video langsung dapat berbeda.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Evaluasi kuantitatif pengenalan wajah")
    ap.add_argument("--data", default=str(config.EVAL_DATA_DIR))
    ap.add_argument("--out", default=str(config.EVAL_OUTPUT_DIR))
    ap.add_argument("--detectors", nargs="+", choices=DETECTORS, default=["hog"])
    ap.add_argument("--preprocess", nargs="+", choices=PREPROCESS_MODES, default=["none", "clahe"])
    ap.add_argument("--threshold", type=float, default=config.THRESHOLD)
    ap.add_argument("--far-target", type=float, default=0.01)
    ap.add_argument("--detect-scale", type=float, default=config.DETECT_SCALE)
    ap.add_argument("--test-max-side", type=int, default=config.TEST_MAX_SIDE)
    ap.add_argument("--save-errors", action="store_true", help="salin citra yang salah ke folder kesalahan/")
    ap.add_argument("--allow-overlap", action="store_true", help="izinkan citra uji identik dengan referensi (TIDAK disarankan)")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    enroll_dir, test_dir = data / "enroll", data / "test"
    enroll_entries = [e for e in scan_identity_images(enroll_dir) if e[2] is not None]
    test_items = load_test_items(test_dir)
    if not enroll_entries or not test_items:
        sys.exit(f"[ERROR] Data tidak lengkap. Butuh {enroll_dir}/Nama_NIM/*.jpg dan "
                 f"{test_dir}/<skenario>/Nama_NIM/*.jpg  (lihat README / siapkan_data.py).")

    leaks = check_leakage(enroll_entries, test_items)
    if leaks and not args.allow_overlap:
        print("[ERROR] Kebocoran data: citra uji identik dengan foto referensi:")
        for t, e in leaks[:10]:
            print(f"   uji={t}\n   ref={e}")
        sys.exit("Pisahkan data uji dari referensi (atau --allow-overlap untuk uji coba saja).")

    enroll_nims = {n for _, _, n in enroll_entries}
    n_known = sum(1 for _, _, _, n in test_items if n in enroll_nims)
    per_scen = {}
    for s, *_ in test_items:
        per_scen[s] = per_scen.get(s, 0) + 1
    meta = {"waktu": datetime.now().strftime("%Y-%m-%d %H:%M"), "n_identities": len(enroll_nims),
            "n_enroll": len(enroll_entries), "n_test": len(test_items), "n_known": n_known,
            "n_unknown": len(test_items) - n_known, "per_scenario_n": per_scen}
    if len(enroll_nims) < 2:
        print("[PERINGATAN] Hanya 1 identitas terdaftar: FAR/impostor tidak dapat dihitung.")
    if meta["n_unknown"] == 0:
        print("[PERINGATAN] Tidak ada orang tidak terdaftar pada data uji: FAR identifikasi tidak dihitung "
              "(kurva ROC tetap memakai skor impostor antar-identitas terdaftar).")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, roc_curves, scen_tables, comp_rows = [], {}, {}, []
    for det in args.detectors:
        for pre in args.preprocess:
            tag = f"{det}_{pre}"
            print(f"\n[KONFIGURASI] {tag}")
            pipe, db, samples, bad = run_config(det, pre, enroll_dir, test_items, args)
            summary, roc, scen_rows, _, _, _ = analyse(tag, pipe, db, samples, args, out / tag)
            results.append(summary)
            roc_curves[tag] = roc
            scen_tables[tag] = scen_rows
            m = summary["metrics"]
            comp_rows.append([tag, det, pre, fmt(m["detection_rate"]), fmt(m["accuracy"]), fmt(m["precision_macro"]),
                              fmt(m["recall_macro"]), fmt(m["f1_macro"]), fmt(m["frr"]), fmt(m["misid"]),
                              fmt(m["far"]), fmt(summary["eer"]), fmt(summary["auc"]),
                              fmt(summary["threshold_eer"]), fmt(summary["threshold_at_far_target"]),
                              f"{summary['timing_ms']['total']['mean']:.2f}"])
            print(f"    akurasi={fmt(m['accuracy'], True)}  F1={fmt(m['f1_macro'])}  EER={fmt(summary['eer'], True)}  "
                  f"deteksi={fmt(m['detection_rate'], True)}  {summary['timing_ms']['total']['mean']:.1f} ms/citra")

    write_csv(out / "perbandingan_konfigurasi.csv",
              ["konfigurasi", "detektor", "prapemrosesan", "tingkat_deteksi", "akurasi", "precision_macro",
               "recall_macro", "f1_macro", "FRR", "MisID", "FAR", "EER", "AUC", "threshold_EER",
               "threshold_FAR_target", "waktu_total_ms"], comp_rows)
    plotting.plot_roc(roc_curves, out / "roc_perbandingan.png")
    bar_keys = ["detection_rate", "accuracy", "f1_macro", "rank1_accuracy"]
    plotting.plot_bars([(s["tag"], s["metrics"]) for s in results], bar_keys, out / "perbandingan_metrik.png",
                       f"Perbandingan konfigurasi (threshold {args.threshold:.2f})")

    best = max(results, key=lambda s: (-1 if s["metrics"]["f1_macro"] != s["metrics"]["f1_macro"] else s["metrics"]["f1_macro"]))
    md = build_markdown(args, meta, results, scen_tables, best["tag"])
    (out / "ringkasan_evaluasi.md").write_text(md, encoding="utf-8")

    try:
        import dlib
        dlib_v = dlib.__version__
    except Exception:
        dlib_v = "?"
    with open(out / "parameter_eksperimen.json", "w", encoding="utf-8") as f:
        json.dump(jsonable({"args": vars(args), "meta": meta, "python": platform.python_version(),
                            "opencv": cv2.__version__, "numpy": np.__version__, "dlib": dlib_v,
                            "clahe": {"clip": config.CLAHE_CLIP, "tile": config.CLAHE_TILE},
                            "enroll_jitters": config.ENROLL_JITTERS, "min_face_px": config.MIN_FACE_PX}),
                  f, indent=2, ensure_ascii=False)
    print(f"\n[SELESAI] Hasil tersimpan di {out}/  (mulai dari ringkasan_evaluasi.md)")


if __name__ == "__main__":
    main()
