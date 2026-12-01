"""Menyusun data evaluasi (eval_data/enroll dan eval_data/test) dari kumpulan foto mentah.

Masukan  (--src):
    dataset_mentah/Budi_2100123/foto1.jpg ...        -> dipecah enroll / uji
    dataset_mentah/Budi_2100123/redup/foto.jpg       -> subfolder = skenario uji (semua jadi data uji)
Keluaran (--dst):
    eval_data/enroll/Nama_NIM/*.jpg                  (foto referensi)
    eval_data/test/<skenario>/Nama_NIM/*.jpg         (foto uji, TIDAK pernah sama dengan referensi)

--unknown F : sebagian F dari identitas dikeluarkan dari enroll seluruhnya sebagai
              orang tidak terdaftar (untuk mengukur FAR / penolakan impostor).
"""
import argparse
import random
import shutil
from pathlib import Path

import config
from data_utils import is_image, parse_identity


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", default=str(config.EVAL_DATA_DIR))
    p.add_argument("--enroll", type=int, default=3, help="jumlah foto referensi per orang")
    p.add_argument("--unknown", type=float, default=0.2, help="porsi identitas tidak terdaftar (0-0.5)")
    p.add_argument("--scenario", default="umum", help="nama skenario untuk foto uji biasa")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    rng = random.Random(a.seed)
    people = []
    for d in sorted(src.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            if parse_identity(d.name) is None:
                print(f"[PERINGATAN] Folder '{d.name}' dilewati (format Nama_NIM).")
                continue
            people.append(d)
    if len(people) < 2:
        raise SystemExit("[ERROR] Minimal 2 orang diperlukan.")

    n_unknown = int(round(len(people) * min(max(a.unknown, 0), 0.5)))
    shuffled = people[:]
    rng.shuffle(shuffled)
    unknown_set = {d.name for d in shuffled[:n_unknown]}

    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"[ERROR] {dst} sudah berisi data. Hapus dulu agar tidak tercampur.")

    n_enroll = n_test = 0
    for d in people:
        direct = sorted(f for f in d.iterdir() if is_image(f))
        rng.shuffle(direct)
        subs = [s for s in sorted(d.iterdir()) if s.is_dir() and not s.name.startswith(".")]
        is_unknown = d.name in unknown_set

        if is_unknown:
            test_general = direct
        else:
            if len(direct) <= a.enroll:
                print(f"[PERINGATAN] {d.name}: hanya {len(direct)} foto; semua jadi referensi, tidak ada uji umum.")
            enroll_files, test_general = direct[:a.enroll], direct[a.enroll:]
            for f in enroll_files:
                out = dst / "enroll" / d.name
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / f.name)
                n_enroll += 1
        for f in test_general:
            out = dst / "test" / a.scenario / d.name
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / f.name)
            n_test += 1
        for s in subs:
            for f in sorted(x for x in s.iterdir() if is_image(x)):
                out = dst / "test" / s.name / d.name
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / f.name)
                n_test += 1

    print(f"[SELESAI] {len(people) - n_unknown} orang terdaftar, {n_unknown} orang tidak terdaftar.")
    print(f"          {n_enroll} foto referensi, {n_test} foto uji -> {dst}")
    if n_unknown:
        print("          Tidak terdaftar:", ", ".join(sorted(unknown_set)))


if __name__ == "__main__":
    main()
