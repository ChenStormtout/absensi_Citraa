"""Keputusan pengenalan yang DIPAKAI BERSAMA oleh aplikasi Streamlit (worker.py) dan
skrip evaluasi (evaluasi_app.py), sehingga angka evaluasi = perilaku aplikasi.

Lapisan pengetatan (semuanya dapat diatur lewat Profile):
  1. Gerbang kualitas foto : ukuran wajah, ketajaman, kecerahan, arah hadap (yaw).
  2. Tepat satu wajah.
  3. Skor identitas = rata-rata k jarak terkecil ke foto referensi (+penalti bila 1 foto).
  4. Dua pandangan (mentah + CLAHE) harus sepakat pada identitas yang sama; skor = yang terburuk.
  5. Threshold ketat.
  6. Margin: identitas terbaik harus lebih dekat daripada identitas kedua dengan selisih tertentu;
     bila tidak -> AMBIGU (perlu pemeriksaan petugas), bukan ditebak.
"""
import time
from dataclasses import dataclass, field

import cv2
import face_recognition
import numpy as np

import config
from face_engine import FaceDatabase, FacePipeline, face_area
from preprocessing import preprocess_image
from profiles import DEFAULT_PROFILE, ENROLL_SAME_PERSON_MAX, ENROLL_YAW, PROFILES, Profile, get_profile


@dataclass
class Decision:
    status: str                       # ok | tidak_ada_wajah | banyak_wajah | kualitas | tidak_dikenal | ambigu
    accepted: bool = False
    nim: str = ""
    name: str = ""
    score: float = float("nan")
    second: float = float("nan")
    margin: float = float("nan")
    message: str = ""
    candidates: list = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    ms: float = 0.0


# ------------------------------------------------------------------ kualitas
def face_quality(rgb, loc):
    t, r, b, l = loc
    crop = cv2.cvtColor(np.ascontiguousarray(rgb[t:b, l:r]), cv2.COLOR_RGB2GRAY)
    crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    q = {"size": int(r - l),
         "sharpness": float(cv2.Laplacian(crop, cv2.CV_64F).var()),
         "brightness": float(crop.mean()),
         "yaw": None}
    try:
        lms = face_recognition.face_landmarks(rgb, [loc])
        if lms:
            chin = lms[0]["chin"]
            left, right = chin[0][0], chin[-1][0]
            nose = float(np.mean([p[0] for p in lms[0]["nose_tip"]]))
            if right > left:
                q["yaw"] = float((nose - left) / (right - left))
    except Exception:
        pass
    return q


def quality_problems(q, profile, yaw_range=None):
    probs = []
    if q["size"] < profile.min_face_px:
        probs.append("Wajah terlalu kecil atau jauh. Dekatkan wajah ke kamera.")
    if q["sharpness"] < profile.min_sharpness:
        probs.append("Foto buram. Tahan kamera dan wajah tetap diam, lalu ambil ulang.")
    lo, hi = profile.brightness
    if q["brightness"] < lo:
        probs.append("Pencahayaan terlalu gelap. Menghadaplah ke sumber cahaya.")
    elif q["brightness"] > hi:
        probs.append("Wajah terlalu terang atau silau. Kurangi cahaya langsung.")
    yr = yaw_range or profile.yaw
    if q["yaw"] is not None and not (yr[0] <= q["yaw"] <= yr[1]):
        probs.append("Wajah kurang menghadap kamera. Hadapkan wajah lurus ke depan.")
    return probs


# ---------------------------------------------------------------- recognizer
class Recognizer:
    def __init__(self, dataset_dir, profile=DEFAULT_PROFILE, use_cache=True, max_per_id=None):
        self.p = get_profile(profile)
        self.det = FacePipeline(detector="hog", preprocess="clahe", detect_scale=1.0,
                                num_jitters=self.p.jitters, min_face_px=0)
        self.enc_raw = FacePipeline(detector="hog", preprocess="none", num_jitters=self.p.jitters)
        self.enc_clahe = FacePipeline(detector="hog", preprocess="clahe", num_jitters=self.p.jitters)
        self.db_raw = FaceDatabase.build(dataset_dir, self.enc_raw, use_cache, False, max_per_id)
        self.db_clahe = (FaceDatabase.build(dataset_dir, self.enc_clahe, use_cache, False, max_per_id)
                         if self.p.dual_view else None)

    @property
    def n_identities(self):
        return self.db_raw.n_identities

    def _name(self, nim):
        return self.db_raw.id_names.get(nim, nim)

    def locate(self, bgr):
        """Wajah (top,right,bottom,left); deteksi pada citra CLAHE agar tahan cahaya redup."""
        return self.det.detect(self.det.preprocess(bgr))

    def embed(self, bgr, loc):
        """Embedding dua pandangan pada lokasi wajah yang sama."""
        a = self.enc_raw.encode(bgr, [loc])
        if not a:
            return None, None
        b = None
        if self.p.dual_view:
            bb = self.enc_clahe.encode(self.enc_clahe.preprocess(bgr), [loc])
            b = bb[0] if bb else None
        return a[0], b

    def recognize(self, bgr):
        t0 = time.perf_counter()
        d = self._recognize(bgr)
        d.ms = (time.perf_counter() - t0) * 1e3
        return d

    def _recognize(self, bgr):
        p = self.p
        locs = self.locate(bgr)
        if not locs:
            return Decision("tidak_ada_wajah", message="Wajah belum terdeteksi. Hadap kamera dan ambil foto baru.")
        if len(locs) > 1:
            return Decision("banyak_wajah", message="Pastikan hanya satu wajah terlihat, lalu ambil foto baru.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        q = face_quality(rgb, locs[0])
        probs = quality_problems(q, p)
        if probs:
            return Decision("kualitas", message=probs[0], quality=q)
        if self.n_identities == 0:
            return Decision("tidak_dikenal", message="Belum ada wajah terdaftar.", quality=q)

        enc_a, enc_b = self.embed(bgr, locs[0])
        if enc_a is None or (p.dual_view and enc_b is None):
            return Decision("tidak_ada_wajah", message="Fitur wajah gagal diekstrak. Ambil foto baru.", quality=q)

        sa = self.db_raw.identity_scores(enc_a, p.k_mean, p.single_penalty)
        if p.dual_view:
            sb = self.db_clahe.identity_scores(enc_b, p.k_mean, p.single_penalty)
            ids = [i for i in sa if i in sb]
            combined = {i: max(sa[i], sb[i]) for i in ids}
            agree = min(ids, key=lambda i: sa[i]) == min(ids, key=lambda i: sb[i]) if ids else False
        else:
            combined, agree = sa, True
        ranked = sorted(combined.items(), key=lambda kv: kv[1])
        best_id, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else float("inf")
        margin = second - best

        base = dict(nim=best_id, name=self._name(best_id), score=best, second=second, margin=margin, quality=q)
        if best > p.threshold:
            return Decision("tidak_dikenal", message="Wajah belum dikenali. Ambil foto baru dengan pencahayaan cukup.",
                            nim="", name="", score=best, second=second, margin=margin, quality=q)
        close = [i for i, s in ranked if s <= p.threshold and (s - best) < p.margin]
        if not agree or (len(ranked) > 1 and margin < p.margin):
            cands = sorted(set(close + [best_id]))
            return Decision("ambigu", candidates=cands,
                            message="Ada lebih dari satu identitas yang mirip. Petugas perlu memeriksa identitas.", **base)
        return Decision("ok", accepted=True, message="Dikenali.", **base)

    # ------------------------------------------------------------ pendaftaran
    def check_enrollment(self, bgr_list, nim):
        """Kembalikan (ok, pesan, kode, nomor foto yang perlu diulang atau None)."""
        p = self.p
        embs = []
        for k, bgr in enumerate(bgr_list, 1):
            locs = self.locate(bgr)
            if len(locs) != 1:
                return False, f"Foto {k}: harus tepat satu wajah terlihat.", "wajah", k
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            q = face_quality(rgb, locs[0])
            probs = quality_problems(q, p, yaw_range=ENROLL_YAW)
            if probs:
                return False, f"Foto {k}: {probs[0]}", "kualitas", k
            a, _ = self.embed(bgr, locs[0])
            if a is None:
                return False, f"Foto {k}: fitur wajah gagal diekstrak.", "wajah", k
            embs.append(a)
        mismatches = [
            {i + 1, j + 1}
            for i in range(len(embs))
            for j in range(i + 1, len(embs))
            if np.linalg.norm(embs[i] - embs[j]) > ENROLL_SAME_PERSON_MAX
        ]
        if mismatches:
            outliers = set.intersection(*mismatches)
            if len(outliers) == 1:
                k = outliers.pop()
                return False, f"Foto {k} tidak konsisten dengan dua foto lainnya. Ambil ulang foto itu.", "beda_orang", k
            numbers = ", ".join(map(str, sorted(set.union(*mismatches))))
            return False, (f"Foto {numbers} tidak konsisten. Pilih foto yang perlu diulang "
                           "dan gunakan wajah yang sama."), "beda_orang", None
        if self.n_identities:
            for e in embs:
                dists = np.linalg.norm(self.db_raw.encodings - e, axis=1)
                j = int(np.argmin(dists))
                if dists[j] < p.threshold:
                    other = self.db_raw.nims[j]
                    if other.casefold() != nim.casefold():
                        return False, (f"Wajah ini mirip dengan peserta terdaftar NIM {other}. "
                                       "Periksa identitas sebelum mendaftarkan."), "mirip", None
        return True, "Foto pendaftaran memenuhi syarat.", "ok", None
