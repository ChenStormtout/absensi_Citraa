"""Mesin pengenalan wajah: deteksi -> ekstraksi fitur -> pencocokan.

Alur (sesuai diagram alir Bab III):
    citra -> prapemrosesan -> deteksi wajah (HOG/CNN/Haar)
          -> embedding 128-D (dlib ResNet) -> jarak Euclidean ke database
          -> keputusan berdasarkan threshold.
"""
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import face_recognition
import numpy as np

import config
from data_utils import limit_side, read_image, scan_identity_images
from preprocessing import PREPROCESS_MODES, preprocess_image

DETECTORS = ("hog", "cnn", "haar")


def face_area(loc):
    top, right, bottom, left = loc
    return max(0, bottom - top) * max(0, right - left)


def largest_face_index(locations):
    return int(np.argmax([face_area(l) for l in locations]))


@dataclass
class FrameResult:
    locations: list = field(default_factory=list)   # (top, right, bottom, left), piksel asli
    encodings: list = field(default_factory=list)
    ms_pre: float = 0.0
    ms_detect: float = 0.0
    ms_encode: float = 0.0

    @property
    def ms_total(self):
        return self.ms_pre + self.ms_detect + self.ms_encode


class FacePipeline:
    def __init__(self, detector=None, preprocess=None, detect_scale=None,
                 upsample=None, num_jitters=None, min_face_px=None):
        self.detector = config.DETECTOR if detector is None else detector
        self.preprocess_mode = config.PREPROCESS if preprocess is None else preprocess
        self.detect_scale = config.DETECT_SCALE if detect_scale is None else detect_scale
        self.upsample = config.UPSAMPLE if upsample is None else upsample
        self.num_jitters = config.NUM_JITTERS if num_jitters is None else num_jitters
        self.min_face_px = config.MIN_FACE_PX if min_face_px is None else min_face_px

        if self.detector not in DETECTORS:
            raise ValueError(f"Detektor harus salah satu dari {DETECTORS}")
        if self.preprocess_mode not in PREPROCESS_MODES:
            raise ValueError(f"Prapemrosesan harus salah satu dari {PREPROCESS_MODES}")
        if not (0.05 <= self.detect_scale <= 1.0):
            raise ValueError("detect_scale harus di antara 0.05 dan 1.0")

        self._haar = None
        if self.detector == "haar":
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(path)
            if self._haar.empty():
                raise RuntimeError(f"Gagal memuat Haar Cascade: {path}")

    # ---------------------------------------------------------- konfigurasi
    def describe(self):
        return {
            "detector": self.detector,
            "preprocess": self.preprocess_mode,
            "detect_scale": self.detect_scale,
            "upsample": self.upsample,
            "num_jitters": self.num_jitters,
            "min_face_px": self.min_face_px,
        }

    def for_enrollment(self):
        """Pipeline untuk foto referensi: resolusi penuh, tanpa batas ukuran wajah,
        jitter lebih banyak (dihitung sekali, lalu di-cache)."""
        return FacePipeline(detector=self.detector, preprocess=self.preprocess_mode,
                            detect_scale=1.0, upsample=self.upsample,
                            num_jitters=config.ENROLL_JITTERS, min_face_px=0)

    # ------------------------------------------------------------ tahapan
    def preprocess(self, bgr):
        return preprocess_image(bgr, self.preprocess_mode)

    def detect(self, img_bgr, upsample=None):
        """Mengembalikan list (top, right, bottom, left) pada koordinat citra masukan."""
        upsample = self.upsample if upsample is None else upsample
        h, w = img_bgr.shape[:2]
        scale = self.detect_scale
        small = img_bgr if scale >= 1.0 else cv2.resize(
            img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        if self.detector == "haar":
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            boxes = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(30, 30))
            locs = [(int(y), int(x + bw), int(y + bh), int(x)) for (x, y, bw, bh) in boxes]
        else:
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(
                rgb, number_of_times_to_upsample=upsample, model=self.detector)

        inv = 1.0 / scale if scale < 1.0 else 1.0
        out = []
        for (t, r, b, l) in locs:
            t, b = int(round(t * inv)), int(round(b * inv))
            l, r = int(round(l * inv)), int(round(r * inv))
            t, l = max(0, t), max(0, l)
            b, r = min(h - 1, b), min(w - 1, r)
            if (r - l) >= self.min_face_px and b > t:
                out.append((t, r, b, l))
        return out

    def encode(self, img_bgr, locations):
        if not locations:
            return []
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return face_recognition.face_encodings(
            rgb, known_face_locations=[tuple(int(v) for v in l) for l in locations],
            num_jitters=self.num_jitters)

    def run(self, bgr):
        """Satu frame penuh: prapemrosesan -> deteksi -> encoding semua wajah."""
        t0 = time.perf_counter()
        pre = self.preprocess(bgr)
        t1 = time.perf_counter()
        locs = self.detect(pre)
        t2 = time.perf_counter()
        encs = self.encode(pre, locs)
        t3 = time.perf_counter()
        return FrameResult(locs, list(encs), (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)


@dataclass
class MatchResult:
    name: str
    nim: str
    distance: float
    accepted: bool


class FaceDatabase:
    """Kumpulan embedding wajah terdaftar. Satu identitas dapat punya banyak foto;
    jarak ke sebuah identitas = jarak minimum ke foto-fotonya."""

    def __init__(self, encodings, names, nims, sources=None):
        self.encodings = np.asarray(encodings, dtype=np.float64).reshape(-1, 128)
        self.names = list(names)
        self.nims = list(nims)
        self.sources = list(sources) if sources is not None else [""] * len(self.nims)

        self.ids = sorted(set(self.nims))
        self.id_names = {}
        for n, i in zip(self.names, self.nims):
            self.id_names.setdefault(i, n)
        self._index = [np.array([k for k, v in enumerate(self.nims) if v == i], dtype=int)
                       for i in self.ids]

    def __len__(self):
        return len(self.nims)

    @property
    def n_identities(self):
        return len(self.ids)

    def identity_distances(self, encoding):
        """Vektor jarak Euclidean ke tiap identitas (urutan = self.ids)."""
        d = np.linalg.norm(self.encodings - np.asarray(encoding), axis=1)
        return np.array([d[idx].min() for idx in self._index])

    def identity_scores(self, encoding, k=2, single_penalty=0.0):
        """Skor per identitas = rata-rata k jarak terkecil ke foto-fotonya.
        Lebih tahan terhadap satu foto referensi yang kebetulan mirip.
        Identitas dengan satu foto dikenai penalti (bukti lebih lemah)."""
        d = np.linalg.norm(self.encodings - np.asarray(encoding), axis=1)
        out = {}
        for nim, idx in zip(self.ids, self._index):
            dist = np.sort(d[idx])
            if len(dist) >= 2 and k >= 2:
                out[nim] = float(dist[:k].mean())
            else:
                out[nim] = float(dist[0]) + (single_penalty if k >= 2 else 0.0)
        return out

    def match(self, encoding, threshold):
        dists = self.identity_distances(encoding)
        j = int(np.argmin(dists))
        best = float(dists[j])
        nim = self.ids[j]
        return MatchResult(self.id_names[nim], nim, best, best <= threshold)

    # --------------------------------------------------------------- bangun
    @staticmethod
    def _enroll_encoding(pipe, path):
        """Encoding wajah terbesar dari satu foto referensi. Mengembalikan (enc, pesan)."""
        img = read_image(path)
        if img is None:
            return None, "file tidak dapat dibaca"
        img = pipe.preprocess(limit_side(img, config.ENROLL_MAX_SIDE))
        locs = pipe.detect(img)
        if not locs and pipe.detector != "haar":
            locs = pipe.detect(img, upsample=max(2, pipe.upsample + 1))  # coba sekali lagi
        if not locs:
            return None, "wajah tidak terdeteksi"
        note = ""
        if len(locs) > 1:
            note = f"{len(locs)} wajah terdeteksi, memakai yang terbesar"
            locs = [locs[largest_face_index(locs)]]
        encs = pipe.encode(img, locs)
        if not encs:
            return None, "gagal mengekstrak fitur"
        return encs[0], note

    @classmethod
    def build(cls, dataset_dir, pipeline, use_cache=True, verbose=True, max_per_id=None):
        """Bangun database dari folder dataset. Embedding di-cache PER FILE, sehingga
        menambah satu orang hanya menghitung foto barunya (bukan seluruh dataset)."""
        dataset_dir = Path(dataset_dir)
        entries = [e for e in scan_identity_images(dataset_dir) if e[2] is not None]
        if max_per_id:
            seen, kept = {}, []
            for e in entries:
                seen[e[2]] = seen.get(e[2], 0) + 1
                if seen[e[2]] <= max_per_id:
                    kept.append(e)
            entries = kept
        enroll = pipeline.for_enrollment()

        cfg = json.dumps({"pipeline": enroll.describe(), "clahe": [config.CLAHE_CLIP, list(config.CLAHE_TILE)],
                          "max_side": config.ENROLL_MAX_SIDE, "dir": str(dataset_dir.resolve())}, sort_keys=True)
        cache_file = config.CACHE_DIR / f"db_{hashlib.sha1(cfg.encode()).hexdigest()[:16]}.npz"

        old, bad = {}, set()
        if use_cache and cache_file.exists():
            try:
                z = np.load(cache_file)
                for f, st, enc in zip(z["files"].tolist(), z["stats"].tolist(), z["encodings"]):
                    old[f] = (st, enc)
                bad = set(z["bad"].tolist())
            except Exception as exc:  # cache rusak -> bangun ulang
                print(f"[PERINGATAN] Cache tidak dapat dibaca ({exc}); membangun ulang.")
                old, bad = {}, set()

        encodings, names, nims, sources = [], [], [], []
        per_id, new_cnt, new_bad = {}, 0, set()
        if verbose:
            print(f"[INFO] Memuat {len(entries)} foto referensi...")
        all_cache = {}
        for path, name, nim in entries:
            rel = str(path.relative_to(dataset_dir))
            stt = path.stat()
            stat_key = f"{stt.st_size}:{stt.st_mtime_ns}"
            enc = None
            if rel in old and old[rel][0] == stat_key:
                enc = old[rel][1]
            elif f"{rel}|{stat_key}" in bad:
                new_bad.add(f"{rel}|{stat_key}")
                continue
            else:
                enc, msg = cls._enroll_encoding(enroll, path)
                new_cnt += 1
                if enc is None:
                    print(f"[PERINGATAN] {rel}: {msg}")
                    new_bad.add(f"{rel}|{stat_key}")
                    continue
                if msg and verbose:
                    print(f"[CATATAN] {rel}: {msg}")
            all_cache[rel] = (stat_key, enc)
            encodings.append(enc); names.append(name); nims.append(nim); sources.append(rel)
            per_id[nim] = per_id.get(nim, 0) + 1

        if verbose:
            for nim, cnt in sorted(per_id.items()):
                print(f"[OK] {names[nims.index(nim)]} ({nim}): {cnt} foto")
            if new_cnt == 0 and entries:
                print("[INFO] Seluruh embedding dimuat dari cache.")

        if use_cache and (new_cnt or set(old) != set(all_cache)):
            try:
                config.CACHE_DIR.mkdir(exist_ok=True)
                files = list(all_cache)
                np.savez_compressed(
                    cache_file,
                    files=np.array(files, dtype="<U512"),
                    stats=np.array([all_cache[f][0] for f in files], dtype="<U64"),
                    encodings=np.array([all_cache[f][1] for f in files], dtype=np.float64).reshape(-1, 128),
                    bad=np.array(sorted(new_bad), dtype="<U600"))
                olds = sorted(config.CACHE_DIR.glob("db_*.npz"), key=lambda f: f.stat().st_mtime)
                for o in olds[:-9]:
                    o.unlink()
            except OSError as exc:
                print(f"[PERINGATAN] Cache tidak dapat disimpan: {exc}")
        return cls(encodings, names, nims, sources)
