"""Tahap prapemrosesan citra.

Mode yang tersedia (untuk eksperimen perbandingan di Bab IV):

* ``none``        : tanpa prapemrosesan (baseline).
* ``clahe``       : CLAHE hanya pada kanal luminans L (ruang warna LAB). Warna
                    (kanal a,b) dipertahankan sehingga cocok dengan model
                    pengenalan wajah yang dilatih pada citra berwarna.
* ``clahe_gray``  : CLAHE pada citra grayscale lalu dikembalikan ke 3 kanal.
                    Ini meniru prototipe awal; disertakan sebagai pembanding.
"""
import cv2

import config

PREPROCESS_MODES = ("none", "clahe", "clahe_gray")

_clahe_cache = {}


def _get_clahe(clip, tile):
    key = (float(clip), tuple(tile))
    if key not in _clahe_cache:
        _clahe_cache[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=key[1])
    return _clahe_cache[key]


def preprocess_image(bgr, mode=None, clip=None, tile=None):
    """Prapemrosesan pada citra BGR uint8. Mengembalikan citra BGR 3 kanal."""
    mode = config.PREPROCESS if mode is None else mode
    clip = config.CLAHE_CLIP if clip is None else clip
    tile = config.CLAHE_TILE if tile is None else tile

    if mode == "none":
        return bgr
    clahe = _get_clahe(clip, tile)
    if mode == "clahe":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    if mode == "clahe_gray":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Mode prapemrosesan tidak dikenal: {mode!r} (pilih {PREPROCESS_MODES})")
