"""Utilitas data: parsing identitas, membaca citra, memindai folder."""
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

import config

# "Nama_NIM", "Nama_NIM_2", "Nama_Belakang_NIM_3". NIM = angka.
_ID_RE = re.compile(r"^(?P<name>.+?)_(?P<nim>\d+)(?:_\d+)?$")
UNKNOWN_DIR_NAMES = {"unknown", "tidak_dikenal", "impostor"}


def parse_identity(label):
    """'Budi_2100123' -> ('Budi', '2100123'); None bila format tidak valid."""
    m = _ID_RE.match(label.strip())
    if not m:
        return None
    return m.group("name"), m.group("nim")


def is_image(path):
    return path.is_file() and path.suffix.lower() in config.IMAGE_EXTS


def scan_identity_images(root):
    """Memindai folder identitas.

    Mendukung dua susunan:
      root/Nama_NIM/foto1.jpg ...        (folder per orang, disarankan)
      root/Nama_NIM.jpg, Nama_NIM_2.jpg  (file datar)
    Folder bernama 'unknown' / 'tidak_dikenal' / 'impostor' -> (None, None),
    yaitu orang yang tidak terdaftar.

    Mengembalikan list (path, nama, nim); nim None = orang tidak terdaftar.
    """
    root = Path(root)
    out = []
    if not root.exists():
        return out
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            if entry.name.lower() in UNKNOWN_DIR_NAMES:
                ident = (None, None)
            else:
                ident = parse_identity(entry.name)
                if ident is None:
                    print(f"[PERINGATAN] Folder '{entry.name}' dilewati (format harus Nama_NIM).")
                    continue
            for f in sorted(entry.iterdir()):
                if is_image(f):
                    out.append((f, ident[0], ident[1]))
        elif is_image(entry):
            ident = parse_identity(entry.stem)
            if ident is None:
                print(f"[PERINGATAN] File '{entry.name}' dilewati (format harus Nama_NIM.jpg).")
                continue
            out.append((entry, ident[0], ident[1]))
    return out


def read_image(path):
    """Baca citra BGR; aman untuk path Unicode (Windows) dan menghormati EXIF."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def limit_side(img, max_side):
    """Perkecil citra bila sisi terpanjangnya melebihi max_side."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if max_side and longest > max_side:
        s = max_side / longest
        return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                          interpolation=cv2.INTER_AREA)
    return img


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
