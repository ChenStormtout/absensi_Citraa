"""Pemanggil worker.py (subproses). Tanpa ketergantungan pada Streamlit/dlib."""
import json
import os
import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py")
MAX_PHOTO_BYTES = 8 * 1024 * 1024


def call_worker(request, photos, timeout=180):
    if any(len(p) > MAX_PHOTO_BYTES for p in photos):
        return {"status": "error", "message": "Foto terlalu besar. Ambil ulang dengan resolusi lebih kecil."}
    req = dict(request, sizes=[len(p) for p in photos])
    try:
        proc = subprocess.run([sys.executable, str(WORKER)], input=json.dumps(req).encode() + b"\n" + b"".join(photos),
                              capture_output=True, timeout=timeout, cwd=str(WORKER.parent), env=os.environ.copy())
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": "Pemrosesan terlalu lama. Coba lagi."}
    lines = proc.stdout.decode("utf-8", "replace").strip().splitlines()
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"status": "error",
                "message": "Pemrosesan gagal (worker berhenti tak terduga). Periksa instalasi dlib/face_recognition."}
