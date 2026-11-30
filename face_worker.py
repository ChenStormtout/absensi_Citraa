"""Process one Streamlit camera request outside the web server process."""

from contextlib import redirect_stdout
from hmac import compare_digest
from io import BytesIO
import json
import os
import sys


def review_required(pin, message):
    if not pin:
        return "review", message
    admin_pin = os.environ.get("ABSENSI_ADMIN_PIN")
    if not admin_pin or not compare_digest(pin.encode("utf-8"), admin_pin.encode("utf-8")):
        return "review", "PIN petugas tidak valid. Silakan coba lagi."
    return None


def process_photo(request, photo_bytes):
    import cv2
    import face_recognition
    import numpy as np
    from PIL import Image

    from main import (
        RECOGNITION_THRESHOLD,
        camera_face_data,
        closest_face,
        init_files,
        load_known_faces,
        mark_attendance,
        prepare_face_photo,
        save_face,
        validate_registration,
    )

    cv2.setNumThreads(1)
    try:
        with Image.open(BytesIO(photo_bytes)) as photo:
            if min(photo.size) < 2:
                raise ValueError
            rgb_image = np.asarray(photo.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError):
        return "error", "Foto tidak bisa dibaca. Ambil foto baru."

    if request["action"] == "register":
        nim = request["nim"].strip()
        name = " ".join(request["name"].split())
        try:
            validate_registration(nim, name)
            known_encodings, _, known_nims = load_known_faces()
            if any(registered.casefold() == nim.casefold() for registered in known_nims):
                return "warning", "NIM ini sudah terdaftar. Pilih Catat kehadiran untuk absen."
            jpeg_bytes, encoding = prepare_face_photo(cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
            _, distance = closest_face(known_encodings, encoding)
            if distance < RECOGNITION_THRESHOLD:
                review = review_required(
                    request.get("pin", ""),
                    "Wajah mirip dengan peserta terdaftar. Petugas perlu memeriksa identitas.",
                )
                if review:
                    return review
            save_face(nim, name, jpeg_bytes)
        except ValueError as error:
            return "warning", str(error)
        return "success", "Wajah berhasil didaftarkan. Kamu sekarang bisa absen.", name, nim

    _, locations, encodings = camera_face_data(rgb_image)
    if not locations:
        return "warning", "Wajah belum terdeteksi. Hadap kamera dan ambil foto baru."
    if len(locations) != 1 or len(encodings) != 1:
        return "warning", "Pastikan hanya satu wajah terlihat, lalu ambil foto baru."

    known_encodings, names, nims = load_known_faces()
    if not known_encodings:
        return "warning", "Belum ada wajah terdaftar. Pilih Daftar wajah untuk mendaftar."

    photo_distances = face_recognition.face_distance(known_encodings, encodings[0])
    index = int(np.argmin(photo_distances))
    if photo_distances[index] >= RECOGNITION_THRESHOLD:
        return "warning", "Wajah belum dikenali. Ambil foto baru dengan pencahayaan yang cukup."

    # Keep known lookalikes in review even when only one matches this camera frame.
    reference_distances = face_recognition.face_distance(known_encodings, known_encodings[index])
    matches = np.flatnonzero(np.minimum(photo_distances, reference_distances) < RECOGNITION_THRESHOLD)
    candidates = {nims[match].casefold(): match for match in matches}
    if len(candidates) > 1:
        review = review_required(
            request.get("pin", ""),
            "Ada lebih dari satu identitas dengan wajah mirip. Petugas perlu memeriksa identitas.",
        )
        if review:
            return review
        index = candidates.get(request.get("nim", "").strip().casefold())
        if index is None:
            return "review", "NIM yang dimasukkan tidak cocok dengan kandidat wajah."

    init_files()
    created, timestamp = mark_attendance(nims[index], names[index])
    status = "success" if created else "info"
    message = "Kehadiran berhasil dicatat." if created else "Kehadiran hari ini sudah tercatat."
    return status, message, names[index], nims[index], timestamp


if __name__ == "__main__":
    if sys.platform == "win32":
        from ctypes import windll

        # Report native failures to the parent process without a blocking Windows dialog.
        windll.kernel32.SetErrorMode(0x0001 | 0x0002)

    request = json.loads(sys.stdin.buffer.readline())
    photo_bytes = sys.stdin.buffer.read()
    try:
        with redirect_stdout(sys.stderr):
            result = process_photo(request, photo_bytes)
    except (ImportError, SystemExit):
        result = "error", "Dependensi pengenalan wajah belum siap. Jalankan Streamlit lewat .venv."
    except OSError:
        result = "error", "Data absensi atau folder dataset tidak bisa diakses."
    print(json.dumps(result), flush=True)
