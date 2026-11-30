import csv
from datetime import datetime, timedelta
from io import BytesIO
import os
from tempfile import NamedTemporaryFile
from threading import Lock
import cv2
import face_recognition
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
ATTENDANCE_FILE = os.path.join(PROJECT_DIR, "absensi.csv")
LOG_EVAL_FILE = os.path.join(PROJECT_DIR, "evaluasi_log.csv")
CAMERA_WINDOW = "Aplikasi Absensi Wajah - PCD 2026"
RECOGNITION_THRESHOLD = 0.45
attendance_lock = Lock()


def init_files():
  os.makedirs(DATASET_DIR, exist_ok=True)
  with attendance_lock:
    for path, headers in (
        (ATTENDANCE_FILE, ["NIM", "NAMA", "WAKTU", "STATUS"]),
        (LOG_EVAL_FILE, [
            "TIMESTAMP", "NIM", "NAMA", "JARAK_EUCLIDEAN", "STATUS_AKURASI",
        ]),
    ):
      try:
        with open(path, mode="x", newline="", encoding="utf-8") as f:
          csv.writer(f).writerow(headers)
      except FileExistsError:
        pass


def preprocess_image_lab(image):
  if len(image.shape) == 2:
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
  elif image.shape[2] == 4:
    image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

  lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
  l, a, b = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
  cl = clahe.apply(l)
  limg = cv2.merge((cl, a, b))
  enhanced_rgb = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
  return enhanced_rgb


def camera_face_data(rgb_image):
  processed_image = preprocess_image_lab(rgb_image)
  small_image = cv2.resize(processed_image, (0, 0), fx=0.5, fy=0.5)
  locations = face_recognition.face_locations(small_image, model="hog")
  encodings = face_recognition.face_encodings(small_image, locations)
  return processed_image, locations, encodings


def load_known_faces():
  known_encodings = []
  known_names = []
  known_nims = []

  os.makedirs(DATASET_DIR, exist_ok=True)

  files = [
      f
      for f in os.listdir(DATASET_DIR)
      if f.lower().endswith((".jpg", ".jpeg", ".png"))
  ]
  if not files:
    return known_encodings, known_names, known_nims

  for filename in files:
    name_nim = os.path.splitext(filename)[0]
    parts = name_nim.split("_")
    if len(parts) >= 2:
      nim = parts[0]
      name = " ".join(parts[1:])

      image_path = os.path.join(DATASET_DIR, filename)
      try:
        image = face_recognition.load_image_file(image_path)
        processed_img, _, encodings = camera_face_data(image)
        if not encodings:
          encodings = face_recognition.face_encodings(processed_img)
      except (OSError, cv2.error):
        print(f"[PERINGATAN] Foto {filename} tidak bisa dibaca.")
        continue

      if encodings:
        known_encodings.append(encodings[0])
        known_names.append(name)
        known_nims.append(nim)
      else:
        print(f"[PERINGATAN] Tidak ada wajah terdeteksi di {filename}.")

  return known_encodings, known_names, known_nims


def validate_registration(nim, name):
  if not nim or not name:
    raise ValueError("NIM dan nama wajib diisi.")
  if "_" in nim or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in nim + name):
    raise ValueError("NIM atau nama mengandung karakter yang tidak bisa disimpan.")
  if len(f"{nim}_{name}.jpg".encode("utf-16-le")) > 510:
    raise ValueError("NIM atau nama terlalu panjang.")


def prepare_face_photo(frame):
  encoded, jpeg = cv2.imencode(".jpg", frame)
  if not encoded:
    raise ValueError("Foto tidak bisa dikonversi ke JPEG.")

  jpeg_bytes = jpeg.tobytes()
  saved_image = face_recognition.load_image_file(BytesIO(jpeg_bytes))
  _, locations, encodings = camera_face_data(saved_image)
  if len(locations) != 1 or len(encodings) != 1:
    raise ValueError("Foto harus memuat tepat satu wajah yang terdeteksi.")
  return jpeg_bytes, encodings[0]


def save_face(nim, name, jpeg_bytes):
  validate_registration(nim, name)
  filepath = os.path.join(DATASET_DIR, f"{nim}_{name}.jpg")
  temp_path = None
  try:
    os.makedirs(DATASET_DIR, exist_ok=True)
    with NamedTemporaryFile(dir=DATASET_DIR, suffix=".tmp", delete=False) as f:
      temp_path = f.name
      f.write(jpeg_bytes)
    os.replace(temp_path, filepath)
  finally:
    if temp_path and os.path.exists(temp_path):
      os.remove(temp_path)
  return filepath


def register_face(frame):
  print("\n--- PENDAFTARAN WAJAH BARU ---")
  nim = input("Masukkan NIM: ").strip()
  name = input("Masukkan Nama: ").strip()

  try:
    validate_registration(nim, name)
    jpeg_bytes, _ = prepare_face_photo(frame)
    filepath = save_face(nim, name, jpeg_bytes)
  except (ValueError, OSError, cv2.error) as error:
    print(f"[GAGAL] {error}")
    return False

  print(f"[SUKSES] Wajah berhasil didaftarkan. Foto disimpan ke {filepath}.")
  return True


def mark_attendance(nim, name):
  now = datetime.now()
  date_str = now.strftime("%Y-%m-%d")
  time_str = now.strftime("%H:%M:%S")

  with attendance_lock:
    if os.path.exists(ATTENDANCE_FILE):
      with open(ATTENDANCE_FILE, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
          if len(row) >= 3 and row[0] == nim and row[2].split(" ")[0] == date_str:
            return False, row[2]

    timestamp = f"{date_str} {time_str}"
    with open(ATTENDANCE_FILE, mode="a", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      writer.writerow([nim, name, timestamp, "HADIR"])
  print(f"\n[ABSEN BERHASIL] {name} ({nim}) tercatat pada {time_str}")
  return True, timestamp


def closest_face(known_encodings, encoding):
  if not known_encodings:
    return None, 1.0

  distances = face_recognition.face_distance(known_encodings, encoding)
  index = int(np.argmin(distances))
  return index, float(distances[index])


def log_evaluation_throttled(
    nim, name, distance, last_logged_dict, threshold
):
  now = datetime.now()
  status = "BENAR (MATCH)" if distance < threshold else "SALAH/TIDAK DIKENAL"

  if nim not in last_logged_dict or (now - last_logged_dict[nim]) > timedelta(
      seconds=5
  ):
    last_logged_dict[nim] = now
    with open(LOG_EVAL_FILE, mode="a", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      writer.writerow(
          [now.strftime("%Y-%m-%d %H:%M:%S"), nim, name, f"{distance:.4f}", status]
      )


def main():
  init_files()
  known_encodings, known_names, known_nims = load_known_faces()

  video_capture = cv2.VideoCapture(0)
  try:
    if not video_capture.isOpened():
      print("[ERROR] Kamera tidak dapat diakses.")
      return

    run_camera(video_capture, known_encodings, known_names, known_nims)
  except (KeyboardInterrupt, EOFError):
    print("\n[INFO] Aplikasi dihentikan.")
  finally:
    video_capture.release()
    cv2.destroyAllWindows()


def run_camera(video_capture, known_encodings, known_names, known_nims):
  print("\n" + "=" * 50)
  print(" APLIKASI ABSENSI PENGENALAN WAJAH (PCD 2026)")
  print("=" * 50)
  if not known_encodings:
    print(
        "[INFO] Database kosong. Arahkan wajah ke kamera, klik jendela kamera,"
        " lalu tekan 's'!"
    )
  else:
    print(f"[INFO] Total wajah terdaftar di database: {len(known_encodings)}")
  print("[INFO] Tekan 's' di jendela kamera untuk Mendaftarkan Wajah Baru.")
  print("[INFO] Tekan 'q' atau klik X di jendela kamera untuk keluar.")
  print("=" * 50 + "\n")

  last_logged_times = {}

  while True:
    ret, camera_frame = video_capture.read()
    if not ret:
      print("[ERROR] Gagal membaca stream dari kamera.")
      break

    t_start = datetime.now()
    rgb_frame = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
    _, face_locations, face_encodings = camera_face_data(rgb_frame)

    t_end = datetime.now()
    processing_time_ms = (t_end - t_start).total_seconds() * 1000

    frame = camera_frame.copy()
    for face_encoding, face_location in zip(face_encodings, face_locations):
      name = "Tidak Dikenal"
      nim = "UNKNOWN"
      best_match_index, display_distance = closest_face(known_encodings, face_encoding)

      if best_match_index is not None and display_distance < RECOGNITION_THRESHOLD:
        name = known_names[best_match_index]
        nim = known_nims[best_match_index]
        mark_attendance(nim, name)
        log_evaluation_throttled(
            nim,
            name,
            display_distance,
            last_logged_times,
            RECOGNITION_THRESHOLD,
        )

      top, right, bottom, left = [int(coord * 2) for coord in face_location]

      box_color = (0, 255, 0) if name != "Tidak Dikenal" else (0, 0, 255)
      cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
      cv2.rectangle(
          frame, (left, bottom - 45), (right, bottom), box_color, cv2.FILLED
      )

      font = cv2.FONT_HERSHEY_DUPLEX
      cv2.putText(
          frame,
          f"{name}",
          (left + 6, bottom - 25),
          font,
          0.6,
          (255, 255, 255),
          1,
      )
      cv2.putText(
          frame,
          f"Dist: {display_distance:.2f}",
          (left + 6, bottom - 6),
          font,
          0.4,
          (255, 255, 255),
          1,
      )

    cv2.putText(
        frame,
        f"Proc Time: {processing_time_ms:.1f} ms",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )
    cv2.imshow(CAMERA_WINDOW, frame)

    key = cv2.waitKey(1) & 0xFF
    try:
      window_visible = cv2.getWindowProperty(CAMERA_WINDOW, cv2.WND_PROP_VISIBLE)
    except cv2.error:
      # Beberapa backend menghapus jendela saat tombol X diklik.
      break
    if window_visible < 1 or key in (ord("q"), ord("Q")):
      break
    if key in (ord("s"), ord("S")):
      if len(face_encodings) != 1:
        print(
            "[GAGAL] Hadapkan satu wajah ke kamera sampai kotak wajah muncul,"
            " lalu tekan 's'."
        )
        continue

      # Tutup jendela OpenCV sementara agar tidak 'Not Responding' saat input terminal
      cv2.destroyAllWindows()
      if register_face(camera_frame):
        known_encodings, known_names, known_nims = load_known_faces()
        print(f"[INFO] Total wajah terdaftar sekarang: {len(known_encodings)}")


if __name__ == "__main__":
  main()
