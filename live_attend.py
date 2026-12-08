"""Absensi OTOMATIS dari video langsung (tanpa klik 'ambil foto').

Alur:  tidak ada wajah -> wajah layak & stabil ~0,7 dtk -> kumpulkan 3 frame -> kirim ke worker
       (suara mayoritas >= 2 dari 3 frame) -> tampilkan hasil -> tunggu wajah pergi -> siap lagi.

AutoCapture hanya memakai OpenCV (Haar) untuk pemicu; pengenalan sebenarnya tetap di worker.py
(subproses), jadi server tidak memuat dlib dan crash native tidak menjatuhkan aplikasi.
"""
import threading
import time

import cv2
import numpy as np

from profiles import get_profile
from worker_client import call_worker

IDLE, STABLE, COLLECT, PROCESS, RESULT, WAIT_CLEAR = "IDLE", "STABLE", "COLLECT", "PROCESS", "RESULT", "WAIT_CLEAR"
GREEN, BLUE, ORANGE, RED, WHITE = (60, 190, 60), (200, 140, 40), (0, 150, 240), (60, 60, 220), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX


def _area(b):
    return b[2] * b[3]


class AutoCapture:
    def __init__(self, profile="ketat", n_frames=3, stable_checks=6, check_interval=0.12, frame_gap=0.3,
                 hold=4.0, retry_after=2.5, clear_after=1.5, extra=None, now=time.monotonic, submit=None):
        self.p = get_profile(profile)
        self.n_frames, self.stable_checks = n_frames, stable_checks
        self.check_interval, self.frame_gap = check_interval, frame_gap
        self.hold, self.retry_after, self.clear_after = hold, retry_after, clear_after
        self.now = now
        self.extra = extra or {}
        self.submit = submit or (lambda jpgs: call_worker({"action": "attend", "profile": self.p.name, **self.extra}, jpgs))
        self._detector = self._make_detector()
        self._lock = threading.Lock()
        self.reset()

    # ----------------------------------------------------------------- status
    def reset(self):
        with self._lock:
            self.state, self.result, self.photos = IDLE, None, []
            self._count, self._frames, self._last_t = 0, [], -1e9
            self._last_check, self._prev, self._no_face_since = -1e9, None, None
            self._result_t = 0.0
            self.hint, self.box, self.generation = "Hadapkan wajah ke kamera", None, getattr(self, "generation", 0) + 1

    def snapshot(self):
        with self._lock:
            return {"state": self.state, "result": self.result, "photos": list(self.photos), "hint": self.hint,
                    "progress": self._progress()}

    def _progress(self):
        if self.state == STABLE:
            return min(1.0, self._count / self.stable_checks) * 0.5
        if self.state == COLLECT:
            return 0.5 + 0.4 * len(self._frames) / self.n_frames
        if self.state in (PROCESS, RESULT, WAIT_CLEAR):
            return 1.0
        return 0.0

    # --------------------------------------------------------------- deteksi
    @staticmethod
    def _make_detector():
        """Detektor wajah untuk pemicu. Utama: HOG dlib (tidak bergantung pada versi OpenCV).
        Cadangan: Haar Cascade (butuh OpenCV 4.x yang menyertakan file cascade)."""
        try:
            import dlib
            det = dlib.get_frontal_face_detector()

            def run(gray):
                return [(max(0, r.left()), max(0, r.top()), r.width(), r.height()) for r in det(gray, 0)]
            return run
        except Exception:
            casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if casc.empty():
                raise RuntimeError("Tidak ada detektor wajah: pasang dlib atau OpenCV 4.x (opencv-python<5).")
            return lambda gray: [tuple(int(v) for v in b) for b in casc.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))]

    def _detect(self, bgr):
        h, w = bgr.shape[:2]
        s = 320.0 / w if w > 320 else 1.0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if s < 1:
            gray = cv2.resize(gray, (0, 0), fx=s, fy=s, interpolation=cv2.INTER_AREA)
        boxes = [tuple(int(v / s) for v in b) for b in self._detector(np.ascontiguousarray(gray))]
        return sorted(boxes, key=_area, reverse=True)

    def _quality_hint(self, bgr, box):
        x, y, w, h = box
        if w < self.p.min_face_px:
            return "Dekatkan wajah ke kamera"
        crop = cv2.cvtColor(bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
        lo, hi = self.p.brightness
        if crop.mean() < lo:
            return "Terlalu gelap, menghadaplah ke cahaya"
        if crop.mean() > hi:
            return "Terlalu terang atau silau"
        if cv2.Laplacian(crop, cv2.CV_64F).var() < self.p.min_sharpness:
            return "Gambar buram, tahan posisi"
        return None

    # ------------------------------------------------------------------ langkah
    def step(self, bgr):
        """Dipanggil untuk setiap frame video. Mengembalikan info overlay (box, hint, state, progress)."""
        t = self.now()
        with self._lock:
            if self.state in (PROCESS,):
                return self._overlay()
            if t - self._last_check >= self.check_interval:
                self._last_check = t
                self._update(bgr, t)
            return self._overlay()

    def _update(self, bgr, t):
        faces = self._detect(bgr)
        self.box = faces[0] if faces else None

        if self.state == RESULT:
            r = self.result or {}
            if t - self._result_t >= self.hold and r.get("status") != "review":
                self.state = WAIT_CLEAR if r.get("status") in ("success", "info") else IDLE
                self._no_face_since = None
                self._count = 0
            self.hint = r.get("message", "")
            return
        if self.state == WAIT_CLEAR:
            self.hint = "Terima kasih. Peserta berikutnya silakan."
            if faces:
                self._no_face_since = None
            else:
                self._no_face_since = self._no_face_since or t
                if t - self._no_face_since >= self.clear_after:
                    self.state, self._count = IDLE, 0
            return

        if not faces:
            self.state, self._count, self._frames, self._prev = IDLE, 0, [], None
            self.hint = "Hadapkan wajah ke kamera"
            return
        box = faces[0]
        if len(faces) > 1 and _area(faces[1]) >= 0.35 * _area(box):
            self.state, self._count, self._frames, self._prev = IDLE, 0, [], None
            self.hint = "Hanya satu orang di dalam bingkai"
            return
        q = self._quality_hint(bgr, box)
        if q:
            self.state, self._count, self._frames, self._prev = IDLE, 0, [], None
            self.hint = q
            return

        if self.state == IDLE:
            self.state, self._count, self._prev = STABLE, 1, box
            self.hint = "Tahan posisi..."
        elif self.state == STABLE:
            px, py, pw, ph = self._prev
            moved = abs((box[0] + box[2] / 2) - (px + pw / 2)) > 0.15 * pw or abs(box[2] - pw) > 0.2 * pw
            self._count = 1 if moved else self._count + 1
            self._prev = box
            self.hint = "Tahan posisi..."
            if self._count >= self.stable_checks:
                self.state, self._frames, self._last_t = COLLECT, [], -1e9
                self.hint = "Mengambil gambar..."
        if self.state == COLLECT:
            if t - self._last_t >= self.frame_gap:
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok:
                    self._frames.append(buf.tobytes())
                    self._last_t = t
            if len(self._frames) >= self.n_frames:
                self.state, self.photos = PROCESS, list(self._frames)
                self.hint = "Memproses wajah..."
                gen = self.generation
                threading.Thread(target=self._run, args=(list(self._frames), gen), daemon=True).start()

    def _run(self, jpgs, gen):
        try:
            res = self.submit(jpgs)
        except Exception as exc:  # pastikan UI tidak macet
            res = {"status": "error", "message": f"Pemrosesan gagal: {exc}"}
        with self._lock:
            if gen != self.generation:      # sudah di-reset selama diproses
                return
            self.result, self.state, self._result_t = res, RESULT, self.now()
            self.hint = res.get("message", "")

    # ---------------------------------------------------------------- tampilan
    def _overlay(self):
        color, label = ORANGE, None
        if self.state == RESULT and self.result:
            r = self.result
            st = r.get("status")
            if st == "success":
                color, label = GREEN, f"{r.get('name')} ({r.get('nim')}) - HADIR"
            elif st == "info":
                color, label = BLUE, f"{r.get('name')} - sudah absen"
            elif st == "review":
                color, label = ORANGE, "Petugas perlu memeriksa"
            else:
                color, label = RED if st == "error" else ORANGE, "Belum dikenali"
        elif self.state in (STABLE, COLLECT, PROCESS):
            color = BLUE
        return {"box": self.box, "hint": self.hint, "state": self.state, "color": color, "label": label,
                "progress": self._progress()}


def draw_overlay(img, ov):
    H, W = img.shape[:2]
    if ov["box"] is not None:
        x, y, w, h = ov["box"]
        cv2.rectangle(img, (x, y), (x + w, y + h), ov["color"], 2)
        if ov["label"]:
            sc = max(0.6, min(1.0, w / 220.0))
            (tw, th), _ = cv2.getTextSize(ov["label"], FONT, sc, 2)
            bx, by = max(0, min(x, W - tw - 14)), max(0, y - th - 18)
            cv2.rectangle(img, (bx, by), (bx + tw + 14, by + th + 14), ov["color"], cv2.FILLED)
            cv2.putText(img, ov["label"], (bx + 7, by + th + 5), FONT, sc, WHITE, 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, H - 44), (W, H), (30, 30, 30), cv2.FILLED)
    cv2.putText(img, ov["hint"][:70], (12, H - 15), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, H - 6), (int(W * ov["progress"]), H), ov["color"], cv2.FILLED)
    return img


try:  # pembungkus untuk streamlit-webrtc (opsional)
    import av
    from streamlit_webrtc import VideoProcessorBase

    class LiveProcessor(VideoProcessorBase):
        profile = "ketat"
        extra = None

        def __init__(self):
            self.cap = AutoCapture(self.profile, extra=self.extra)

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            draw_overlay(img, self.cap.step(img))
            return av.VideoFrame.from_ndarray(img, format="bgr24")
except Exception:  # pragma: no cover
    LiveProcessor = None
