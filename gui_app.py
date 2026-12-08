"""Aplikasi Desktop Absensi Pengenalan Wajah Real-Time (Tkinter + OpenCV).

Jalankan:
    python gui_app.py

Keunggulan:
- Zero-dependency tambahan (tkinter bawaan Python + modul proyek yang sudah ada).
- Model dlib & database wajah dimuat 1x di memori -> 25-30 FPS, pengenalan < 100 ms.
- Absensi otomatis (tanpa klik tombol foto) dengan konfirmasi 3 frame berturut-turut.
- Pendaftaran wajah 3 pose (lurus, kiri, kanan) & rekap CSV langsung di GUI.
"""
import csv
import os
import re
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import config
from attendance import AttendanceLog, EvalLogger
from decision import Recognizer
from profiles import APP_PROFILES, DEFAULT_PROFILE

# Palet minimalis hijau-putih bersih
BG_MAIN = "#F4F7F5"
BG_CARD = "#FFFFFF"
ACCENT = "#1E7E48"
ACCENT_DARK = "#145A32"
TEXT_MAIN = "#1C2822"
TEXT_MUTED = "#5C6B63"
BAD_COLOR = "#C0392B"
WAIT_COLOR = "#D68910"

REG_TIPS = [
    "Pose 1/3: Hadap lurus ke kamera (ekspresi netral)",
    "Pose 2/3: Sedikit menoleh ke kiri",
    "Pose 3/3: Sedikit menoleh ke kanan",
]


class FrameConfirmer:
    """Konfirmasi berturut-turut agar absen tidak tercatat karena 1 frame kebetulan mirip."""

    def __init__(self, need=3, max_gap=2):
        self.need = need
        self.max_gap = max_gap
        self.streak = {}
        self.last_step = {}
        self.step = 0

    def update(self, nim):
        self.step += 1
        if nim:
            if nim in self.last_step and (self.step - self.last_step[nim]) <= self.max_gap:
                self.streak[nim] += 1
            else:
                self.streak[nim] = 1
            self.last_step[nim] = self.step

        for k in list(self.last_step):
            if (self.step - self.last_step[k]) > self.max_gap:
                self.streak.pop(k, None)
                self.last_step.pop(k, None)

    def count(self, nim):
        return self.streak.get(nim, 0)

    def confirmed(self, nim):
        return self.count(nim) >= self.need


class AbsensiDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sistem Absensi Pengenalan Wajah - PCD 2026")
        self.root.geometry("1120x680")
        self.root.minsize(980, 620)
        self.root.configure(bg=BG_MAIN)

        config.DATASET_DIR.mkdir(exist_ok=True)
        self.profile_name = os.environ.get("ABSENSI_PROFILE") or DEFAULT_PROFILE
        if self.profile_name not in APP_PROFILES:
            self.profile_name = DEFAULT_PROFILE

        self.attendance = AttendanceLog(config.ATTENDANCE_FILE)
        self.evlog = EvalLogger(config.LOG_EVAL_FILE, config.LOG_COOLDOWN_S)
        self.confirmer = FrameConfirmer(config.CONFIRM_FRAMES, config.CONFIRM_MAX_GAP)

        # State kamera & worker thread
        self.cap = None
        self.running = True
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.busy = False
        self.last_decision = None
        self.last_box = None
        self.last_ms = 0.0
        self.fps = 0.0
        self.last_t = time.perf_counter()

        # State pendaftaran wajah
        self.reg_mode = False
        self.reg_frames = []

        # State pengenalan (dimuat setelah mainloop berjalan)
        self.rec = None
        self.rec_lock = threading.Lock()

        self._setup_styles()
        self._build_ui()
        self._start_camera()
        self.root.after(50, self._load_recognizer_async)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI
    def _safe_ui(self, fn):
        if not self.running:
            return
        try:
            self.root.after(0, fn)
        except (RuntimeError, tk.TclError):
            pass

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG_MAIN, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 8), font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", BG_CARD)], foreground=[("selected", ACCENT)])
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_ui(self):
        # Header atas
        header = tk.Frame(self.root, bg=ACCENT, height=54)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="SISTEM ABSENSI PENGENALAN WAJAH OTOMATIS",
            bg=ACCENT,
            fg="white",
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left", padx=18)

        self.lbl_db_info = tk.Label(
            header,
            text="Memuat model & database wajah...",
            bg=ACCENT,
            fg="#E2F3E9",
            font=("Segoe UI", 9),
        )
        self.lbl_db_info.pack(side="right", padx=18)

        # Kontainer utama (Kiri: Kamera | Kanan: Panel Kontrol & Rekap)
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill="both", expand=True, padx=14, pady=12)

        # Panel Kiri - Live Video
        left_card = tk.Frame(body, bg=BG_CARD, bd=1, relief="solid", highlightbackground="#DCE3DF")
        left_card.pack(side="left", fill="both", expand=True, padx=(0, 10))

        cam_bar = tk.Frame(left_card, bg=BG_CARD)
        cam_bar.pack(fill="x", padx=12, pady=(10, 6))

        tk.Label(
            cam_bar,
            text="Kamera Real-Time (Otomatis)",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        tk.Label(
            cam_bar, text="Profil:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)
        ).pack(side="right", padx=(8, 4))
        self.var_profile = tk.StringVar(value=self.profile_name)
        cb_prof = ttk.Combobox(
            cam_bar,
            textvariable=self.var_profile,
            values=list(APP_PROFILES),
            state="readonly",
            width=13,
        )
        cb_prof.pack(side="right")
        cb_prof.bind("<<ComboboxSelected>>", self._on_profile_change)

        self.canvas = tk.Label(left_card, bg="#111613")
        self.canvas.pack(fill="both", expand=True, padx=12, pady=6)

        # Banner status pengenalan di bawah video
        self.banner = tk.Label(
            left_card,
            text="Menyiapkan kamera...",
            bg="#E9F2EC",
            fg=TEXT_MAIN,
            font=("Segoe UI", 10, "bold"),
            pady=10,
            wraplength=560,
        )
        self.banner.pack(fill="x", padx=12, pady=(4, 12))

        # Panel Kanan - Tab Operasional
        right_panel = tk.Frame(body, bg=BG_MAIN, width=390)
        right_panel.pack(side="right", fill="y")
        right_panel.pack_propagate(False)

        tabs = ttk.Notebook(right_panel)
        tabs.pack(fill="both", expand=True)

        tab_live = tk.Frame(tabs, bg=BG_CARD)
        tab_reg = tk.Frame(tabs, bg=BG_CARD)
        tab_rekap = tk.Frame(tabs, bg=BG_CARD)

        tabs.add(tab_live, text="Kehadiran Hari Ini")
        tabs.add(tab_reg, text="Daftar Wajah")
        tabs.add(tab_rekap, text="Rekap CSV")

        self._build_tab_live(tab_live)
        self._build_tab_reg(tab_reg)
        self._build_tab_rekap(tab_rekap)

    def _build_tab_live(self, parent):
        tk.Label(
            parent,
            text="Hadapkan wajah ke kamera. Sistem mengenali & mencatat kehadiran otomatis tanpa klik tombol foto.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            wraplength=350,
            justify="left",
        ).pack(fill="x", padx=12, pady=(12, 8))

        cols = ("nim", "nama", "waktu")
        self.tree_today = ttk.Treeview(parent, columns=cols, show="headings", height=16)
        self.tree_today.heading("nim", text="NIM")
        self.tree_today.heading("nama", text="Nama")
        self.tree_today.heading("waktu", text="Jam Hadir")
        self.tree_today.column("nim", width=95)
        self.tree_today.column("nama", width=165)
        self.tree_today.column("waktu", width=80, anchor="center")
        self.tree_today.pack(fill="both", expand=True, padx=12, pady=6)

        btn_row = tk.Frame(parent, bg=BG_CARD)
        btn_row.pack(fill="x", padx=12, pady=(4, 12))
        tk.Button(
            btn_row,
            text="Muat Ulang Tabel",
            command=self._refresh_today_table,
            bg="#E9F2EC",
            fg=TEXT_MAIN,
            relief="flat",
            padx=10,
            pady=6,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        self._refresh_today_table()

    def _build_tab_reg(self, parent):
        tk.Label(
            parent,
            text="Pendaftaran Wajah Baru (3 Pose)",
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=14, pady=(14, 4))

        tk.Label(
            parent,
            text="Isi NIM dan Nama, lalu klik Mulai Pendaftaran. Ambil 3 pose (lurus, kiri, kanan) untuk akurasi tinggi.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            wraplength=350,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        tk.Label(
            parent, text="NIM (Angka):", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", padx=14)
        self.ent_nim = tk.Entry(parent, font=("Segoe UI", 10))
        self.ent_nim.pack(fill="x", padx=14, pady=(2, 8))

        tk.Label(
            parent, text="Nama Lengkap:", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", padx=14)
        self.ent_name = tk.Entry(parent, font=("Segoe UI", 10))
        self.ent_name.pack(fill="x", padx=14, pady=(2, 12))

        self.lbl_reg_step = tk.Label(
            parent,
            text="Status: Siap mendaftarkan wajah baru.",
            bg="#F4F7F5",
            fg=TEXT_MAIN,
            font=("Segoe UI", 9, "bold"),
            pady=8,
            wraplength=340,
        )
        self.lbl_reg_step.pack(fill="x", padx=14, pady=(0, 10))

        self.btn_reg_start = tk.Button(
            parent,
            text="Mulai Mode Pendaftaran",
            command=self._start_registration,
            bg=ACCENT,
            fg="white",
            activebackground=ACCENT_DARK,
            activeforeground="white",
            relief="flat",
            pady=8,
            font=("Segoe UI", 10, "bold"),
        )
        self.btn_reg_start.pack(fill="x", padx=14, pady=4)

        self.btn_reg_snap = tk.Button(
            parent,
            text="Ambil Pose Berikutnya (Spasi)",
            command=self._capture_reg_pose,
            state="disabled",
            bg="#2980B9",
            fg="white",
            relief="flat",
            pady=8,
            font=("Segoe UI", 10, "bold"),
        )
        self.btn_reg_snap.pack(fill="x", padx=14, pady=4)

        self.btn_reg_cancel = tk.Button(
            parent,
            text="Batal Pendaftaran",
            command=self._cancel_registration,
            state="disabled",
            bg="#E5E8E8",
            fg=TEXT_MAIN,
            relief="flat",
            pady=6,
            font=("Segoe UI", 9),
        )
        self.btn_reg_cancel.pack(fill="x", padx=14, pady=4)

        self.root.bind("<space>", lambda e: self._capture_reg_pose() if self.reg_mode else None)

    def _build_tab_rekap(self, parent):
        top = tk.Frame(parent, bg=BG_CARD)
        top.pack(fill="x", padx=12, pady=(12, 6))

        tk.Label(
            top, text="Tanggal (YYYY-MM-DD):", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 9)
        ).pack(side="left")
        self.ent_date = tk.Entry(top, width=12, font=("Segoe UI", 9))
        self.ent_date.insert(0, datetime.now().strftime("%Y-%m-%d"))
        self.ent_date.pack(side="left", padx=6)

        tk.Button(
            top,
            text="Filter",
            command=self._load_rekap,
            bg=ACCENT,
            fg="white",
            relief="flat",
            padx=10,
            pady=3,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        cols = ("nim", "nama", "waktu", "status")
        self.tree_rekap = ttk.Treeview(parent, columns=cols, show="headings", height=15)
        for c, w in (("nim", 90), ("nama", 130), ("waktu", 85), ("status", 55)):
            self.tree_rekap.heading(c, text=c.upper())
            self.tree_rekap.column(c, width=w)
        self.tree_rekap.pack(fill="both", expand=True, padx=12, pady=6)

        tk.Button(
            parent,
            text="Ekspor / Simpan Salinan CSV",
            command=self._export_csv,
            bg="#E9F2EC",
            fg=TEXT_MAIN,
            relief="flat",
            pady=7,
            font=("Segoe UI", 9, "bold"),
        ).pack(fill="x", padx=12, pady=(2, 12))

        self._load_rekap()

    # --------------------------------------------------------- Recognizer
    def _load_recognizer_async(self):
        def worker():
            try:
                rec = Recognizer(config.DATASET_DIR, self.profile_name, use_cache=True)
                with self.rec_lock:
                    self.rec = rec
                self._safe_ui(
                    lambda: self.lbl_db_info.config(
                        text=f"Profil: {rec.p.name} | Terdaftar: {rec.n_identities} identitas ({len(rec.db_raw)} foto)"
                    )
                )
            except Exception as exc:
                self._safe_ui(lambda: self.lbl_db_info.config(text=f"Gagal memuat model: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_profile_change(self, _event=None):
        self.profile_name = self.var_profile.get()
        self.lbl_db_info.config(text=f"Memuat profil {self.profile_name}...")
        self.confirmer = FrameConfirmer(config.CONFIRM_FRAMES, config.CONFIRM_MAX_GAP)
        self._load_recognizer_async()

    # ------------------------------------------------------------ Kamera
    def _start_camera(self):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        if not self.cap.isOpened():
            self.banner.config(
                text="Kamera tidak dapat dibuka. Periksa koneksi webcam.",
                bg="#FADBD8",
                fg=BAD_COLOR,
            )
            return
        self._update_loop()

    def _update_loop(self):
        if not self.running:
            return

        ok, frame = self.cap.read()
        if ok:
            with self.frame_lock:
                self.latest_frame = frame.copy()

            # Jalankan inferensi di background thread agar GUI tetap mulus 30 FPS
            if not self.reg_mode and not self.busy and self.rec is not None:
                self.busy = True
                threading.Thread(
                    target=self._process_frame_worker, args=(frame.copy(),), daemon=True
                ).start()

            view = self._draw_hud(frame.copy())
            rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.canvas.imgtk = imgtk
            self.canvas.configure(image=imgtk)

        self.root.after(25, self._update_loop)

    def _process_frame_worker(self, frame):
        try:
            with self.rec_lock:
                rec = self.rec
            if rec is None:
                return

            locs = rec.locate(frame)
            d = rec.recognize(frame)
            self.last_ms = d.ms
            self.last_box = locs[0] if locs else None
            self.last_decision = d

            # Catat log evaluasi dengan cooldown
            if d.status in ("ok", "tidak_dikenal", "ambigu"):
                self.evlog.log(
                    d.name or "Tidak Dikenal",
                    d.nim or "-",
                    d.score if d.score == d.score else 1.0,
                    rec.p.threshold,
                    d.accepted,
                    d.ms,
                )

            # Konfirmasi berturut-turut sebelum menulis absensi.csv
            self.confirmer.update(d.nim if d.accepted else None)
            if d.accepted and self.confirmer.confirmed(d.nim):
                created = self.attendance.mark(d.name, d.nim)
                if created:
                    self._safe_ui(self._refresh_today_table)
                    self._safe_ui(self._load_rekap)

            self._safe_ui(lambda: self._update_banner(d))
        finally:
            self.busy = False

    def _update_banner(self, d):
        if not self.running or self.reg_mode:
            return
        if d.accepted:
            cnt = self.confirmer.count(d.nim)
            need = self.confirmer.need
            if cnt >= need:
                self.banner.config(
                    text=f"HADIR TERCATAT: {d.name} ({d.nim}) | Skor: {d.score:.3f} | {d.ms:.0f} ms",
                    bg="#D4EFDF",
                    fg=ACCENT_DARK,
                )
            else:
                self.banner.config(
                    text=f"Memverifikasi {d.name} ({cnt}/{need})... Tahan posisi sebentar.",
                    bg="#FCF3CF",
                    fg="#7D6608",
                )
        elif d.status == "tidak_ada_wajah":
            self.banner.config(
                text="Hadapkan wajah ke kamera untuk absensi otomatis.",
                bg="#E9F2EC",
                fg=TEXT_MAIN,
            )
        else:
            self.banner.config(text=f"{d.message}", bg="#FADBD8", fg=BAD_COLOR)

    def _draw_hud(self, frame):
        now = time.perf_counter()
        inst_fps = 1.0 / max(now - self.last_t, 1e-6)
        self.fps = inst_fps if self.fps == 0 else (0.9 * self.fps + 0.1 * inst_fps)
        self.last_t = now

        if self.reg_mode:
            step_idx = min(len(self.reg_frames), len(REG_TIPS) - 1)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 38), (30, 126, 72), cv2.FILLED)
            cv2.putText(
                frame, REG_TIPS[step_idx], (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2
            )
            return frame

        d = self.last_decision
        if self.last_box is not None and d is not None:
            t, r, b, l = self.last_box
            if d.accepted and self.confirmer.confirmed(d.nim):
                color = (0, 200, 0)
                label = f"{d.name} ({d.nim}) - HADIR"
            elif d.accepted:
                color = (0, 190, 255)
                label = f"{d.name} ({self.confirmer.count(d.nim)}/{self.confirmer.need})"
            else:
                color = (0, 0, 220)
                label = "Tidak Dikenal" if d.status == "tidak_dikenal" else d.status.upper()

            cv2.rectangle(frame, (l, t), (r, b), color, 2)
            y_lbl = max(24, t - 10)
            cv2.putText(
                frame, label, (l, y_lbl), cv2.FONT_HERSHEY_DUPLEX, 0.65, color, 2, cv2.LINE_AA
            )

        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f} | Proses: {self.last_ms:.0f} ms",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------- Pendaftaran
    def _start_registration(self):
        nim = self.ent_nim.get().strip()
        name = " ".join(self.ent_name.get().split())
        if not re.fullmatch(r"\d{5,15}", nim):
            messagebox.showwarning("Validasi NIM", "NIM harus berupa angka 5–15 digit.")
            return
        if len(name) < 2:
            messagebox.showwarning("Validasi Nama", "Masukkan nama lengkap minimal 2 karakter.")
            return

        self.reg_mode = True
        self.reg_frames = []
        self.btn_reg_start.config(state="disabled")
        self.btn_reg_snap.config(state="normal")
        self.btn_reg_cancel.config(state="normal")
        self.lbl_reg_step.config(text=REG_TIPS[0], bg="#FCF3CF")
        self.banner.config(
            text="MODE PENDAFTARAN AKTIF — Tekan Spasi atau tombol 'Ambil Pose Berikutnya'",
            bg="#FCF3CF",
            fg="#7D6608",
        )

    def _capture_reg_pose(self):
        if not self.reg_mode:
            return
        with self.frame_lock:
            if self.latest_frame is None:
                return
            snap = self.latest_frame.copy()

        self.reg_frames.append(snap)
        taken = len(self.reg_frames)
        if taken < 3:
            self.lbl_reg_step.config(text=f"Tersimpan {taken}/3. {REG_TIPS[taken]}")
            return

        # Selesai 3 foto -> validasi & simpan via Recognizer
        nim = self.ent_nim.get().strip()
        name = " ".join(self.ent_name.get().split())
        self.lbl_reg_step.config(text="Memvalidasi kualitas 3 foto wajah...")
        self.btn_reg_snap.config(state="disabled")

        def save_worker():
            with self.rec_lock:
                rec = self.rec
            if rec is None:
                self._safe_ui(
                    lambda: self._finish_registration(False, "Model masih dimuat, silakan coba sebentar lagi.")
                )
                return

            ok, msg, *_ = rec.check_enrollment(self.reg_frames, nim)
            if not ok:
                self._safe_ui(lambda: self._finish_registration(False, msg))
                return

            folder = config.DATASET_DIR / f"{name}_{nim}"
            folder.mkdir(parents=True, exist_ok=True)
            for idx, bgr in enumerate(self.reg_frames, 1):
                _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (folder / f"{name}_{nim}_{idx}.jpg").write_bytes(buf.tobytes())

            # Bangun ulang database di memori
            new_rec = Recognizer(config.DATASET_DIR, self.profile_name, use_cache=True)
            with self.rec_lock:
                self.rec = new_rec
            self._safe_ui(lambda: self._finish_registration(True, f"Berhasil mendaftarkan {name} ({nim})!"))

        threading.Thread(target=save_worker, daemon=True).start()

    def _finish_registration(self, success, message):
        self._cancel_registration()
        if success:
            self.ent_nim.delete(0, tk.END)
            self.ent_name.delete(0, tk.END)
            with self.rec_lock:
                rec = self.rec
            if rec is not None:
                self.lbl_db_info.config(
                    text=f"Profil: {rec.p.name} | Terdaftar: {rec.n_identities} identitas ({len(rec.db_raw)} foto)"
                )
            messagebox.showinfo("Pendaftaran Berhasil", message)
        else:
            messagebox.showwarning("Pendaftaran Ditolak", message)

    def _cancel_registration(self):
        self.reg_mode = False
        self.reg_frames = []
        self.btn_reg_start.config(state="normal")
        self.btn_reg_snap.config(state="disabled")
        self.btn_reg_cancel.config(state="disabled")
        self.lbl_reg_step.config(text="Status: Siap mendaftarkan wajah baru.", bg="#F4F7F5")

    # ------------------------------------------------------- Tabel & Rekap
    def _refresh_today_table(self):
        for item in self.tree_today.get_children():
            self.tree_today.delete(item)
        today = datetime.now().strftime("%Y-%m-%d")
        if not config.ATTENDANCE_FILE.exists():
            return
        with open(config.ATTENDANCE_FILE, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("WAKTU") or "").startswith(today)]
        for r in reversed(rows):
            self.tree_today.insert(
                "", "end", values=(r.get("NIM"), r.get("NAMA"), (r.get("WAKTU") or "")[-8:])
            )

    def _load_rekap(self):
        for item in self.tree_rekap.get_children():
            self.tree_rekap.delete(item)
        day = self.ent_date.get().strip()
        if not config.ATTENDANCE_FILE.exists():
            return
        with open(config.ATTENDANCE_FILE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not day or (r.get("WAKTU") or "").startswith(day):
                    self.tree_rekap.insert(
                        "",
                        "end",
                        values=(r.get("NIM"), r.get("NAMA"), (r.get("WAKTU") or "")[-8:], r.get("STATUS")),
                    )

    def _export_csv(self):
        if not config.ATTENDANCE_FILE.exists():
            messagebox.showinfo("Info", "Belum ada data absensi.")
            return
        dst = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"rekap_absensi_{self.ent_date.get().strip() or 'semua'}.csv",
        )
        if dst:
            with open(config.ATTENDANCE_FILE, "rb") as src, open(dst, "wb") as out:
                out.write(src.read())
            messagebox.showinfo("Sukses", f"Rekap berhasil disimpan ke:\n{dst}")

    def _on_close(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AbsensiDesktopApp(root)
    root.mainloop()